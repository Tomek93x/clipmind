"""``clipmind eval``: the full evaluation, the offline check and the snapshot export.

* ``clipmind eval`` – retrieval for both search modes, then answers and the judge; writes
  ``eval/results.json`` and, with ``--write-docs``, the tables in docs/evaluation.md and README;
* ``clipmind eval --retrieval-only --offline --check`` – retrieval from cached query
  embeddings only (no network, no LLM), compared with the committed results;
* ``clipmind eval --export-snapshot`` – save the demo chunks for that offline variant.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from clipmind.ai.providers import Embedder, Providers, build_providers
from clipmind.config import get_settings
from clipmind.db import get_engine, get_sessionmaker
from clipmind.evaluation.cache import CachedEmbedder, JsonCache
from clipmind.evaluation.dataset import load_questions
from clipmind.evaluation.judge import Judge, LexicalJudge, LLMJudge
from clipmind.evaluation.runner import (
    ABLATION,
    VARIANTS,
    GateResult,
    ModeResult,
    evaluate_faithfulness,
    evaluate_gate,
    evaluate_retrieval,
    markdown_by_lang,
    markdown_gate,
    markdown_table,
    write_markdown,
)
from clipmind.evaluation.snapshot import demo_videos, export_snapshot
from clipmind.services.search import GEMINI_RELEVANCE_FLOOR

EVAL_DIR = Path("eval")
DEFAULT_JUDGE = "gemini-3.6-flash"  # 3.7/3.8 were overloaded (503) during the run


def add_parser(sub: Any) -> None:
    p = sub.add_parser("eval", help="evaluate retrieval (hit rate@k, MRR) and faithfulness")
    p.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.json")
    p.add_argument("--cache", type=Path, default=EVAL_DIR / "cache.json")
    p.add_argument("--results", type=Path, default=EVAL_DIR / "results.json")
    p.add_argument("--retrieval-only", action="store_true", help="no answers, no judge")
    p.add_argument("--offline", action="store_true", help="cached model calls only")
    p.add_argument("--check", action="store_true", help="compare retrieval with --results")
    p.add_argument("--judge-model", default=DEFAULT_JUDGE)
    p.add_argument("--write-docs", action="store_true", help="update the Markdown tables")
    p.add_argument("--export-snapshot", type=Path, metavar="PATH")
    p.set_defaults(func=main)


def main(args: argparse.Namespace) -> int:
    import asyncio

    return asyncio.run(run(args))


def retrieval_summary(results: list[ModeResult]) -> dict[str, Any]:
    return {
        r.variant.key: {k: v for k, v in r.as_dict().items() if k != "judgments"} for r in results
    }


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    providers: Providers | None = None
    try:
        async with get_sessionmaker()() as session:
            if args.export_snapshot:
                count = await export_snapshot(session, args.export_snapshot)
                print(f"snapshot: {count} chunks -> {args.export_snapshot}")
                return 0
            questions = load_questions(args.questions)
            videos = await demo_videos(session)
            missing = sorted({q.video for q in questions} - set(videos))
            if missing:
                print(f"demo videos missing from the database: {missing}", file=sys.stderr)
                return 2
            cache = JsonCache(args.cache, offline=args.offline)
            inner: Embedder | None = None
            if not args.offline:
                providers = build_providers(settings, load_whisper=False)
                inner = providers.embedder
            gemini_embeddings = args.offline or settings.effective_embedding_provider == "gemini"
            model = settings.gemini_embedding_model if gemini_embeddings else "fake"
            embedder = CachedEmbedder(cache, model, inner)

            results = [
                await evaluate_retrieval(session, embedder, questions, videos, variant)
                for variant in VARIANTS
            ]
            ablation = [
                await evaluate_retrieval(session, embedder, questions, videos, variant)
                for variant in ABLATION
            ]
            gate = await evaluate_gate(session, embedder, questions, videos)
            if args.check:
                return check([*results, *ablation], gate, args.results)
            if not args.retrieval_only:
                if providers is None:
                    print("faithfulness needs the models: drop --offline", file=sys.stderr)
                    return 2
                judge = make_judge(providers, settings.gemini_api_key, args.judge_model)
                for result in (r for r in results if r.variant.judged):
                    await evaluate_faithfulness(
                        session, embedder, providers.llm, judge, cache, questions, videos, result
                    )
            cache.save()
    finally:
        if providers is not None:
            await providers.aclose()
        await get_engine().dispose()

    report(
        results,
        ablation,
        gate,
        args,
        models={
            "embedding": model,
            "answer": str(getattr(providers.llm, "model", providers.llm.name))
            if providers
            else None,
            "judge": None if args.retrieval_only else args.judge_model,
        },
    )
    print(f"cache: {cache.hits} hits, {cache.misses} misses")
    return 0


def make_judge(providers: Providers, api_key: Any, model: str) -> Judge:
    if providers.llm.name != "gemini" or providers.http is None or api_key is None:
        return LexicalJudge()
    from clipmind.ai.gemini import GeminiClient

    client = GeminiClient(
        providers.http, api_key=api_key.get_secret_value(), model=model, thinking_level="low"
    )
    return LLMJudge(client, model)


def check(results: list[ModeResult], gate: GateResult, path: Path) -> int:
    """Exit 1 when the retrieval numbers (or the relevance gate's) differ from the committed."""
    data = json.loads(path.read_text(encoding="utf-8"))
    committed = data["variants"]
    now = retrieval_summary(results)
    failed = False
    for mode, scores in now.items():
        for key in ("hit@1", "hit@3", "hit@5", "mrr", "ranks"):
            if committed[mode][key] != scores[key]:
                failed = True
                print(f"{mode} {key}: committed {committed[mode][key]} != now {scores[key]}")
    if data.get("gate") != gate.as_dict():
        failed = True
        print(f"gate: committed {data.get('gate')} != now {gate.as_dict()}")
    print(markdown_table(results))
    print("retrieval matches the committed results" if not failed else "retrieval changed")
    return 1 if failed else 0


def report(
    results: list[ModeResult],
    ablation: list[ModeResult],
    gate: GateResult,
    args: argparse.Namespace,
    models: dict[str, Any],
) -> None:
    table, by_lang = markdown_table(results), markdown_by_lang(results)
    ablation_table = markdown_table(ablation)
    gate_table = markdown_gate(gate, GEMINI_RELEVANCE_FLOOR)
    print(table, by_lang, ablation_table, gate_table, sep="\n\n")
    payload = {
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "questions": len(next(iter(results)).ranks),
        "models": models,
        "variants": {r.variant.key: r.as_dict() for r in [*results, *ablation]},
        "gate": gate.as_dict(),
    }
    args.results.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    if args.write_docs:
        write_markdown(Path("docs/evaluation.md"), "eval-table", table)
        write_markdown(Path("docs/evaluation.md"), "eval-lang", by_lang)
        write_markdown(Path("docs/evaluation.md"), "eval-ablation", ablation_table)
        write_markdown(Path("docs/evaluation.md"), "eval-gate", gate_table)
        write_markdown(Path("README.md"), "eval-table", table)
