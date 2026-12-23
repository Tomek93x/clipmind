"""Command line: ``clipmind <command>``.

* ``migrate`` – ``alembic upgrade head``;
* ``wait-for-db [--migrated]`` – wait until PostgreSQL answers (and the schema is current);
* ``seed-demo`` – create the demo videos and queue their import (idempotent);
* ``cleanup`` – remove expired guests and demo accounts now (the worker does it every 10 min);
* ``reprocess-ai [--transcribe]`` – run the AI steps of every finished video again, e.g. after
  adding the Gemini key (embeddings from different models cannot be compared).
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path


def migrate(_: argparse.Namespace) -> int:
    from alembic import command
    from alembic.config import Config

    config = Config(str(Path.cwd() / "alembic.ini"))
    command.upgrade(config, "head")
    return 0


async def _db_ready(migrated: bool) -> bool:
    from alembic.config import Config
    from alembic.script import ScriptDirectory
    from sqlalchemy import text

    from clipmind.db import get_engine

    try:
        async with get_engine().connect() as conn:
            if not migrated:
                await conn.execute(text("SELECT 1"))
                return True
            head = ScriptDirectory.from_config(Config("alembic.ini")).get_current_head()
            current = await conn.scalar(text("SELECT version_num FROM alembic_version"))
            return bool(current == head)
    except Exception:
        return False
    finally:
        await get_engine().dispose()


def wait_for_db(args: argparse.Namespace) -> int:
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        if asyncio.run(_db_ready(args.migrated)):
            print("database ready")
            return 0
        time.sleep(2)
    print("database not ready", file=sys.stderr)
    return 1


async def _seed() -> int:
    from arq import create_pool
    from arq.connections import RedisSettings

    from clipmind.config import get_settings
    from clipmind.db import get_engine, get_sessionmaker
    from clipmind.pipeline import graph
    from clipmind.services.samples import ensure_samples

    settings = get_settings()
    async with get_sessionmaker()() as session:
        todo = await ensure_samples(session)
    pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    try:
        for video_id, url in todo:
            await pool.enqueue_job(
                "import_sample_job",
                str(video_id),
                url,
                _queue_name=graph.QUEUE_NAMES["light"],
                _job_id=f"import-sample:{video_id}",
            )
    finally:
        await pool.aclose()
        await get_engine().dispose()
    print(f"demo videos queued for import: {len(todo)}")
    return 0


def seed_demo(_: argparse.Namespace) -> int:
    return asyncio.run(_seed())


async def _cleanup() -> int:
    from clipmind.config import get_settings
    from clipmind.db import get_engine, get_sessionmaker
    from clipmind.services.cleanup import cleanup_expired
    from clipmind.storage import open_storage

    async with open_storage(get_settings()) as storage:
        result = await cleanup_expired(get_sessionmaker(), storage)
    await get_engine().dispose()
    print(f"removed: {result}")
    return 0


def cleanup(_: argparse.Namespace) -> int:
    return asyncio.run(_cleanup())


async def _reprocess(transcribe: bool) -> int:
    from arq import create_pool
    from arq.connections import RedisSettings
    from sqlalchemy import select

    from clipmind.config import get_settings
    from clipmind.db import get_engine, get_sessionmaker
    from clipmind.models import Video, VideoStatus
    from clipmind.pipeline import orchestrator
    from clipmind.worker import make_enqueue

    settings = get_settings()
    pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    enqueue = make_enqueue(pool)
    done = 0
    try:
        async with get_sessionmaker()() as session:
            ids = list(
                await session.scalars(select(Video.id).where(Video.status == VideoStatus.READY))
            )
            steps = ["transcribe"] if transcribe else ["analyze", "embed"]
            for video_id in ids:
                try:
                    await orchestrator.rerun(
                        session,
                        video_id,
                        steps,
                        enqueue,
                        transcription_provider=settings.effective_transcription_provider,
                    )
                    done += 1
                except ValueError as exc:
                    print(f"{video_id}: {exc}", file=sys.stderr)
    finally:
        await pool.aclose()
        await get_engine().dispose()
    print(f"videos queued again: {done}")
    return 0


def reprocess_ai(args: argparse.Namespace) -> int:
    return asyncio.run(_reprocess(args.transcribe))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="clipmind")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("migrate").set_defaults(func=migrate)
    wait = sub.add_parser("wait-for-db")
    wait.add_argument("--migrated", action="store_true")
    wait.add_argument("--timeout", type=int, default=300)
    wait.set_defaults(func=wait_for_db)
    sub.add_parser("seed-demo").set_defaults(func=seed_demo)
    sub.add_parser("cleanup").set_defaults(func=cleanup)
    reprocess = sub.add_parser("reprocess-ai")
    reprocess.add_argument("--transcribe", action="store_true", help="also transcribe again")
    reprocess.set_defaults(func=reprocess_ai)
    from clipmind.evaluation import cli as eval_cli

    eval_cli.add_parser(sub)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
