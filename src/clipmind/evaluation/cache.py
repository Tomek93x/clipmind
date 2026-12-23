"""A JSON cache of model calls, committed with the results, so a rerun costs no tokens.

Keys are hashes of everything that determines the call (kind, model, inputs); a changed
prompt, model or retrieved context is simply a new key. Vectors are stored as base64 float32.
"""

import base64
import hashlib
import json
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from clipmind.ai.providers import Embedder


class CacheMissError(LookupError):
    """Offline mode and the call is not in the cache."""


def cache_key(kind: str, *parts: Any) -> str:
    raw = json.dumps([kind, *parts], ensure_ascii=False, sort_keys=True, default=str)
    return f"{kind}:{hashlib.sha256(raw.encode()).hexdigest()[:32]}"


def pack_vector(vector: Sequence[float]) -> str:
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode()


def unpack_vector(data: str) -> list[float]:
    raw = base64.b64decode(data)
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


class JsonCache:
    def __init__(self, path: Path, *, offline: bool = False) -> None:
        self.path = path
        self.offline = offline
        self.hits = 0
        self.misses = 0
        self._data: dict[str, Any] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )

    def get(self, key: str) -> Any | None:
        value = self._data.get(key)
        if value is None:
            self.misses += 1
            if self.offline:
                raise CacheMissError(key)
        else:
            self.hits += 1
        return value

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self._data, ensure_ascii=False, sort_keys=True, indent=0)
        self.path.write_text(text + "\n", encoding="utf-8", newline="\n")


class CachedEmbedder:
    """Query embeddings through the cache; without an inner embedder it is offline-only."""

    def __init__(self, cache: JsonCache, model: str, inner: Embedder | None = None) -> None:
        self.cache = cache
        self.model = model
        self.inner = inner
        self.name = inner.name if inner is not None else "gemini"
        self.dim = inner.dim if inner is not None else 768

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise NotImplementedError("the evaluation only embeds queries")

    async def embed_query(self, text: str) -> list[float]:
        key = cache_key("query-embedding", self.model, text)
        cached = self.cache.get(key)
        if cached is not None:
            return unpack_vector(str(cached))
        if self.inner is None:
            raise CacheMissError(key)
        vector = await self.inner.embed_query(text)
        self.cache.set(key, pack_vector(vector))
        return vector
