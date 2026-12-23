"""The demo chunks with their embeddings, exported once and loaded by the offline CI variant.

The snapshot holds what retrieval needs (chunk text, times, vectors) and the source and
licence of each video: the talks are CC BY, so the transcripts carry their attribution.
"""

import gzip
import json
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from clipmind.evaluation.cache import pack_vector, unpack_vector
from clipmind.models import TranscriptChunk, User, UserKind, Video, VideoStatus


def write_gzip(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(payload, mtime=0))


def read_snapshot(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(gzip.decompress(path.read_bytes()))
    return data


async def demo_videos(session: AsyncSession) -> dict[str, uuid.UUID]:
    """Sample slug -> id of the ready demo videos."""
    rows = await session.execute(
        select(Video.sample_slug, Video.id).where(
            Video.is_sample.is_(True), Video.status == VideoStatus.READY
        )
    )
    return {str(slug): vid for slug, vid in rows if slug}


async def export_snapshot(session: AsyncSession, path: Path) -> int:
    videos = await session.scalars(
        select(Video).where(Video.is_sample.is_(True)).order_by(Video.sample_slug)
    )
    out: list[dict[str, Any]] = []
    for video in videos:
        chunks = await session.scalars(
            select(TranscriptChunk)
            .where(TranscriptChunk.video_id == video.id)
            .order_by(TranscriptChunk.idx)
        )
        out.append(
            {
                "slug": video.sample_slug,
                "title": video.title,
                "duration": video.duration_s,
                "license": video.license,
                "source_url": video.source_url,
                "attribution": video.attribution,
                "chunks": [
                    [c.idx, c.start, c.end, c.text, pack_vector(c.embedding)] for c in chunks
                ],
            }
        )
    payload = json.dumps({"videos": out}, ensure_ascii=False).encode()
    write_gzip(path, payload)
    return sum(len(v["chunks"]) for v in out)


async def load_snapshot(session: AsyncSession, path: Path) -> dict[str, uuid.UUID]:
    """Insert the snapshot's videos and chunks into an empty database (tests, CI)."""
    data = read_snapshot(path)
    owner = User(kind=UserKind.SYSTEM, display_name="ClipMind")
    session.add(owner)
    ids: dict[str, uuid.UUID] = {}
    for v in data["videos"]:
        video = Video(
            id=uuid.uuid4(),
            owner=owner,
            title=v["title"],
            original_filename=f"{v['slug']}.mp4",
            content_type="video/mp4",
            declared_size=1,
            source_key="eval",
            status=VideoStatus.READY,
            is_sample=True,
            sample_slug=v["slug"],
            duration_s=v["duration"],
            license=v["license"],
            source_url=v["source_url"],
            attribution=v["attribution"],
        )
        session.add(video)
        await session.flush()
        session.add_all(
            TranscriptChunk(
                video_id=video.id,
                idx=idx,
                start=start,
                end=end,
                text=text,
                embedding=unpack_vector(vector),
            )
            for idx, start, end, text, vector in v["chunks"]
        )
        ids[v["slug"]] = video.id
    await session.commit()
    return ids
