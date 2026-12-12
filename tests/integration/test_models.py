import asyncio

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Connection, func, select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from clipmind import db as db_module
from clipmind.db import Base
from clipmind.models import (
    EMBEDDING_DIM,
    PipelineStep,
    TranscriptChunk,
    User,
    UserKind,
    Video,
)
from conftest import run_migrations

pytestmark = pytest.mark.integration


def _diff(conn: Connection) -> list[object]:
    return list(compare_metadata(MigrationContext.configure(conn), Base.metadata))


async def test_migrations_match_models_and_downgrade(migrated_db: str) -> None:
    engine = create_async_engine(migrated_db)
    async with engine.connect() as conn:
        assert await conn.run_sync(_diff) == []
    await engine.dispose()
    # Alembic runs its own event loop: off the test loop, in a thread.
    await asyncio.to_thread(run_migrations, migrated_db, "base", down=True)
    await asyncio.to_thread(run_migrations, migrated_db)
    # Enum types were recreated: drop pooled connections that cached the old type ids.
    await db_module.get_engine().dispose()


def _video(owner: User, **kwargs: object) -> Video:
    defaults: dict[str, object] = {
        "owner": owner,
        "title": "Test",
        "original_filename": "a.mp4",
        "content_type": "video/mp4",
        "declared_size": 1000,
        "source_key": "videos/x/source",
    }
    defaults.update(kwargs)
    return Video(**defaults)


async def test_deleting_user_cascades_to_videos_and_steps(db: AsyncSession) -> None:
    user = User(kind=UserKind.GUEST, display_name="Gość")
    video = _video(user)
    db.add_all([user, video])
    await db.flush()
    db.add(PipelineStep(video_id=video.id, name="probe", queue="light"))
    await db.commit()

    await db.delete(user)
    await db.commit()
    assert await db.scalar(select(func.count()).select_from(Video)) == 0
    assert await db.scalar(select(func.count()).select_from(PipelineStep)) == 0


async def test_cosine_search_orders_by_similarity(db: AsyncSession) -> None:
    user = User(kind=UserKind.SYSTEM, display_name="ClipMind")
    video = _video(user)
    db.add_all([user, video])
    await db.flush()

    def unit(i: int) -> list[float]:
        vec = [0.0] * EMBEDDING_DIM
        vec[i] = 1.0
        return vec

    for i in range(3):
        db.add(
            TranscriptChunk(
                video_id=video.id,
                idx=i,
                start=i * 10,
                end=i * 10 + 10,
                text=f"c{i}",
                embedding=unit(i),
            )
        )
    await db.commit()

    # Mostly chunk 2, partly chunk 0, nothing of chunk 1.
    query = [2 * a + b for a, b in zip(unit(2), unit(0), strict=True)]
    rows = await db.scalars(
        select(TranscriptChunk).order_by(TranscriptChunk.embedding.cosine_distance(query)).limit(2)
    )
    assert [c.idx for c in rows] == [2, 0]
