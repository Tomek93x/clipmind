"""HTML pages, demo login and sharing through the real app."""

import json
import re
import uuid

import pytest
from test_api import make_ready_video

from clipmind import db as db_module
from clipmind.models import User, UserKind, Video
from conftest import AppClient

pytestmark = pytest.mark.integration
HTML = {"Accept": "text/html"}


def video_data(html: str) -> dict[str, object]:
    match = re.search(r'<script type="application/json" id="video-data">(.*?)</script>', html, re.S)
    assert match
    return dict(json.loads(match.group(1)))


async def test_landing_and_library_show_samples_with_license(app_client: AppClient) -> None:
    video = await make_ready_video(app_client, sample=True)
    async with db_module.get_sessionmaker()() as s:
        stored = await s.get(Video, video.id)
        assert stored is not None
        stored.license, stored.attribution = "CC BY 2.0 BE", "Speaker, FOSDEM 2025"
        await s.commit()
    for path in ("/", "/library"):
        page = await app_client.http.get(path, headers=HTML)
        assert page.status_code == 200
        assert "Sample talk" in page.text and "CC BY 2.0 BE" in page.text
    assert "Content-Security-Policy" in page.headers


async def test_video_page_embeds_player_data_and_safe_json(app_client: AppClient) -> None:
    video = await make_ready_video(app_client, sample=True)
    page = await app_client.http.get(f"/v/{video.id}?t_start=12", headers=HTML)
    assert page.status_code == 200
    data = video_data(page.text)
    assert data["hls"] == f"/v/{video.id}/hls/master.m3u8"
    assert data["start"] == 12 and data["is_owner"] is False
    segments = data["segments"]
    assert isinstance(segments, list) and len(segments) == 4
    assert "</script>" not in page.text.split('id="video-data">')[1].split("</script>")[0]


async def test_demo_login_promotes_guest_and_blocks_open_redirect(app_client: AppClient) -> None:
    headers = await app_client.csrf()
    start = await app_client.http.post(
        "/api/uploads",
        json={"filename": "a.mp4", "size": 10, "content_type": "video/mp4"},
        headers=headers,
    )
    assert start.status_code == 201
    login = await app_client.http.post(
        "/demo-login",
        data={"csrf_token": headers["X-CSRF-Token"], "next": "//evil.example/x"},
    )
    assert login.status_code == 303 and login.headers["location"] == "/library"
    session = (await app_client.http.get("/api/session")).json()
    assert session["user"]["kind"] == "demo"
    assert session["limits"]["max_duration_s"] == 900
    async with db_module.get_sessionmaker()() as s:
        users = (await s.execute(User.__table__.select())).all()
        assert len(users) == 1  # the guest was promoted, not duplicated
    library = await app_client.http.get("/library", headers=HTML)
    assert "a" in library.text and "Wgrywanie" in library.text


async def test_share_link_opens_private_video(app_client: AppClient) -> None:
    video = await make_ready_video(app_client, owner_kind=UserKind.DEMO)
    assert (await app_client.http.get(f"/v/{video.id}", headers=HTML)).status_code == 404
    async with db_module.get_sessionmaker()() as s:
        stored = await s.get(Video, video.id)
        assert stored is not None
        stored.share_token = "share-me"
        await s.commit()
    page = await app_client.http.get("/s/share-me", headers=HTML)
    assert page.status_code == 200
    assert video_data(page.text)["hls"] == f"/v/{video.id}/hls/master.m3u8?t=share-me"
    missing = await app_client.http.get("/s/nope", headers=HTML)
    assert missing.status_code == 404 and "wygasł" in missing.text


async def test_search_page_and_static_pages(app_client: AppClient) -> None:
    await make_ready_video(app_client, sample=True)
    page = await app_client.http.get("/search", params={"q": "pgvector PostgreSQL"}, headers=HTML)
    assert page.status_code == 200 and "trafność" in page.text
    for path in ("/how-it-works", "/privacy", "/upload"):
        assert (await app_client.http.get(path, headers=HTML)).status_code == 200
    unknown = await app_client.http.get(f"/v/{uuid.uuid4()}", headers=HTML)
    assert unknown.status_code == 404 and "<html" in unknown.text
