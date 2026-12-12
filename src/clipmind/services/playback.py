"""HLS playlists with signed links.

The playlists ffmpeg wrote stay in the private bucket unchanged. When the player asks for
one, the API reads it and rewrites every URI:

* the master playlist points to the API's own variant playlist URLs (carrying the share token
  when the viewer came through a share link);
* a variant playlist points to presigned, expiring segment URLs on the media host.

So access control happens in the API on every playlist request, while the heavy segment
traffic goes straight from MinIO to the browser.
"""

from collections.abc import Awaitable, Callable
from urllib.parse import quote

from clipmind.storage import Storage

Signer = Callable[[str], Awaitable[str]]


async def rewrite_playlist(text: str, resolve: Signer) -> str:
    """Replace every URI line (and ``URI="…"`` attributes) using ``resolve``."""
    out: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            out.append(await resolve(stripped))
        elif 'URI="' in stripped:
            head, _, rest = stripped.partition('URI="')
            uri, _, tail = rest.partition('"')
            out.append(f'{head}URI="{await resolve(uri)}"{tail}')
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def is_safe_name(name: str) -> bool:
    return bool(name) and "/" not in name and "\\" not in name and ".." not in name


async def master_playlist(
    storage: Storage, prefix: str, base_url: str, share_token: str | None
) -> str:
    text = (await storage.get_bytes(prefix + "hls/master.m3u8")).decode()
    query = f"?t={quote(share_token)}" if share_token else ""

    async def resolve(uri: str) -> str:
        rendition = uri.split("/")[0]
        if not is_safe_name(rendition):
            raise ValueError(f"unexpected URI in master playlist: {uri!r}")
        return f"{base_url}/hls/{rendition}/index.m3u8{query}"

    return await rewrite_playlist(text, resolve)


async def variant_playlist(storage: Storage, prefix: str, rendition: str, ttl: int) -> str:
    if not is_safe_name(rendition):
        raise ValueError("bad rendition name")
    folder = f"{prefix}hls/{rendition}/"
    text = (await storage.get_bytes(folder + "index.m3u8")).decode()

    async def resolve(uri: str) -> str:
        if not is_safe_name(uri):
            raise ValueError(f"unexpected URI in variant playlist: {uri!r}")
        return await storage.presign_get(folder + uri, ttl=ttl)

    return await rewrite_playlist(text, resolve)
