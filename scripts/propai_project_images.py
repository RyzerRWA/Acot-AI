"""
Copy Prop-AI project images into our Google Cloud photos bucket and record them in public.propai_project_images.

    python scripts/propai_project_images.py [--from N] [--pages N] [--fill]
        --from N  = start at page N
        --pages N = stop after page N (100 projects a page)
        --fill    = also add the photos Prop-AI has gained for projects we already have some of

Prop-AI image links are presigned and expire after 1 hour, so each page of projects is downloaded and uploaded right away.
Projects that already have images recorded are skipped, so re-running resumes. Costs one Prop-AI request per 100 projects
(about 62 in all). Needs `gcloud auth login` (or the server's own Google account) with write access to the bucket; stops at
the first auth error. The market refresh copies new projects' photos by itself, with no extra requests: see copy_missing().
Env: PROJECT_IMAGES_BUCKET (default kinetic-axle-442714-m6-dubai-photos), PROPAI_API_KEY, PROPAI_BASE_URL.
"""
import hashlib
import io
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote, urlparse

import httpx
from PIL import Image, ImageOps

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.dirname(here))
import propai_sync as ps  # noqa: E402  (loads .env, gives us the project key function)
from app.database.postgres import _get_pool  # noqa: E402

BUCKET = os.getenv("PROJECT_IMAGES_BUCKET", "kinetic-axle-442714-m6-dubai-photos")
WORKERS = 8
_token = {"value": None, "at": 0.0}


class AuthError(RuntimeError):
    pass


def _gcloud_token():
    try:
        out = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True, timeout=30)
    except (FileNotFoundError, subprocess.TimeoutExpired):  # servers have no gcloud
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _server_token():
    import google.auth
    from google.auth.exceptions import GoogleAuthError
    from google.auth.transport.requests import Request

    try:
        credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/devstorage.read_write"])
        credentials.refresh(Request())
    except GoogleAuthError as error:
        raise AuthError("no Google account to upload photos with. Run: gcloud auth login") from error
    return credentials.token


def token():
    if time.time() - _token["at"] > 40 * 60:
        _token.update(value=_gcloud_token() or _server_token(), at=time.time())
    return _token["value"]


def folder(project_key):
    return "projects/p_" + hashlib.sha1(project_key.encode()).hexdigest()[:10]


def ordered(urls):  # cover image first
    return sorted(urls, key=lambda u: "_cover" not in urlparse(u).path)


MIME = {"jpg": "image/jpeg", "png": "image/png", "webp": "image/webp", "avif": "image/avif", "gif": "image/gif"}
BIG = 500_000      # bytes: smaller images are copied untouched
MAX_SIDE = 1600    # px


def _flat(image):
    """Upright and opaque: see-through parts become white, not black."""
    image = ImageOps.exif_transpose(image)
    if "A" not in image.getbands() and "transparency" not in image.info:
        return image.convert("RGB")
    image = image.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")


def shrink(data: bytes) -> bytes:
    """Resize a large image to at most MAX_SIDE px and re-encode as JPEG. Falls back to the original."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            image = _flat(image)
            image.thumbnail((MAX_SIDE, MAX_SIDE))
            out = io.BytesIO()
            image.save(out, "JPEG", quality=75)
    except (OSError, ValueError, Image.DecompressionBombError):
        return data
    small = out.getvalue()
    return small if 0 < len(small) < len(data) else data


def looks(data: bytes):
    """A picture's fingerprint (256 bits): the same photo resized or re-encoded differs in a few bits. None if unreadable."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            px = _flat(image).convert("L").resize((17, 16), Image.Resampling.LANCZOS).tobytes()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None
    return sum(1 << (y * 16 + x) for y in range(16) for x in range(16) if px[y * 17 + x] > px[y * 17 + x + 1])


SAME = 20  # bits: two copies of one photo differ by 0-2, different photos by 87 or more (250 checked, 2026-12-31)


def _fetch(url):
    try:
        got = httpx.get(url, timeout=60)
    except httpx.HTTPError:
        return None
    return got.content if got.status_code == 200 and got.content else None


def fill_one(args):
    """Adds the photos we do not have yet after the ones we do. Prop-AI inserts photos anywhere in its list, so they are
    compared by picture, not by number. Returns the rows to save."""
    project_key, held, urls = args  # held: [(position, object_name)]
    known = []
    for _, name in held:
        data = _fetch(f"https://storage.googleapis.com/{BUCKET}/{quote(name)}")
        mark = looks(data) if data else None
        if mark is None:  # cannot tell what we already have: leave this project alone rather than add repeats
            return []
        known.append(mark)
    position, rows = max(p for p, _ in held) + 1, []
    for url in ordered(urls):
        data = _fetch(url)
        mark = looks(data) if data else None
        if mark is None or any((mark ^ k).bit_count() <= SAME for k in known):
            continue
        row = copy_one((project_key, position, url), data)
        if row:
            rows.append(row)
            known.append(mark)
            position += 1
    return rows


def copy_one(args, data=None):
    project_key, position, url = args
    ext = os.path.splitext(urlparse(url).path)[1].lower().lstrip(".") or "jpg"
    if ext == "jpeg":
        ext = "jpg"
    try:
        data = data or _fetch(url)
        if not data:
            return None
        if len(data) > BIG:
            shrunk = shrink(data)
            if shrunk is not data:
                data, ext = shrunk, "jpg"
        name = f"{folder(project_key)}/{position:02d}.{ext}"
        ctype = MIME.get(ext, "image/jpeg")
        up = httpx.post(f"https://storage.googleapis.com/upload/storage/v1/b/{BUCKET}/o?uploadType=media&name={quote(name, safe='')}",
                        content=data, headers={"Authorization": f"Bearer {token()}", "Content-Type": ctype}, timeout=120)
    except httpx.HTTPError:
        return None
    if up.status_code == 401:  # the access token expired: renew it once and retry this image
        _token["at"] = 0.0
        up = httpx.post(f"https://storage.googleapis.com/upload/storage/v1/b/{BUCKET}/o?uploadType=media&name={quote(name, safe='')}",
                        content=data, headers={"Authorization": f"Bearer {token()}", "Content-Type": ctype}, timeout=120)
    if up.status_code in (401, 403):
        raise AuthError(f"upload refused ({up.status_code}): {up.text[:200]}")
    if up.status_code != 200:
        return None
    return (project_key, position, name, len(data), ctype)


def save(results):
    with _get_pool().connection() as c:
        c.cursor().executemany(
            "insert into propai_project_images(project_key,position,object_name,bytes,content_type) values (%s,%s,%s,%s,%s) "
            "on conflict (project_key,position) do update set object_name=excluded.object_name, bytes=excluded.bytes, copied_at=now()",
            results)


def copy_missing() -> int:
    """Copies the photos of projects that have none yet, from the links the project sync has just stored (valid for 1 hour)."""
    with _get_pool().connection() as c:
        rows = c.execute(
            "select r.row_key, r.payload->'image_urls' from propai_raw r where r.dataset = 'projects' "
            "and r.fetched_at > now() - interval '45 minutes' and jsonb_array_length(coalesce(r.payload->'image_urls', '[]'::jsonb)) > 0 "
            "and not exists (select 1 from propai_project_images i where i.project_key = r.row_key)").fetchall()
    if not rows:
        return 0
    token()  # fail before downloading anything if there is no access
    copied = 0
    with ThreadPoolExecutor(WORKERS) as threads:
        for key, urls in rows:  # saved per project, so a stopped run keeps what it copied
            results = [x for x in threads.map(copy_one, [(key, i, u) for i, u in enumerate(ordered(urls))]) if x]
            if results:
                save(results)
            copied += len(results)
    return copied


if __name__ == "__main__":
    fill = "--fill" in sys.argv
    max_pages = int(sys.argv[sys.argv.index("--pages") + 1]) if "--pages" in sys.argv else None
    pool = _get_pool()
    with pool.connection() as c:
        stored = ps.stored_project_keys(c)
        key_of = lambda r: ps.project_key(r, stored)  # noqa: E731
        print("database:", c.execute("select current_database()").fetchone()[0], flush=True)
        done = {}
        for key, position, name in c.execute("select project_key, position, object_name from propai_project_images"):
            done.setdefault(key, []).append((position, name))
    token()  # fail fast if gcloud is logged out
    copied = requests = 0
    try:
        with httpx.Client(base_url=os.environ["PROPAI_BASE_URL"], timeout=120, headers={"x-api-key": os.environ["PROPAI_API_KEY"]}) as api, \
                ThreadPoolExecutor(WORKERS) as threads:
            page = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 1
            while max_pages is None or page <= max_pages:
                resp = api.get("/data/projects/basic-details", params={"region": "dubai", "page_size": 100, "page": page})
                requests += 1
                if resp.status_code == 429:
                    print("STOPPED: Prop-AI request limit reached (429). Re-run when the limit is raised or reset.")
                    sys.exit(1)
                resp.raise_for_status()
                body = resp.json()
                rows = body["data"]
                jobs = [(key_of(r), i, u) for r in rows if key_of(r) not in done
                        for i, u in enumerate(ordered(r.get("image_urls") or []))]
                results = [x for x in threads.map(copy_one, jobs) if x]
                if results:
                    save(results)
                if fill:
                    short = [(key_of(r), done[key_of(r)], r["image_urls"]) for r in rows
                             if key_of(r) in done and len(r.get("image_urls") or []) > len(done[key_of(r)])]
                    for added in threads.map(fill_one, short):
                        if added:
                            save(added)
                            copied += len(added)
                copied += len(results)
                print(f"page {page}: {len(results)}/{len(jobs)} images copied, {copied} total, {requests} Prop-AI requests", flush=True)
                if len(rows) < 100:
                    break
                page += 1
    except AuthError as error:
        print("STOPPED:", error)
        sys.exit(1)
