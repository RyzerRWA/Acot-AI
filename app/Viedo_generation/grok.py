"""Animate a property photo with Grok Imagine Video 1.5 Lite through Runway."""

import argparse
import base64
import os
import time
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urlsplit

import httpx
from dotenv import load_dotenv

BASE = "https://api.dev.runwayml.com/v1"
MODEL = "grok_imagine_1_5_lite"
SHOT_PROMPT = (
    "One slow, steady cinematic camera move through this exact scene. Preserve the "
    "building, layout, materials, furniture and view exactly as shown. Add nothing new. "
    "No people, text or graphic overlays."
)


class RunwayError(RuntimeError):
    pass


def _https(value: str) -> bool:
    url = urlsplit(value)
    return url.scheme == "https" and bool(url.hostname) and url.username is None


def _json(response: httpx.Response) -> dict:
    if not response.is_success:
        raise RunwayError(f"Runway API returned HTTP {response.status_code}.")
    try:
        data = response.json()
    except ValueError:
        raise RunwayError("Runway API returned invalid JSON.") from None
    if not isinstance(data, dict):
        raise RunwayError("Runway API returned an unexpected response.")
    return data


def generate_clip(
    client: httpx.Client, api_key: str, photo: str | bytes, output: Path,
    *, resolution: str = "720p", prompt: str = SHOT_PROMPT,
) -> str:
    if not api_key.strip():
        raise RunwayError("Set RUNWAYML_API_SECRET in the Python environment.")
    if not photo or (isinstance(photo, str) and not _https(photo)):
        raise RunwayError("Provide a JPEG or an HTTPS photo URL.")
    if output.suffix.lower() != ".mp4" or output.exists():
        raise RunwayError("Choose a new .mp4 output path.")
    image = (
        "data:image/jpeg;base64," + base64.b64encode(photo).decode("ascii")
        if isinstance(photo, bytes) else photo
    )
    headers = {"Authorization": f"Bearer {api_key.strip()}", "X-Runway-Version": "2024-11-06"}
    job = _json(client.post(f"{BASE}/image_to_video", headers=headers, json={
        "model": MODEL,
        "promptImage": image,
        "promptText": prompt,
        "ratio": f"auto_{resolution}",
        "duration": 5,
    }))
    job_id = job.get("id")
    if not isinstance(job_id, str) or not job_id:
        raise RunwayError("Runway did not return a task ID.")
    deadline = time.monotonic() + 600
    task_url = f"{BASE}/tasks/{quote(job_id, safe='')}"
    while True:
        if time.monotonic() + 5 >= deadline:
            raise RunwayError(f"Runway task {job_id} timed out. Check that task before submitting again.")
        time.sleep(5)
        job = _json(client.get(task_url, headers=headers))
        status = job.get("status")
        if status == "SUCCEEDED":
            break
        if status not in ("PENDING", "THROTTLED", "RUNNING"):
            raise RunwayError(f"Runway task {job_id} ended with status {status}.")
    outputs = job.get("output")
    url = outputs[0] if isinstance(outputs, list) and outputs else None
    if not isinstance(url, str) or not _https(url):
        raise RunwayError(f"Runway task {job_id} returned no HTTPS download URL.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with client.stream("GET", url, follow_redirects=True) as response:
            if response.headers.get("content-type", "").startswith(("text/", "application/json")):
                raise RunwayError("Runway returned a non-video response.")
            if not response.is_success:
                raise RunwayError(f"Runway download returned HTTP {response.status_code}.")
            with NamedTemporaryFile(dir=output.parent, suffix=".part", delete=False) as file:
                temporary = Path(file.name)
                size = 0
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > 100 * 1024 * 1024:
                        raise RunwayError("The clip exceeds the 100 MB download limit.")
                    file.write(chunk)
                if not size:
                    raise RunwayError("Runway returned an empty clip.")
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return job_id


FLYTHROUGH_PROMPT = (
    "One smooth, clearly visible forward dolly-in at constant speed. Keep the horizon level and the "
    "camera locked on the subject. No roll, wobble, footsteps, or sideways swings. Show depth with near surfaces "
    "moving against the background. Preserve the exact architecture, materials, and existing objects. "
    "Fill the vertical frame with the scene. No cuts, borders, text, people, or invented spaces."
)
INTERIOR_FLYTHROUGH_PROMPT = (
    "One smooth, clearly visible push-in through this existing room. Keep the camera level on a dolly with "
    "no wobble, roll, footsteps, or side-to-side motion. Keep furniture in perspective as foreground objects shift past "
    "the background. Fill the vertical frame. Preserve the real layout, furnishings, and lighting. "
    "No cuts, borders, text, people, or newly revealed rooms."
)
AMENITY_WIDE_SHOT_PROMPT = (
    "One wide vertical establishing shot of this exact shared facility. Film from a few steps back so the "
    "facility and its surroundings are visible. Make one short, smooth forward camera move, with a level "
    "horizon and no sideways swings, shake, effects, or cuts. Fill the 9:16 frame without blurred borders. "
    "Keep the existing equipment, layout and materials. No added people, text, or objects."
)


def grok_enabled() -> bool:
    off = (os.getenv("VIDEO_GROK_ENABLED") or "true").strip().lower() in {"0", "false", "no", "off"}
    return not off and bool((os.getenv("RUNWAYML_API_SECRET") or "").strip())


def animate_photos(
    urls: list[str], cache_dir: Path, *, frame_size: tuple[int, int] | None = None,
    flythrough: bool = False, interior_urls: set[str] | None = None,
    amenity_urls: set[str] | None = None,
    prepared_photos: dict[str, Path | None] | None = None,
) -> dict[str, Path | None]:
    """Turn real photos into 5s Grok shots, in parallel, cached per photo URL.

    A photo that fails (or is over the cap, or not HTTPS) maps to None so the caller
    falls back to the still-photo motion. Never raises.
    """
    import hashlib
    import logging
    from concurrent.futures import ThreadPoolExecutor

    unique = list(dict.fromkeys(u for u in urls if isinstance(u, str)))
    result: dict[str, Path | None] = dict.fromkeys(unique)
    if not grok_enabled():
        return result
    # Cost balance: a few hero shots move with Grok; the rest use free photo motion. Cached shots are free.
    default_cap = 2 if flythrough and not amenity_urls else 3
    try:
        cap = max(0, int(os.getenv("VIDEO_GROK_MAX_SHOTS") or default_cap))
        cache_dir.mkdir(parents=True, exist_ok=True)
    except (ValueError, OSError):
        logging.getLogger(__name__).warning("Check VIDEO_GROK_MAX_SHOTS and the clip cache. Using still photos.")
        return result
    key = os.getenv("RUNWAYML_API_SECRET", "")
    from app.Viedo_generation.render import HEIGHT, WIDTH
    width, height = frame_size or (WIDTH, HEIGHT)
    aspect = "16:9" if width >= height else "9:16"
    todo = []
    for url in unique:
        prompt = SHOT_PROMPT
        if flythrough:
            prompt = INTERIOR_FLYTHROUGH_PROMPT if interior_urls and url in interior_urls else FLYTHROUGH_PROMPT
        if amenity_urls and url in amenity_urls:
            prompt = AMENITY_WIDE_SHOT_PROMPT
        source_mode = "|prepared" if prepared_photos and prepared_photos.get(url) else ""
        cache_key = hashlib.sha256(f"{MODEL}|720p|{url}|{prompt}|{aspect}{source_mode}".encode()).hexdigest()[:24]
        path = cache_dir / f"{cache_key}.mp4"
        if path.is_file():
            result[url] = path
        elif _https(url) and len(todo) < cap:
            todo.append((url, path, prompt))

    def one(item: tuple[str, Path, str]) -> tuple[str, Path | None]:
        url, path, prompt = item
        try:
            source: str | bytes = url
            if prepared_photos and (prepared := prepared_photos.get(url)):
                from PIL import Image

                with Image.open(prepared) as photo:
                    photo.thumbnail((720, 1280) if width < height else (1280, 720), Image.Resampling.LANCZOS)
                    buffer = BytesIO()
                    photo.save(buffer, format="JPEG", quality=92)
                    source = buffer.getvalue()
            with httpx.Client(timeout=30) as client:
                generate_clip(client, key, source, path, prompt=prompt)
            return url, path
        except (RunwayError, httpx.HTTPError, OSError) as exc:
            reason = str(exc) if isinstance(exc, RunwayError) else type(exc).__name__
            logging.getLogger(__name__).warning("Grok shot failed, using still photo: %s", reason)
            return url, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        result.update(pool.map(one, todo))
    return result


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exterior", required=True, help="HTTPS URL for the exterior entrance photo")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", choices=("480p", "720p", "1080p"), default="720p")
    parser.add_argument("--prompt", default=SHOT_PROMPT, help="Override the camera direction for this shot")
    options = parser.parse_args()
    try:
        with httpx.Client(timeout=30) as client:
            job_id = generate_clip(
                client, os.getenv("RUNWAYML_API_SECRET", ""),
                options.exterior, options.output,
                resolution=options.resolution, prompt=options.prompt,
            )
    except RunwayError as exc:
        parser.exit(1, f"{exc}\n")
    except httpx.RequestError:
        parser.exit(1, "Could not reach Runway. Check the account before resubmitting.\n")
    print(f"Saved Runway task {job_id} to {options.output}")


if __name__ == "__main__":
    main()
