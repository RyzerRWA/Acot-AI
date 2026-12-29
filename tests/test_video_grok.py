import base64
import json
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import httpx
from PIL import Image

from app.Viedo_generation import grok


class GrokClipTests(unittest.TestCase):
    @patch.object(grok.time, "sleep")
    def test_submits_frame_polls_and_downloads_without_api_key_on_asset_request(self, sleep):
        statuses = iter(["THROTTLED", "PENDING", "RUNNING", "SUCCEEDED"])

        def respond(request):
            if request.url.host == "api.dev.runwayml.com":
                self.assertEqual(request.headers["Authorization"], "Bearer test-key")
                self.assertEqual(request.headers["X-Runway-Version"], "2024-11-06")
                if request.method == "POST":
                    self.assertEqual(request.url.path, "/v1/image_to_video")
                    self.assertEqual(json.loads(request.content), {
                        "model": "grok_imagine_1_5_lite", "duration": 5, "ratio": "auto_720p",
                        "promptImage": "https://photos.example/exterior.jpg",
                        "promptText": grok.SHOT_PROMPT,
                    })
                    return httpx.Response(200, json={"id": "pilot"})
                self.assertEqual(request.url.path, "/v1/tasks/pilot")
                return httpx.Response(200, json={
                    "id": "pilot", "status": next(statuses),
                    "output": ["https://assets.example/clip.mp4"],
                })
            self.assertEqual(str(request.url), "https://assets.example/clip.mp4")
            self.assertNotIn("authorization", request.headers)
            self.assertNotIn("x-runway-version", request.headers)
            return httpx.Response(200, content=b"mock-video")

        with tempfile.TemporaryDirectory() as work, httpx.Client(transport=httpx.MockTransport(respond)) as client:
            output = Path(work) / "pilot.mp4"
            args = (client, "test-key", "https://photos.example/exterior.jpg", output)
            self.assertEqual(grok.generate_clip(*args), "pilot")
            self.assertEqual(output.read_bytes(), b"mock-video")
            self.assertEqual([call.args for call in sleep.call_args_list], [(5,)] * 4)
            with self.assertRaisesRegex(grok.RunwayError, "new .mp4"):
                grok.generate_clip(*args)

    def test_failed_or_invalid_jobs_do_not_cache_clips_or_resubmit(self):
        for status, url in [
            ("FAILED", None), ("CANCELED", None), ("SUCCEEDED", "http://assets.example/unsafe"),
            ("SUCCEEDED", "https://assets.example/empty"),
        ]:
            calls = []

            def respond(request):
                calls.append(request.method)
                if request.method == "POST":
                    return httpx.Response(200, json={"id": "pilot"})
                if request.url.host == "assets.example":
                    return httpx.Response(200, content=b"")
                return httpx.Response(200, json={"status": status, "output": [url]})

            with (
                self.subTest(status=status, url=url), tempfile.TemporaryDirectory() as work,
                httpx.Client(transport=httpx.MockTransport(respond)) as client,
                patch.object(grok.time, "sleep"), self.assertRaises(grok.RunwayError),
            ):
                try:
                    grok.generate_clip(client, "test-key", b"jpeg", Path(work) / "clip.mp4")
                finally:
                    self.assertEqual(calls.count("POST"), 1)
                    self.assertEqual(list(Path(work).iterdir()), [])


class GrokShotsTests(unittest.TestCase):
    def test_missing_key_keeps_local_photo_motion(self):
        with (
            tempfile.TemporaryDirectory() as work, patch.dict(os.environ, {"RUNWAYML_API_SECRET": ""}),
            patch.object(grok, "generate_clip") as generate,
        ):
            url = "https://photos.example/a.jpg"
            self.assertEqual(grok.animate_photos([url], Path(work)), {url: None})
            generate.assert_not_called()

    def test_parallel_shots_are_cached_capped_and_fall_back_to_stills(self):
        calls = []

        def fake(client, key, url, output, **kwargs):
            calls.append(url)
            if "bad" in url:
                raise grok.RunwayError("boom")
            output.write_bytes(b"clip")
            return "job"

        urls = ["https://p.example/a.jpg", "https://p.example/bad.jpg", "http://p.example/plain.jpg",
                "https://p.example/c.jpg", "https://p.example/a.jpg"]
        env = {"RUNWAYML_API_SECRET": "k", "VIDEO_GROK_ENABLED": "true", "VIDEO_GROK_MAX_SHOTS": "2"}
        with tempfile.TemporaryDirectory() as work, patch.dict(os.environ, env), patch.object(grok, "generate_clip", fake):
            shots = grok.animate_photos(urls, Path(work))
            self.assertTrue(shots["https://p.example/a.jpg"].is_file())
            self.assertIsNone(shots["https://p.example/bad.jpg"])
            self.assertIsNone(shots["http://p.example/plain.jpg"])   # not HTTPS
            self.assertIsNone(shots["https://p.example/c.jpg"])      # over the cap of 2
            self.assertEqual(sorted(calls), ["https://p.example/a.jpg", "https://p.example/bad.jpg"])
            calls.clear()
            again = grok.animate_photos(["https://p.example/a.jpg"], Path(work))
            self.assertEqual(calls, [])                               # cached, no second paid call
            self.assertEqual(again["https://p.example/a.jpg"], shots["https://p.example/a.jpg"])
            with patch.dict(os.environ, {"VIDEO_GROK_ENABLED": "false"}):
                self.assertEqual(grok.animate_photos(["https://p.example/a.jpg"], Path(work)), {"https://p.example/a.jpg": None})

    def test_grok_clip_renders_in_place_of_a_still(self):
        import importlib
        import os
        import subprocess

        renderer = importlib.import_module("app.Viedo_generation.render")
        with tempfile.TemporaryDirectory() as directory, patch.object(renderer, "WIDTH", 360), patch.object(renderer, "HEIGHT", 640), patch.dict(os.environ, {"VIDEO_PRESENTER_ENABLED": "false"}):
            root = Path(directory)
            ffmpeg = renderer._ffmpeg_bin()
            still = root / "still.png"
            Image.new("RGB", (600, 600), "steelblue").save(still)
            clip = root / "grok.mp4"   # shorter than its slot, odd size and frame rate, like a real 9:16 Grok clip
            renderer._run([ffmpeg, "-y", "-f", "lavfi", "-i", "testsrc=size=720x1280:rate=24:duration=2", "-pix_fmt", "yuv420p", str(clip)], "Test clip")
            slides = [{"kind": "project", "title": "Test", "lines": ["Ready"], "photo_urls": ["https://photos.example/a", "https://photos.example/b"]}]
            out = root / "result.mp4"
            requests = []

            def respond(request):
                requests.append(request.method)
                if request.method == "POST":
                    uri = json.loads(request.content)["promptImage"]
                    self.assertTrue(uri.startswith("data:image/jpeg;base64,"))
                    with Image.open(BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as image:
                        self.assertGreater(image.height, image.width)
                    return httpx.Response(200, json={"id": "clip"})
                if request.url.host == "api.dev.runwayml.com":
                    return httpx.Response(200, json={"status": "SUCCEEDED", "output": ["https://assets.example/clip"]})
                return httpx.Response(200, content=clip.read_bytes())

            from app.Viedo_generation import storage

            with (
                patch.object(renderer, "_download_image", return_value=still),
                patch.object(renderer, "_total_seconds", return_value=12.0),
                patch.object(storage, "DEFAULT_OUT_DIR", root),
                patch.dict(os.environ, {"RUNWAYML_API_SECRET": "k", "VIDEO_GROK_ENABLED": "true", "VIDEO_GROK_MAX_SHOTS": "1"}),
                patch.object(grok.time, "sleep"),
                patch.object(grok.httpx, "Client", return_value=httpx.Client(transport=httpx.MockTransport(respond))),
            ):
                renderer.render({"ok": True}, {"ok": True, "slides": slides}, output_path=out)
            self.assertEqual(requests, ["POST", "GET", "GET"])
            self.assertEqual(len(list((root / "grok").glob("*.mp4"))), 1)
            probe = subprocess.run([ffmpeg, "-i", str(out), "-f", "null", "-"], capture_output=True, text=True)
            self.assertEqual(probe.returncode, 0, probe.stderr[-1000:])
            self.assertIn("360x640", probe.stderr)
            self.assertAlmostEqual(renderer._total_seconds({}, out), 12.0, delta=0.08)
