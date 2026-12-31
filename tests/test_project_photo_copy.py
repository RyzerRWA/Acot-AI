"""New projects' photos are copied during the market refresh."""
import io
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import propai_project_images as pi  # noqa: E402


def _pool(rows):
    conn = SimpleNamespace(execute=lambda *_: SimpleNamespace(fetchall=lambda: rows))
    return lambda: SimpleNamespace(connection=lambda: nullcontext(conn))


def test_copies_cover_first_and_skips_failed_downloads(monkeypatch):
    saved = []
    monkeypatch.setattr(pi, "_get_pool", _pool([("A", ["https://x/1.jpg", "https://x/2_cover.jpg"]), ("B", ["https://x/bad.jpg"])]))
    monkeypatch.setattr(pi, "token", lambda: "t")
    monkeypatch.setattr(pi, "save", saved.extend)
    monkeypatch.setattr(pi, "copy_one", lambda job: None if "bad" in job[2] else job)
    assert pi.copy_missing() == 2
    assert saved == [("A", 0, "https://x/2_cover.jpg"), ("A", 1, "https://x/1.jpg")]


def test_nothing_missing_needs_no_google_account(monkeypatch):
    monkeypatch.setattr(pi, "_get_pool", _pool([]))
    monkeypatch.setattr(pi, "token", lambda: pytest.fail("asked for access"))
    assert pi.copy_missing() == 0


def test_shrink():
    raw = io.BytesIO()
    Image.effect_noise((3000, 2000), 90).convert("RGB").save(raw, "PNG")
    small = pi.shrink(raw.getvalue())
    assert len(small) < len(raw.getvalue())
    assert max(Image.open(io.BytesIO(small)).size) == pi.MAX_SIDE
    assert pi.shrink(b"not an image") == b"not an image"


def _photo(seed, size=(900, 600), kind="JPEG"):
    import random
    rnd = random.Random(seed)
    image = Image.new("L", (17, 16))
    image.putdata([rnd.randrange(256) for _ in range(17 * 16)])
    out = io.BytesIO()
    image.resize(size, Image.Resampling.BICUBIC).convert("RGB").save(out, kind)
    return out.getvalue()


def test_fill_adds_only_new_pictures_after_the_ones_we_have(monkeypatch):
    files = {"held": _photo(1), "same": _photo(1, (1800, 1200), "PNG"), "new": _photo(2), "again": _photo(2, (450, 300))}
    monkeypatch.setattr(pi, "_fetch", lambda url: files.get(url.rsplit("/", 1)[-1]))
    monkeypatch.setattr(pi, "copy_one", lambda job, data=None: job)
    assert pi.fill_one(("A", [(0, "held")], ["https://x/same", "https://x/new", "https://x/again", "https://x/gone"])) == [("A", 1, "https://x/new")]
    assert pi.fill_one(("A", [(0, "lost")], ["https://x/new"])) == []  # our own copy cannot be read
