"""One project keeps one key across refreshes, although its image links change every time."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import propai_sync as ps  # noqa: E402


def test_changed_image_links_keep_the_key():
    first = {"project_number": 4530, "image_urls": ["https://x/1.jpg?sig=a"]}
    later = {"project_number": 4530, "image_urls": ["https://x/1.jpg?sig=b"]}
    assert ps.project_key(first) == ps.project_key(later) == "dld-4530"
    assert ps.project_key(later, {"4530": "old-key"}) == "old-key"


def test_prop_ai_ids_still_win():
    stored = {"1": "old-key"}
    assert ps.project_key({"prop-ai_location_key_project": "A_B_C", "project_id": 9, "project_number": 1}, stored) == "A_B_C"
    assert ps.project_key({"project_id": 9, "project_number": 1}, stored) == "9"
    assert len(ps.project_key({"project_name_label": "No number"})) == 40
