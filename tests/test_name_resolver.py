import pytest

from app.retrieval import name_resolver as nr


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    nr._exact.cache_clear()
    nr._resolve.cache_clear()
    monkeypatch.setattr(nr, "_exact", lambda name: False)
    yield
    nr._resolve.cache_clear()


def _vector(rows):
    import app.retrieval.propai_vector_search as v
    return lambda monkeypatch: (monkeypatch.setattr(v, "search_propai", lambda q, t="places", limit=5: rows),
                                monkeypatch.setattr(v, "search_places", lambda q, limit=5: []))


def test_misspelling_matches_the_stored_label(monkeypatch):
    _vector([{"label": "DUBAI HILLS ESTATE", "level": "master", "score": 0.68},
             {"label": "DUBAI LAND RESIDENCE COMPLEX", "level": "master", "score": 0.6}])(monkeypatch)
    assert nr.resolve("Dubai Hils Estate")["name"] == "DUBAI HILLS ESTATE"


def test_phase_number_must_match(monkeypatch):
    _vector([{"label": "ARABIAN RANCHES III", "level": "master", "score": 0.746},
             {"label": "ARABIAN RANCHES", "level": "master", "score": 0.732},
             {"label": "ARABIAN RANCHES II", "level": "master", "score": 0.717}])(monkeypatch)
    assert nr.resolve("Arabian Ranch 3")["name"] == "ARABIAN RANCHES III"


def test_ambiguous_or_unlike_names_are_never_guessed(monkeypatch):
    _vector([{"label": "CREEK BEACH - SUMMER", "level": "project", "score": 0.66},
             {"label": "CREEK BEACH - BAYSHORE", "level": "project", "score": 0.64}])(monkeypatch)
    assert nr.resolve("Creek Beach") is None
    nr._resolve.cache_clear()
    _vector([{"label": "MARINA PARK", "level": "building", "score": 0.66}])(monkeypatch)
    assert nr.resolve("Random Place") is None


def test_exact_names_are_left_alone_and_plans_are_corrected(monkeypatch):
    monkeypatch.setattr(nr, "_exact", lambda name: name == "Business Bay")
    _vector([{"label": "PALM JUMEIRAH", "level": "area", "score": 0.87}])(monkeypatch)
    assert nr.resolve("Business Bay") is None
    plan = nr.correct_plan({"place": "Palm Jumeira", "standalone_question": "Villa sales in Palm Jumeira this year"})
    assert plan["place"] == "PALM JUMEIRAH" and "PALM JUMEIRAH" in plan["standalone_question"]
    assert "Palm Jumeira" in nr.correction_note(plan)


def test_note_only_for_names_in_this_question():
    plan = {"_name_corrections": [{"asked": "Arabian Ranch 3", "matched": "ARABIAN RANCHES III"}]}
    assert "Arabian Ranches III" in nr.correction_note(plan, "ready villas in Arabian Ranch 3")
    assert nr.correction_note(plan, "which one is the cheapest?") == ""
