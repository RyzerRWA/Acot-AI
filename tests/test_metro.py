from app.retrieval import metro

PLACES = (
    ("Azizi Venice 14", "Dubai South", 24.83699, 55.13842, "project", ("azizi", "venice", "14")),
    ("Azizi Venice 1", "Dubai South", 24.84324, 55.14077, "project", ("azizi", "venice", "1")),
    ("Metro Tower", None, 25.091, 55.325, "project", ("metro", "tower")),
    ("Manarina", None, 24.94, 55.21, "project", ("manarina",)),
    ("Dubai Marina", None, 25.08, 55.14, "community", ("dubai", "marina")),
    ("Jumeirah Village Circle", None, 25.06, 55.21, "community", ("jumeirah", "village", "circle")),
)


def test_place_from_question(monkeypatch):
    monkeypatch.setattr(metro, "_places", lambda: PLACES)
    assert metro.find_place("from azizi vence 14 to how many far the metro ?")[0] == "Azizi Venice 14"  # typo, phase
    assert metro.find_place("is dubai marina close to the metro")[0] == "Dubai Marina"  # not the look-alike Manarina
    assert metro.find_place("how far is JVC from metro")[0] == "Jumeirah Village Circle"  # alias
    assert metro.find_place("how far is the metro") is None  # "metro" alone is not the Metro Tower project


def test_nearest_station_is_sorted():
    near = metro.nearest(25.1912, 55.2604, 3)  # beside Business Bay station
    assert near[0]["station"] == "Business Bay" and near[0]["km"] < 0.2
    assert [s["km"] for s in near] == sorted(s["km"] for s in near)
