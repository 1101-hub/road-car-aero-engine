"""
The web pages must show what the tested Python computes — not a JavaScript
approximation of it.

The recommender used to sum each part's standalone saving in the browser and
add flat +8% / +5% "synergy" bonuses: it overstated a set's saving by 5% on
average and up to 25%. It now looks every set up in a table the exporter built
by running the model itself. These tests read the JSON actually embedded in
the HTML and check it against the model, so a stale export fails loudly.
"""

import json
import os
import re

import pytest

from core.panel_solver import solve_car
from core.modifications import apply_mod_set
from core.recommend_export import MOD_SETTINGS, MOD_ORDER, BUDGET_KEYS, _mod_fns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _payload(page, marker):
    html = open(os.path.join(ROOT, "web", page), encoding="utf-8").read()
    m = re.search(r"/\*%s_START\*/const \w+=(.*?);/\*%s_END\*/" % (marker, marker),
                  html, re.S)
    assert m, f"{page}: no embedded {marker} payload"
    return json.loads(m.group(1))


@pytest.fixture(scope="module")
def reco():
    return _payload("recommend.html", "RECO_DATA")


def test_page_has_no_synergy_bonus_left():
    html = open(os.path.join(ROOT, "web", "recommend.html"), encoding="utf-8").read()
    assert "bonus" not in html.split("/*RECO_DATA_END*/")[1]


@pytest.mark.parametrize("key", ["maruti_swift", "honda_city", "tata_nexon"])
def test_every_embedded_combination_equals_the_model(reco, key):
    car = next(c for c in reco["cars"] if c["id"] == key)
    assert reco["mod_order"] == MOD_ORDER
    base = solve_car(key)
    fns = _mod_fns()
    for mask in range(1, 1 << len(MOD_ORDER)):
        names = [MOD_ORDER[i] for i in range(len(MOD_ORDER)) if mask >> i & 1]
        ms = apply_mod_set(base, [(fns[n], MOD_SETTINGS[n]) for n in names])
        row = car["combos"][mask]
        assert row[0] == pytest.approx(ms.delta_Cd_total, abs=6e-5), (key, names)
        for i, k in enumerate(BUDGET_KEYS):
            assert row[2 + i] == pytest.approx(ms.budget_final[k], abs=6e-5)


def test_embedded_baselines_match_the_solver(reco):
    for car in reco["cars"]:
        assert car["Cd"] == pytest.approx(solve_car(car["id"])["Cd"], abs=6e-4), car["id"]


def test_flow_explorer_numbers_match_the_solver():
    data = _payload("flow_explorer.html", "FLOW_DATA")
    for cfg in data["configs"]:
        assert cfg["Cd"] == pytest.approx(solve_car(cfg["id"])["Cd"], abs=6e-5), cfg["id"]


def test_page_knows_the_diesel_price(reco):
    assert reco["defaults"]["diesel_inr"] < reco["defaults"]["petrol_inr"]


def test_stagnation_marker_is_on_the_nose():
    for cfg in _payload("flow_explorer.html", "FLOW_DATA")["configs"]:
        assert cfg["stag"][0] < 0.15, cfg["id"]


def test_suggested_sets_match_the_combination_table(reco):
    """The page shows a suggested set and the same parts switched on by hand
    as one number, so the two tables have to agree."""
    for car in reco["cars"]:
        for tier in car["tiers"]:
            mask = sum(1 << MOD_ORDER.index(m["id"]) for m in tier["mods"])
            assert car["combos"][mask][0] == pytest.approx(tier["dCd"], abs=1e-4)
