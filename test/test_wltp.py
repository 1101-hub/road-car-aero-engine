"""
Tests for Layer 3 — the WLTP drive cycle and fuel arithmetic.

Every fuel, rupee and CO2 saving in this project is proportional to one number
of the drive cycle: integral(v^3) / integral(v). The waypoint reconstruction the
project started with matched every published phase DISTANCE, yet overstated
that number by 10.8% (medium phase +22%) — every saving was ~11% too high. The
official trace now ships in data/wltp_cycle.csv, and these tests make sure it
is the trace in use, intact, and producing the published phase figures.
"""

import numpy as np
import pytest

from core.wltp import (build_wltp_cycle, load_official_trace, WLTC_SPEC,
                       WLTC_TOTAL_KM, compute_savings, FUEL_PRICE_INR)
from core.panel_solver import solve_car

# JRC `wltp` project checksums: the sum of the km/h values per phase.
JRC_PART_CHECKSUMS = [11140.3, 17121.2, 25782.2, 29714.9]
PHASE_SLICES = [(0, 590), (590, 1023), (1023, 1478), (1478, 1801)]


def test_official_trace_is_present_and_in_use():
    tr = load_official_trace()
    assert tr is not None, "data/wltp_cycle.csv is missing: savings would be ~11% high"
    t, v = build_wltp_cycle()
    assert len(t) == 1801 and np.array_equal(v, tr[1])


def test_official_trace_matches_the_jrc_checksums():
    _, v = load_official_trace()
    kmh = np.round(v * 3.6, 1)
    assert kmh.sum() == pytest.approx(83758.6, abs=0.05)
    for (a, b), ref in zip(PHASE_SLICES, JRC_PART_CHECKSUMS):
        assert kmh[a:b].sum() == pytest.approx(ref, abs=0.05)


def test_phase_distances_and_peaks_match_gtr15():
    t, v = build_wltp_cycle()
    total = 0.0
    for name, (t0, t1, dist, vmax) in WLTC_SPEC.items():
        m = (t >= t0) & (t < t1)
        d = np.trapezoid(v[m], dx=1.0) / 1000.0
        total += d
        assert d == pytest.approx(dist, abs=0.002), name
        assert v[m].max() * 3.6 == pytest.approx(vmax, abs=0.05), name
    assert total == pytest.approx(WLTC_TOTAL_KM, abs=0.003)


def test_reconstruction_fallback_overstates_aero_energy(monkeypatch):
    """Documents WHY the official trace matters: the calibrated waypoint
    reconstruction gets the distances right and the aerodynamic moment wrong."""
    import core.wltp as W
    _, v_off = W.build_wltp_cycle()
    monkeypatch.setattr(W, "load_official_trace", lambda *a, **k: None)
    _, v_rec = W.build_wltp_cycle()
    moment = lambda v: np.sum(v ** 3) / np.sum(v)
    assert moment(v_rec) / moment(v_off) - 1 > 0.05


def test_diesel_is_priced_as_diesel():
    b = solve_car("mahindra_scorpio_n")
    s = compute_savings("mahindra_scorpio_n", b["Cd"], b["Cd"] - 0.03)
    assert s.annual_cost_INR == pytest.approx(s.annual_fuel_L * FUEL_PRICE_INR["diesel"])
    assert FUEL_PRICE_INR["diesel"] < FUEL_PRICE_INR["petrol"]
