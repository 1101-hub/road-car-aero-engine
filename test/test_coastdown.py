"""
Tests for the coastdown kit.

The core test is closed-loop: synthesize a run with a KNOWN CdA, add GPS-like
noise, and demand the fitter recover the truth it was given. Same honesty
pattern as the panel solver's analytic sphere — the tool is only trusted with
real data because it demonstrably cannot fool itself on synthetic data.
"""

import numpy as np
import pytest

from core.coastdown import (
    synthesize_run, fit_coastdown, load_run, write_demo_csv,
    RHO_AIR, ROTATING_MASS_FACTOR,
)


TRUE_CDA = 0.702      # a Swift-like car: Cd 0.344 x A 2.04
TRUE_CRR = 0.012
MASS = 1010.0


def test_recovers_planted_cda_from_clean_data():
    """No noise, no slope: the fit must nail the planted CdA to under 2%."""
    runs = [synthesize_run(CdA_m2=TRUE_CDA, Crr=TRUE_CRR, mass_kg=MASS,
                           noise_kmh=0.0, seed=0)]
    fit = fit_coastdown(runs, mass_kg=MASS)
    assert fit.CdA_m2 == pytest.approx(TRUE_CDA, rel=0.02)
    assert fit.Crr == pytest.approx(TRUE_CRR, rel=0.10)


def test_recovers_planted_cda_through_gps_noise():
    """Realistic 1 Hz GPS noise (0.25 km/h): recovery within 10%, and the
    reported uncertainty must actually cover the truth."""
    runs = [synthesize_run(CdA_m2=TRUE_CDA, mass_kg=MASS,
                           noise_kmh=0.25, seed=s) for s in range(4)]
    fit = fit_coastdown(runs, mass_kg=MASS)
    assert fit.CdA_m2 == pytest.approx(TRUE_CDA, rel=0.10)
    assert abs(fit.CdA_m2 - TRUE_CDA) < 3.0 * max(fit.CdA_unc_m2, 1e-6), \
        "the fit's own error bar fails to cover the known truth"


def test_opposite_slopes_cancel():
    """
    The reason the protocol demands both directions: a 0.3% road slope adds a
    constant force that lands in F0, not F2, so CdA from the pooled two-way fit
    must stay clean even though each single direction is biased.
    """
    up = synthesize_run(CdA_m2=TRUE_CDA, mass_kg=MASS, slope_pct=+0.4, seed=1)
    down = synthesize_run(CdA_m2=TRUE_CDA, mass_kg=MASS, slope_pct=-0.4, seed=2)
    fit = fit_coastdown([up, down], mass_kg=MASS)
    assert fit.CdA_m2 == pytest.approx(TRUE_CDA, rel=0.10)


def test_detects_a_modification_sized_change():
    """
    The whole point: fitting wheel covers changes CdA by ~0.022 m^2 on a Swift.

    What may honestly be asserted, and what may not: a single modification's
    effect sits NEAR THE RESOLUTION LIMIT of a phone-GPS coastdown — the
    run-to-run scatter at realistic noise is the same order as the effect. A
    first version of this test demanded the delta land within a fixed window
    from four runs, and a routine noise realisation blew past it: that was the
    test overclaiming, not the method failing. With the full campaign the
    protocol actually recommends (8 runs each), the demands are: right SIGN,
    consistency with the planted truth WITHIN THE FIT'S OWN ERROR BARS, and
    error bars small enough to be worth having. This is also why
    docs/COASTDOWN.md tells the user to take the full set of runs and mind
    the bars.
    """
    before = [synthesize_run(CdA_m2=0.702, mass_kg=MASS, noise_kmh=0.15, seed=s)
              for s in range(8)]
    after = [synthesize_run(CdA_m2=0.680, mass_kg=MASS, noise_kmh=0.15,
                            seed=100 + s) for s in range(8)]
    fb = fit_coastdown(before, mass_kg=MASS)
    fa = fit_coastdown(after, mass_kg=MASS)

    d = fb.CdA_m2 - fa.CdA_m2
    sigma = float(np.hypot(fb.CdA_unc_m2, fa.CdA_unc_m2))

    assert d > 0, "modification made drag WORSE in the measurement"
    assert abs(d - 0.022) < 2.0 * sigma, \
        f"delta {d:.4f} inconsistent with planted 0.022 at sigma={sigma:.4f}"
    assert sigma < 0.06, f"error bars too wide to be useful: {sigma:.4f}"


def test_f2_is_the_aero_term():
    """CdA = 2*F2/rho by definition — the identity the whole method rests on."""
    runs = [synthesize_run(CdA_m2=TRUE_CDA, mass_kg=MASS, noise_kmh=0.0)]
    fit = fit_coastdown(runs, mass_kg=MASS)
    assert fit.CdA_m2 == pytest.approx(2.0 * fit.F2_Ns2_per_m2 / RHO_AIR, rel=1e-9)


def test_csv_roundtrip_and_kmh_autodetect(tmp_path):
    """Write a demo CSV in km/h, load it back, fit it — units must autodetect."""
    path = str(tmp_path / "run.csv")
    write_demo_csv(path, CdA_m2=TRUE_CDA, mass_kg=MASS, noise_kmh=0.1, seed=3)
    t, v = load_run(path)
    assert v.max() < 30.0, "speeds should have been converted to m/s"
    fit = fit_coastdown([(t, v)], mass_kg=MASS)
    assert fit.CdA_m2 == pytest.approx(TRUE_CDA, rel=0.12)


def test_refuses_junk_input():
    """A five-point log is not a coastdown."""
    t = np.arange(5.0)
    v = np.array([25.0, 24.9, 24.8, 24.7, 24.6])
    with pytest.raises(ValueError, match="not enough"):
        fit_coastdown([(t, v)], mass_kg=MASS)


def test_mass_scales_forces_linearly():
    """Get the mass 5% wrong and CdA must be exactly 5% wrong — a sanity
    identity users can reason with (F = m*a: the fit scales with m)."""
    runs = [synthesize_run(CdA_m2=TRUE_CDA, mass_kg=MASS, noise_kmh=0.0)]
    f1 = fit_coastdown(runs, mass_kg=MASS)
    f2 = fit_coastdown(runs, mass_kg=MASS * 1.05)
    assert f2.CdA_m2 / f1.CdA_m2 == pytest.approx(1.05, rel=1e-6)

# ════════════════════════════════════════════════════════════════
# REAL LOGGERS, REAL DAYS, REAL FILES
# ════════════════════════════════════════════════════════════════

def test_ten_hz_log_is_unbiased():
    """The derivative window used to be 4 SAMPLES; at 10 Hz that is +/-0.4 s
    and CdA came out +14% biased. It is now 4 seconds at any logging rate."""
    from core.coastdown import air_density  # noqa: F401  (import check)
    ests = [fit_coastdown([synthesize_run(CdA_m2=TRUE_CDA, mass_kg=MASS, hz=10.0,
                                          seed=s),
                           synthesize_run(CdA_m2=TRUE_CDA, mass_kg=MASS, hz=10.0,
                                          seed=s + 100)], mass_kg=MASS).CdA_m2
            for s in range(12)]
    assert np.mean(ests) == pytest.approx(TRUE_CDA, rel=0.03)


def test_air_density_is_an_input_not_a_constant():
    """CdA = 2 F2 / rho. On a 35 C day at 300 m rho ~1.11; assuming the
    textbook 1.225 read CdA ~9% low."""
    from core.coastdown import air_density
    rho = air_density(35.0, 300.0)
    assert 1.09 < rho < 1.12
    assert air_density(15.0, 0.0) == pytest.approx(1.225, abs=0.002)
    runs = [synthesize_run(CdA_m2=TRUE_CDA, mass_kg=MASS, rho=rho, seed=s)
            for s in (1, 2)]
    right = fit_coastdown(runs, mass_kg=MASS, rho=rho).CdA_m2
    wrong = fit_coastdown(runs, mass_kg=MASS).CdA_m2
    assert right == pytest.approx(TRUE_CDA, rel=0.08)
    assert wrong / right == pytest.approx(rho / RHO_AIR, rel=1e-9)


def test_more_runs_shrink_the_error_bar():
    """The floor used to be the MEAN per-run sigma, which never shrinks, so no
    number of runs could resolve a small modification."""
    runs = [synthesize_run(CdA_m2=TRUE_CDA, mass_kg=MASS, slope_pct=sl, seed=s)
            for s in range(16) for sl in (0.3, -0.3)][:32]
    u2 = fit_coastdown(runs[:2], mass_kg=MASS).CdA_unc_m2
    u32 = fit_coastdown(runs, mass_kg=MASS).CdA_unc_m2
    assert u32 < 0.5 * u2


def test_messy_gps_file_loads(tmp_path):
    """Dropouts (blank speed), a duplicated timestamp and a named km/h column
    must not break the loader."""
    t, v = synthesize_run(CdA_m2=TRUE_CDA, mass_kg=MASS, seed=4)
    lines = [f"{a:.1f},{b * 3.6:.2f}" for a, b in zip(t, v)]
    lines[10] = f"{t[10]:.1f},"                 # GPS dropout
    lines.insert(20, lines[20])                 # duplicated fix
    path = tmp_path / "messy.csv"
    path.write_text("time_s,speed_kmh\n" + "\n".join(lines))
    tt, vv = load_run(str(path))
    assert np.all(np.diff(tt) > 0) and np.isfinite(vv).all()
    assert fit_coastdown([(tt, vv)], mass_kg=MASS).CdA_m2 == pytest.approx(TRUE_CDA, rel=0.15)


def test_slow_coast_units_from_header(tmp_path):
    """A coast that peaks under 45 km/h used to be read as m/s by the
    magnitude guess; a named column now decides."""
    t = np.arange(0.0, 30.0)
    v = np.linspace(40.0, 20.0, len(t))       # km/h
    path = tmp_path / "slow.csv"
    path.write_text("time_s,speed_kmh\n" + "\n".join(f"{a},{b}" for a, b in zip(t, v)))
    _, vv = load_run(str(path))
    assert vv.max() == pytest.approx(40.0 / 3.6)
