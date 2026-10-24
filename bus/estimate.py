"""
First estimate: diesel saved by a front fairing on KSRTC intercity buses on the
Mysuru-Bengaluru corridor.

A fairing that rounds a bus's front edges lowers its drag coefficient. At a
steady cruise speed v the fuel saved per kilometre is

    dF = 0.5 * rho * v^2 * dCd * A / (eta * e_f)        [litres per metre]

with air density rho, frontal area A, marginal engine efficiency eta and the
fuel's lower heating value per litre e_f. Only the expressway share of each
day's kilometres is counted; the city ends of the route are taken to save
nothing, which errs low.

Every input is either SOURCED (a public document, cited) or ASSUMED (a range
to be replaced by data). The estimate is a Monte Carlo over the assumed ranges
and is a planning number, not a prediction. The aerodynamic inputs come from
published wind-tunnel and road tests, not from the section model, which has
no validated skill for the separated wake that dominates a bus's drag.

    python bus/estimate.py
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
from core.coastdown import air_density                              # noqa: E402

KSRTC = json.load(open(os.path.join(HERE, "data", "ksrtc_2024_25.json")))
DIV = "Mysore (R)"

SOURCED = {
    "kmpl": (KSRTC["kmpl_diesel"]["2024_25"][DIV],
             "KSRTC Annual Administration Report 2024-25, Appendix 6 (p. 120)"),
    "km_per_day": (KSRTC["vehicle_utilisation_km_per_day_2024_25"][DIV]["on_vehicles_held"],
                   "same report, Appendix 3 (p. 117): utilisation on vehicles held"),
    "mofussil_buses": (KSRTC["fleet_by_type_2024_25"][DIV]["Leyland mofussil"]
                       + KSRTC["fleet_by_type_2024_25"][DIV]["Tata mofussil"],
                       "same report, Appendix 3: Leyland and Tata mofussil buses"),
    "ncv_diesel_MJ_per_kg": (43.0, "IPCC 2006 Guidelines, Vol. 2, Table 1.2 (gas/diesel oil)"),
    "road_test_saving": (0.117, "McDonald & Palmer 1980, SAE 801404 (abstract): "
                                "11.7% less fuel at a steady 55 mph with a front fairing"),
    "wind_tunnel_drag_cut": ((0.17, 0.27), "same paper: drag reduction on two coach models"),
}

ASSUMED = {                     # (low, high), uniform; replace with data
    "frontal_area_m2": (7.0, 8.0),        # 2.6 m wide x 2.9-3.2 m above the road
    "cd_base": (0.60, 0.80),              # flat-fronted body; confirm in literature
    "drag_cut_fraction": (0.08, 0.20),    # below the 17-27% wind-tunnel range: a
                                          # retrofit on an Indian body is not a
                                          # designed coach fairing
    "eta_marginal": (0.35, 0.42),
    "cruise_kmh": (65.0, 80.0),           # official limits on the expressway are
                                          # 80-100 km/h by vehicle type
    "expressway_km": (115.0, 120.0),      # reported as 118 km; confirm
    "route_km": (140.0, 150.0),           # replace with KSRTC's route km
    "diesel_density_kg_per_L": (0.820, 0.860),  # replace with the supplier's value
    "temp_c": (20.0, 35.0),
    "altitude_m": (750.0, 950.0),         # Mysuru to Bengaluru plateau
    "diesel_rs_per_L": (95.0, 100.0),     # Bengaluru retail, Oct 2026, trackers
}

import argparse                                                     # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--drag-cut", type=float, default=None,
                help="fix the fractional drag reduction (scenario) instead of the assumed range")
ARGS = ap.parse_args()
if ARGS.drag_cut is not None:
    ASSUMED["drag_cut_fraction"] = (ARGS.drag_cut, ARGS.drag_cut)

N = 200_000
rng = np.random.default_rng(2026)
s = {k: rng.uniform(lo, hi, N) for k, (lo, hi) in ASSUMED.items()}

rho = air_density(s["temp_c"], s["altitude_m"])
v = s["cruise_kmh"] / 3.6
e_f = SOURCED["ncv_diesel_MJ_per_kg"][0] * 1e6 * s["diesel_density_kg_per_L"]   # J/L
dCd = s["drag_cut_fraction"] * s["cd_base"]
dF_per_km = 0.5 * rho * v ** 2 * dCd * s["frontal_area_m2"] / (s["eta_marginal"] * e_f) * 1000
cruise_share = s["expressway_km"] / s["route_km"]
km_year = SOURCED["km_per_day"][0] * 365
litres = dF_per_km * cruise_share * km_year
rupees = litres * s["diesel_rs_per_L"]
fuel_per_km = 1.0 / SOURCED["kmpl"][0]                     # the division's average
pct = dF_per_km * cruise_share / fuel_per_km * 100
aero_share = (0.5 * rho * v ** 2 * s["cd_base"] * s["frontal_area_m2"]
              / (s["eta_marginal"] * e_f) * 1000 * cruise_share / fuel_per_km * 100)

q = lambda a: np.percentile(a, [5, 50, 95])
lines = [
    "First estimate: front fairing on a KSRTC intercity bus, Mysuru-Bengaluru",
    f"Monte Carlo, {N} draws over the assumed ranges; median [5th-95th percentile]",
    "",
    f"Diesel saved per bus per year   {q(litres)[1]:7.0f} L   [{q(litres)[0]:.0f} - {q(litres)[2]:.0f}]",
    f"Rupees saved per bus per year   {q(rupees)[1]:7.0f}     [{q(rupees)[0]:.0f} - {q(rupees)[2]:.0f}]",
    f"Share of the bus's diesel        {q(pct)[1]:6.1f} %   [{q(pct)[0]:.1f} - {q(pct)[2]:.1f}]",
    f"Per 100 buses, rupees per year  {q(rupees)[1] * 100 / 1e5:7.1f} lakh",
    "",
    "Consistency check: aerodynamic drag at cruise as a share of the bus's",
    f"average diesel use is {q(aero_share)[1]:.0f}% [{q(aero_share)[0]:.0f} - {q(aero_share)[2]:.0f}].",
    "It must stay below 100%; a high value means the cruise share, speed or",
    "drag inputs are too high for a division that averages "
    f"{SOURCED['kmpl'][0]} km/L.",
    "",
    "Which uncertain input matters most (rank correlation with litres saved):",
]
from scipy.stats import spearmanr                                   # noqa: E402
rank = sorted(((abs(spearmanr(s[k], litres)[0]), k) for k in ASSUMED
               if np.ptp(s[k]) > 0), reverse=True)        # skip inputs held fixed
lines += [f"    {k:24s} {r:.2f}" for r, k in rank]
lines += ["", "Sourced inputs:"]
lines += [f"    {k}: {v_} -- {src}" for k, (v_, src) in SOURCED.items()]
lines += ["", "Assumed ranges (to be replaced by data):"]
lines += [f"    {k}: {lo} to {hi}" for k, (lo, hi) in ASSUMED.items()]

out = "\n".join(lines)
print(out)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
name = ("first_estimate.txt" if ARGS.drag_cut is None
        else f"scenario_drag_cut_{round(ARGS.drag_cut * 100)}pct.txt")
with open(os.path.join(HERE, "results", name), "w", encoding="utf-8") as fh:
    fh.write(out + "\n")
