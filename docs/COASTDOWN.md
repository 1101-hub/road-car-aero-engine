# Coastdown protocol — measure your car's real CdA

This is the one afternoon that turns this project from a simulation into an
experiment. The method is the industry's own (SAE J2263 road-load
determination — the same procedure that generates the coefficients behind the
official WLTP figures), reduced to what a phone can do.

## Safety first — read before driving

- **Empty road only.** A long, straight, flat stretch with no traffic, no
  pedestrians, no junctions. Early morning on a bypass service road or a
  private test area. You will be decelerating slowly from ~90 km/h with no
  brake lights showing — do not do this anywhere someone can run into you.
- A passenger handles the phone. The driver drives. Nothing else.
- Coasting in neutral means **no engine braking and longer stopping
  distances** — keep your foot over the brake pedal.
- Do not do this in rain, in wind you can feel, or at night.
- You are responsible for complying with local traffic law.

## What you need

- A GPS speed logger that exports CSV. **10 Hz is much better than 1 Hz**: in
  simulation it cuts the scatter of the result about threefold (a dedicated
  10 Hz GNSS logger or a 10 Hz-capable phone app). An OBD-II Bluetooth dongle
  with a logging app also works. GPS speed is accurate to ~0.2 km/h once moving.
- The car's mass with you in it: kerb weight (from the registration papers)
  + your weight + fuel. Accuracy to ±20 kg is fine.
- A calm day. Gusts are the biggest error source: steady wind cancels between
  directions, but gusts do not. Still air at dawn is best.
- The **air temperature** (and your altitude, if you are not near sea level):
  CdA is computed from air density, and a 35 °C day reads ~9% differently from
  the textbook 15 °C.

## Procedure

1. **Warm up** — 15 minutes of driving so tyres and driveline reach working
   temperature (cold tyres read ~20% higher rolling resistance).
2. **Tyre pressures** to placard values, checked warm.
3. Accelerate to **~95 km/h**, settle, then **shift to neutral** and let the
   car coast. Touch nothing — no brakes, no steering beyond keeping straight,
   windows closed, HVAC off.
4. Log until you're below **~20 km/h**, then pull away safely.
5. **Repeat in the opposite direction** on the same stretch. This is not
   optional: averaging opposite directions cancels road slope and any steady
   wind. Do at least 2 runs each way; more is better (see below).
6. Export each run as CSV: two columns, `time_s, speed_kmh` (or `speed_ms`).
   Name the speed column so the loader knows the units; GPS dropouts (blank
   cells) and duplicated timestamps are handled.

## Analysis

```bash
python -m core.coastdown run_north1.csv run_south1.csv run_north2.csv run_south2.csv \
       --mass 1010 --area 2.04 --temp 31 --altitude 200
```

The tool fits the road-load equation `F = F0 + F1·v + F2·v²` to your logs and
reports:

- **CdA ± uncertainty** — your car's measured drag area (the v² coefficient is
  the aerodynamics; nothing else grows with speed squared). The band is the
  larger of the regression error and the run-to-run spread, widened for small
  numbers of runs; in simulation it covers the truth ~70% of the time,
- **Crr** — rolling resistance, from the constant term,
- **Cd**, if you pass the frontal area.

No CSV handy? `python -m core.coastdown --demo` synthesizes a noisy Swift-like
run with a known planted CdA and shows the fitter recovering it — the same
closed-loop honesty check the panel solver gets from the analytic sphere.

## The experiment that matters

First, know what this method can resolve. A Monte Carlo study of this fitter
(simulated coastdowns with GPS noise, random road slope and gusty wind) gives
the smallest change in CdA it detects at 2σ with 80% probability, using 8
run-pairs (16 runs) before and 8 after:

| Logger and conditions | Smallest detectable change |
|---|---|
| 1 Hz phone GPS, calm | 10.4 ± 1.1% of CdA |
| **10 Hz GPS, calm** | **3.8 ± 0.4% of CdA** |
| 10 Hz GPS, 0.5 m/s gusts | 12.4 ± 1.2% |
| 10 Hz GPS, 1 m/s gusts | 23.7 ± 2.4% |

**Wheel covers alone (3.2% of CdA on a Swift) sit below that floor.** Even a
careful before/after test of them alone is likely to come back inconclusive. Test the two parts that need no RTO approval together instead:

1. Baseline: 8 run-pairs on a still morning with a 10 Hz logger, CdA₁.
2. Fit **wheel covers + an underbody panel** (the two modifications that need no
   RTO approval; see `core/compliance.py`).
3. Same week, same road, same tyre pressures, similar temperature: 8 run-pairs,
   CdA₂.
4. **CdA₁ − CdA₂ is the measured effect of the set on your car.**

The model predicts that set is worth ΔCd ≈ 0.035 on a Swift (≈ 0.07 m², ~10% of
CdA), comfortably above the floor. Whether the measurement confirms or corrects
the prediction, you'll know something no simulation could have told you.

## Error sources, honestly

| Source | Size | Mitigation |
|---|---|---|
| Wind (steady) | Large one-way | Both directions, same stretch — it cancels |
| Gusts | Large; does NOT cancel | Still morning; more run-pairs |
| Road slope | Large if one-way | Both directions, same stretch |
| GPS speed noise | ~0.2 km/h | Windowed slope fitting (done by the tool) |
| Logging rate | 1 Hz ~3× noisier than 10 Hz | Use a 10 Hz logger |
| Mass estimate | ±2% | Scales all forces equally — ±2% on CdA |
| Rotating inertia | ±3% | Standard 1.04 factor applied and stated |
| Temperature/density | ±2% per 6 °C | Pass `--temp` (and `--altitude`) |
