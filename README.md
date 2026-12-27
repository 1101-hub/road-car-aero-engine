# Aerodynamic drag and fuel model for Indian cars

A low-order physics model that estimates which bolt-on aerodynamic parts
(wheel covers, underbody panel, side skirts, front splitter, rear diffuser, rear
spoiler) reduce a car's fuel use, by how much, at what cost, and whether an
owner in India may fit them. It is the code behind the paper draft in
[`paper/`](paper/). A second study, on the front shape of KSRTC intercity
buses, is in [`bus/`](bus/).

The website runs on precomputed results from the model, with no install:

- [Aero parts calculator](https://1101-hub.github.io/road-car-aero-engine/web/recommend.html): pick a car or enter its size, switch parts on and off, and see the fuel saved with its uncertainty, the parts cost, the payback and the legal check.
- [Airflow](https://1101-hub.github.io/road-car-aero-engine/web/flow_explorer.html): the computed flow around ten car profiles and each car's drag budget.

![Computed flow around the Maruti Suzuki Swift](output/flow_maruti_swift.png)

## How the model works

1. **Flow around the side profile.** The car's side outline is solved as a 2D
   Hess-Smith source-panel problem (1,500 panels). Separation is placed with
   Stratford's criterion, and a base-pressure law sets the wake pressure. A
   fitted factor, K_3D, relieves the 2D result toward 3D flow.
2. **Drag budget.** Total Cd is the sum of six named components:

   | Component | Physics | Source |
   |---|---|---|
   | `Cd_pressure` | Wake and base pressure, from the panel solution | Hoerner Ch. 3; Roshko |
   | `Cd_friction` | Turbulent flat plate, Cf = 0.074/Re^0.2 | Prandtl |
   | `Cd_underbody` | Rough channel: exhaust, sump, suspension | Hucho Ch. 4 |
   | `Cd_wheels` | Four rotating wheels, from their frontal area | Cogotti (1983) |
   | `Cd_cooling` | Radiator and engine-bay flow | Hucho Ch. 4 |
   | `Cd_mirrors` | Mirrors, roof rails, seals, gaps | Hucho Table 4.1 |

3. **Parts.** Each part removes a bounded fraction of one component and can
   never remove more than that component holds:

   | Part | Draws from | Constraint |
   |---|---|---|
   | Wheel covers | `Cd_wheels` | |
   | Underbody panel | `Cd_underbody` | |
   | Side skirts | `Cd_underbody` | ground gap ≥ 50 mm |
   | Front splitter | `Cd_underbody` | depth ≤ 80 mm |
   | Rear diffuser | `Cd_pressure` | angle ≤ 7°, clearance ≥ 120 mm |
   | Rear spoiler | `Cd_pressure` | stall angle ≤ 15°; the gain saturates, so an oversized spoiler adds drag |

   Every part's ΔCd is tested against published wind-tunnel ranges
   (`test/test_modifications.py`). No combination may take a car below
   Cd 0.20, the value Mercedes-Benz reports for the EQS; such a result is
   flagged and never recommended.
4. **Fuel and money.** The drag change is integrated over the official WLTC
   Class 3b speed trace (UN GTR 15, 1 Hz; [data/README.txt](data/README.txt)).
   Prices are ₹102.12 per litre of petrol and ₹95.20 of diesel (PPAC,
   24 September 2026), at 12,200 km per year (Goel et al. 2016).
5. **Optimiser.** A Pareto search over 576 part combinations trades fuel
   saved against installation effort and returns three tiers.
6. **Legal and practical check** ([core/compliance.py](core/compliance.py)).
   Under Motor Vehicles Act 1988 s.52, external body parts are flagged as
   needing RTO approval; wheel covers and the concealed underbody panel are
   not. Belly clearance is checked against the sharpest speed hump in
   IRC:99-2018. The legal reading is marked unverified. It is not legal advice.

### Example: Maruti Suzuki Swift

Model Cd 0.333 (reported value 0.320). Uncertainties are 1σ.

| Tier | Parts | ΔCd | Fuel saved (L/100 km) | Saving (₹/yr) | Parts cost (₹) | Payback (yr) |
|---|---|---|---|---|---|---|
| 1 | wheel covers | 0.011 ± 0.003 | 0.06 ± 0.02 | 711 ± 225 | 1,200-3,500 | 1.3-7.2 |
| 2 | + underbody panel | 0.035 ± 0.010 | 0.19 ± 0.05 | 2,353 ± 657 | 3,700-12,500 | 1.2-7.4 |
| 3 | + rear diffuser | 0.057 ± 0.015 | 0.30 ± 0.08 | 3,796 ± 1,020 | 7,700-24,500 | 1.6-8.8 |

Fuel savings use a constant marginal engine efficiency (0.35 petrol, 0.40
diesel). Across 0.30-0.40 the saving moves by about ±15%, which the
uncertainties above do not include.

## How well it works

### Against reported Cd values

| Car | Model Cd | Reported Cd | Error |
|---|---|---|---|
| Maruti Suzuki Swift (2024) | 0.333 | 0.320 | +4.0% |
| Hyundai i20 (2023) | 0.327 | 0.300 | +9.0% |
| Tata Altroz (2023) | 0.329 | 0.310 | +6.2% |
| Honda City (2023) | 0.266 | 0.280 | −5.0% |
| Maruti Suzuki Dzire (2024) | 0.284 | 0.300 | −5.5% |
| Hyundai Creta (2024) | 0.299 | 0.360 | −17.0% |

The reference values are figures reported in the press. No manufacturer
source has been found for them. Five constants are fitted to these six
cars. The RMS error is 9.0 ± 2.2%. Under leave-one-out cross-validation it is
13.1 ± 4.2%, while predicting the mean of the other cars scores 9.1 ± 2.5%. The
model is therefore not an absolute-Cd predictor. Four further cars (Nexon,
Scorpio-N, Baleno, Punch) have only estimated reference values and are not
counted. The SUVs among them read 15-29% low.

### Against 100 DrivAerML simulations

DrivAerML (Ashton et al. 2024, CC BY-SA 4.0) gives high-fidelity CFD drag for
morphed DrivAer cars. The section model was tested on runs 1-100 against
hypotheses fixed in advance ([paper/drivaerml/](paper/drivaerml/)). Skill is
1 − MSE(model)/MSE(predicting the mean).

| Test | Result | Verdict |
|---|---|---|
| H1: ranks held-out cars better than the mean | skill +0.365 (95% +0.175 to +0.516), 50/50 split; median +0.267 over 200 splits | supported, weak |
| H2: ride-height sensitivity matches CFD | 0.0021 per 10 mm against 0.0045 in CFD (ratio 0.47) | not supported |
| H3: side-profile sensitivities match CFD | no parameter has a significant CFD effect at n = 100 | not testable |
| H4: plan-view shape explains the residuals | R² 0.166, permutation p = 0.003 | supported |

A ridge regression on the same silhouette inputs reaches a median skill of
+0.700. The model's pressure term does not track the CFD (r = +0.05); its
skill comes from the underbody term (r = +0.60). With the constants refitted to
DrivAerML, two of them sit at their bounds and the base pressure is clipped on
every run.

### Limits

- **2D only.** A side section cannot see the plan view, which H4 shows matters.
- **No ground plane** in the 2D solution, which is the likely reason H2 fails.
- **Source panels only.** With no circulation, there is no lift-induced drag
  and no C-pillar vortices.
- **Steady flow, no crosswind.**
- **Photo reader.** It recovers Cd to 3.2% mean on silhouettes rendered from
  the model's own geometry. On the 100 real DrivAerML silhouettes it was
  confident on none. The calculator's seven-landmark tap input has not been
  tested on real photographs either.

## 3D panel solver

`core/aero_3d.py` is a 3D Hess-Smith solver for closed triangulated meshes,
with a ground plane by the method of images and a separation rule for convex
edges. On a sphere the mean |ΔCp| is 0.0055. On the Ahmed body (SAE 840300)
the square back reads 0.259 against the measured 0.250 (+3.6%). The 30° slant
reads 32.6% low, because its measured drag peak is made by C-pillar vortices
that a source method cannot produce. The 12.5° slant reads 40.5% high.

## Measuring a real car

`core/coastdown.py` fits road load F = F0 + F1·v + F2·v² to GPS logs of
coast-downs (the method of SAE J2263) and returns CdA = 2·F2/ρ with an error
bar. With 8 run-pairs before and after fitting a part, the smallest change it
can detect is 3.8 ± 0.4% of CdA with a 10 Hz GPS logger on a calm day, and
10.4 ± 1.1% with a 1 Hz phone. Protocol and safety notes are in
[docs/COASTDOWN.md](docs/COASTDOWN.md).

## Running it

```bash
pip install -r requirements.txt                  # Python 3.10+

python main.py                                   # all cars
python main.py --car maruti_swift                # one car
python main.py --car tata_nexon --legal-only     # only parts needing no RTO approval
python main.py --validate-only                   # solver checks and validation
python -m core.aero_3d                           # sphere and Ahmed body
python -m core.coastdown --demo                  # coastdown fit on synthetic data
python -m core.vision                            # photo reader self-consistency check
python paper/make_figures.py --quick             # every number and figure in the paper

python -m pytest -q test                         # test suite
```

## Layout

```
core/        model: panel solver, geometry, parts, WLTC fuel, optimiser,
             compliance, costs, uncertainty, 3D solver, photo reader, coastdown
index.html   sends visitors to the calculator
web/         the website: calculator, airflow page, shared style and drawing
             code, Anek Latin typeface (SIL Open Font License)
test/        test suite
paper/       paper draft, figure script, audit scripts, DrivAerML test
bus/         KSRTC bus front-shape study (OpenFOAM)
data/        official WLTC Class 3b trace
docs/        coastdown protocol
output/      figures used above
SOURCES.md   origin of every downloaded document and dataset
```

## Bus study

[`bus/`](bus/) asks whether rounder front edges on KSRTC intercity buses save
enough diesel to matter. An OpenFOAM model was first checked against a NASA
full-scale road test, in which rounding a box van's vertical corners cut drag
by 39.8%; it computed 41.3%. On a bus-sized model, drag falls steeply between
front radii of 0.15 and 0.30 m. Two buses measured in Mysuru already have
radii of 0.30-0.33 m. Details are in [bus/README.md](bus/README.md).

## References

- Katz, J. & Plotkin, A. *Low-Speed Aerodynamics*, 2nd ed. Cambridge (2001)
- Stratford, B.S. The prediction of separation of the turbulent boundary layer. *J. Fluid Mech.* 5(1) (1959)
- Hoerner, S.F. *Fluid-Dynamic Drag* (1965)
- Ahmed, S.R., Ramm, G. & Faltin, G. Some salient features of the time-averaged ground vehicle wake. SAE 840300 (1984)
- Senior, A.E. & Zhang, X. The force and pressure of a diffuser-equipped bluff body in ground effect. *J. Fluids Eng.* 123(1), 105-111 (2001)
- Hucho, W.H. *Aerodynamics of Road Vehicles*, 4th ed. SAE (1998)
- Cogotti, A. Aerodynamic characteristics of car wheels. *Int. J. Vehicle Design* (1983)
- Ashton, N. et al. DrivAerML: High-Fidelity Computational Fluid Dynamics Dataset for Road-Car External Aerodynamics. arXiv:2408.11969 (2024)
- UN GTR No. 15, Worldwide harmonized Light vehicles Test Procedure (2015, amended 2018)

## Licence

Code: MIT ([LICENSE](LICENSE)). The files in `paper/drivaerml/features/` and
`paper/drivaerml/masks/` are derived from DrivAerML and are shared under
CC BY-SA 4.0.
