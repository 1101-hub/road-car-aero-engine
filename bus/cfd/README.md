# CFD: front-edge rounding on buses

The bus estimate's largest uncertainty is how much drag a front fairing removes
from a KSRTC body. A panel method cannot answer this: the drag of a square
front comes from the flow separating at the front corners, and potential flow
has no separation. This folder computes it with a Reynolds-averaged
Navier-Stokes solver (OpenFOAM, k-omega SST turbulence model). The solver is
first required to reproduce a full-scale road measurement of the same effect.

## Step 1: validation against the NASA test van

Saltzman & Meyer (NASA TM X-56023, 1974; NASA TP-1999-206574) coast-down
tested a box van at full scale:

| Configuration | Corners | Aerodynamic Cd (on 35.3 ft²) |
|---|---|---|
| A | all square | 1.13 |
| B | four vertical corners rounded, r = 16 in (r/w = 0.2) | 0.68 |

That is a 40% reduction in aerodynamic drag at 60 mph. Reynolds number on
length was 4.4×10⁶ to 1.0×10⁷.

`geometry.py` writes both configurations as half models for a symmetry plane.
The wheel size and position, and a flat box floor in place of the carrier
van's chassis, are assumptions; the report does not give them.

**Pass criteria, fixed before any run:**
1. The computed reduction in drag from A to B lies within 30-50%, which is NASA's 40% ± 10 percentage points.
2. The reduction changes by less than 5 percentage points between the two finest of three meshes.

The absolute Cd is reported but is not a pass criterion: the real van's
exposed chassis raised its drag, and NASA itself attributes its high value of
1.13 to the unsealed underbody.

If the solver fails, it is not used for the bus. The report then states the
failure and the drag reduction stays an assumed range.

### Result: passed (24 October 2026)

All six runs are steady k-omega SST simulations. Cd is the mean over the last
500 iterations and the ± is its standard deviation over that window
(`results_nasa_van.txt`).

| Mesh | Cells (A) | Cd A (square) | Cd B (rounded) | Reduction |
|---|---|---|---|---|
| coarse, h0 = 0.80 m | 0.80M | 0.960 ± 0.011 | 0.576 ± 0.005 | 40.0% |
| medium, h0 = 0.64 m | 1.37M | 0.981 ± 0.006 | 0.582 ± 0.006 | 40.6% |
| fine, h0 = 0.50 m | 2.56M | 0.977 ± 0.004 | 0.574 ± 0.006 | 41.3% |
| NASA (measured) | | 1.13 | 0.68 | 39.8% |

- **Criterion 1** (reduction within 30-50%) passes on all three meshes.
- **Criterion 2** passes: the reduction changes by 0.6 points between the medium and fine meshes.
- **Grid convergence index** (Celik et al. 2008):
  - apparent order 0.97;
  - extrapolated reduction 43.5%;
  - fine-mesh uncertainty ±2.8 points.

  The reduction therefore drifts upward slowly with refinement. The computed value may overstate the measured one by 1.5-3.7 points.
- **Absolute Cd** is 14-16% below NASA's on both configurations. This is consistent with the flat floor used in place of the carrier van's exposed chassis, which NASA blamed for its high Cd.

The method is therefore used for the KSRTC bus. Each result is reported from
the medium and fine meshes, with this ±2.8-point mesh uncertainty and the
possible upward bias stated.

## Step 2: KSRTC bus (Ashwamedha Classic)

Step 1 passed, so the same solver set-up is used on the bus. The set-up files
(`templates/fvSchemes`, `templates/fvSolution`) are byte-for-byte copies from
the validated van cases. `bus_geometry.py` builds the body to the public
dimensions (`../data/ksrtc_bus_geometry.json`), with the two vertical front
corners and the roof-front edge rounded to a radius r. `make_bus_case.py`
writes the case at 75 km/h.

**Plan, fixed before any bus run (30 October 2026):**
1. **Sweep:** r = 0, 0.15, 0.30 and 0.52 m (0.52 m is r/w = 0.2, NASA's rounding), body skirt 0.40 m above the road, coarse mesh (h0 = 0.80 m), 1500 iterations, Cd averaged over the last 500.
2. **Result:** the drag cut from today's radius r1 to a fairing radius r2, (Cd(r1) - Cd(r2)) / Cd(r1).
   - Today's radius is taken as 0.15 m (estimated from photos) until it is measured; the curve is then read at the measured value by linear interpolation between computed radii.
3. **Uncertainty:** each cut carries the van's fine-mesh grid uncertainty of ±2.8 points.
   - The method may overstate a cut by 1.5-3.7 points (step 1). On the van, the coarse mesh gave a cut 1.3 points below the fine one.
4. **Mesh check:** r = 0.15 and 0.52 m are re-run on the medium mesh. The check passes if the cut between them changes by less than 5 points from the coarse value. If it fails, the medium values are used and the failure is reported.
5. **Skirt sensitivity:** r = 0.15 and 0.52 m are re-run with the skirt at 0.30 m, and the change in the cut is reported.
6. **Fuel:** the cut replaces the assumed range in `../estimate.py` (`--drag-cut`).

### Result of the coarse sweep (31 October 2026)

Steps 1-3 and 6 of the plan. Steps 4 (mesh check) and 5 (skirt) have not run
yet. Cd is the mean over the last 500 iterations and the ± is its standard
deviation over that window (`results_bus_sweep.txt`).

| r | r/W | Cells | Cd (on W × (H − skirt) = 7.85 m²) |
|---|---|---|---|
| 0 (square) | 0 | 2.45M | 0.934 ± 0.007 |
| 0.15 m | 0.058 | 2.46M | 0.645 ± 0.008 |
| 0.30 m | 0.115 | 2.46M | 0.378 ± 0.005 |
| 0.52 m | 0.200 | 2.45M | 0.344 ± 0.001 |

- **Cut from r = 0.15 m** (taken as today's radius until measured):
  - to 0.30 m: 41.4%;
  - to 0.52 m: 46.6%.

  Each carries ±2.8 points of mesh uncertainty and may be 1.5-3.7 points too high.
- **Convergence:** in every run the mean Cd over iterations 1001-1250 and 1251-1500 differs by 0.007 or less (largest at r = 0.30 m). All four meshes pass checkMesh.
- **Fuel** (`../estimate.py --drag-cut`), per bus per year, median [5th-95th percentile]:

  | Cut | File | Diesel | Share of the bus's diesel |
  |---|---|---|---|
  | to 0.30 m, 41.4% | `../results/scenario_drag_cut_41pct.txt` | 3,512 L [2,676-4,574] | 12.4% |
  | to 0.52 m, 46.6% | `../results/scenario_drag_cut_47pct.txt` | 3,953 L [3,013-5,148] | 14.0% |
  | 34.9% | `../results/scenario_drag_cut_35pct.txt` | 2,961 L [2,256-3,856] | 10.5% |

  The 34.9% case is the cut to 0.30 m less both the mesh uncertainty and the largest bias.

**Limits of this result:**
- **Most of the drop lies between 0.15 and 0.30 m.**
  - Cd falls from 0.645 to 0.378 there. A drop of this size suggests that the flow separates at the front corners at r = 0.15 m and stays attached at 0.30 m. This has not been checked in the flow fields.
  - The NASA validation tested only the two ends of the curve, square and r/W = 0.2. How well the solver places the switch between separated and attached flow has not been tested against a measurement.
  - The switch is sensitive to the mesh at the corners, the Reynolds number and the oncoming turbulence. The medium-mesh check (step 4, below) tests the mesh part and passed; the Reynolds number and turbulence parts remain untested.
- **The cut depends steeply on today's radius.** Linear interpolation between 0.15 and 0.30 m is a crude stand-in for a curve this steep. If the measured radius falls between them, more radii are needed there; that is a new run, planned separately.
- **The model has none of the real bus's mirrors, wipers, destination board, bumper or windscreen recess, nor its wheel arches and underbody.** Any of these may make the flow separate on the real bus even with a rounder front.

### Mesh check (step 4): passed (31 October 2026)

| Mesh | Cells (r = 0.15 m) | Cd, r = 0.15 m | Cd, r = 0.52 m | Cut 0.15 → 0.52 m |
|---|---|---|---|---|
| coarse, h0 = 0.80 m | 2.46M | 0.645 ± 0.008 | 0.344 ± 0.001 | 46.6% |
| medium, h0 = 0.64 m | 4.31M | 0.636 ± 0.007 | 0.340 ± 0.001 | 46.5% |

- The cut changes by 0.1 points, against the 5-point limit.
- Cd at r = 0.15 m stays high on the finer mesh (0.636 against 0.645), so the high drag at that radius does not come from the coarse mesh.
- Both medium runs pass checkMesh, and their Cd over iterations 1001-1250 and 1251-1500 differs by 0.002 or less.

### First measured buses (31 October 2026): older KMS bodies

Two parked KSRTC buses with KMS bodies were measured (`../data/ksrtc_measurements.json`).
- **Service:** both run city or suburban services. KA-09 F-5712 is a Mysuru "Nagara Saarige".
- **Representativeness:** the measurer reports that Mysuru's buses are not one type. Most are older buses with the same KMS bodies on city and intercity services, so these two stand for them. This is a field observation, not a published source. It is consistent with the fleet's average age of 8.8 years in Mysore Rural.
- **Not covered:** the Ashwamedha Classic is a much boxier body and has not been measured. The CFD model takes its dimensions, and its result still rests on the 0.15 m photo estimate.

| Bus | Corner radius at 1.5 m / 1.0 m | Mean | Cut to 0.52 m | Diesel per bus per year |
|---|---|---|---|---|
| KA-42 F-1976 (Tata) | 0.31 / 0.34 m | 0.326 m | 7.9% | 670 L [511-873], 2.4% |
| KA-09 F-5712 (Ashok Leyland) | 0.34 / 0.27 m | 0.302 m | 8.8% | 747 L [569-972], 2.6% |

- Each radius is 2.414 times a gap read to the nearest cm, so one reading is uncertain by about ±1.2 cm of radius at least.
- Both fronts are about twice as round as the 0.15 m photo estimate, and lie past the steep part of the curve. Rounding them further to 0.52 m cuts drag by 8-9%.
- An Ashwamedha Classic near 0.15 m would gain 41-47% from the same rounding. Its corners have to be measured before this result can be stated.
- The diesel figures use `../estimate.py --drag-cut` (`../results/scenario_drag_cut_8pct.txt`, `_9pct.txt`), which assumes intercity running on the Mysuru-Bengaluru expressway. On city services, which run slower, the saving per bus is smaller.

## Setup and running

The runs use the native Windows build of OpenFOAM v2412 (ESI) with Microsoft
MPI, driven from Git Bash. `of.sh` sets the OpenFOAM environment and runs one
command in a case folder:

    bus/cfd/of.sh <case directory> <command> [arguments...]

It looks for OpenFOAM under `$OFROOT` (default `/d/OpenFOAM/v2412`); set
`OFROOT` if it is installed elsewhere.

Commands run from the repository root.

- NASA van: `python bus/cfd/geometry.py` writes the STLs, `python bus/cfd/make_case.py A_square medium` writes one case, `bash bus/cfd/run_all.sh` meshes and solves the cases in turn, and `python bus/cfd/analyze.py` applies the pass criteria.
- Bus: `python bus/cfd/bus_geometry.py 0.15` writes the STL for a 0.15 m radius, `python bus/cfd/make_bus_case.py 0.15 coarse` writes the case, `bash bus/cfd/run_bus_sweep.sh` runs the pre-registered sweep, and `python bus/cfd/analyze_bus.py` reports the sweep and the mesh check.

Case folders go in `runs/`, which is not committed. On a 10-core laptop a
coarse bus case (about 2.45M cells) takes 1.8-4.9 h for 1,500 iterations.
