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

## Setup (once)

1. In an administrator PowerShell, install Ubuntu on D: (C: is nearly full):
   `wsl --install Ubuntu --location "D:\WSL\Ubuntu"`
   - If `--location` is rejected, run `wsl --update` first.
   - Restart if asked, then open Ubuntu and choose a username and password.
2. In the Ubuntu terminal:
   `bash /mnt/d/PythonProject/bus/cfd/setup_openfoam.sh`

`C:\Users\<you>\.wslconfig` gives WSL 12 GB of RAM and 12 processors, and puts
its swap file on D:.
