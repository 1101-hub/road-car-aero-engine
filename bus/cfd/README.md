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

## Step 2: KSRTC bus

Only after step 1 passes:
- build the Leyland and Tata mofussil body from measured dimensions and photographs;
- compute Cd with the current front and with a fairing;
- replace the assumed 8-20% drag cut in `../estimate.py` with the computed value and its mesh uncertainty.

## Setup (once)

1. In an administrator PowerShell, install Ubuntu on D: (C: is nearly full):
   `wsl --install Ubuntu --location "D:\WSL\Ubuntu"`
   - If `--location` is rejected, run `wsl --update` first.
   - Restart if asked, then open Ubuntu and choose a username and password.
2. In the Ubuntu terminal:
   `bash /mnt/d/PythonProject/bus/cfd/setup_openfoam.sh`

`C:\Users\<you>\.wslconfig` gives WSL 12 GB of RAM and 12 processors, and puts
its swap file on D:.
