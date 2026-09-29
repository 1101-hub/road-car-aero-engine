# Section model against DrivAerML

Tests of the section model (hypotheses H1-H4) against the DrivAerML dataset:
hybrid RANS-LES simulations of morphed DrivAer notchbacks.

- Ashton, N. et al. (2024). *DrivAerML: High-Fidelity Computational Fluid
  Dynamics Dataset for Road-Car External Aerodynamics.* arXiv:2408.11969.
- Data: <https://huggingface.co/datasets/neashton/drivaerml>, licensed CC BY-SA 4.0.

## Reproduce

```bash
# 1. Section-model inputs from the STL geometry (about 7 s per run)
python paper/drivaerml/extract.py <folder with run_<i>/drivaer_<i>.stl and force_mom_<i>.csv> --runs 1-100
# 2. The hypothesis tests
python paper/drivaerml/analyze.py
```

`extract.py` downloads the small `geo_ref_<i>.csv` files (reference areas) into
`cache/`. `analyze.py` downloads the dataset's `geo_parameters_all.csv` and
`force_mom_all.csv` into the same folder.

## Files

| File | Contents |
|---|---|
| `features/run_<i>.json` | Silhouette readings, drag budget and refit quantities for each run |
| `masks/run_<i>.png` | The exact side silhouette read for each run |
| `results.txt`, `results.json` | Output of `analyze.py` |

The files in `features/` and `masks/` are derived from DrivAerML and are
shared under the same licence, CC BY-SA 4.0.
