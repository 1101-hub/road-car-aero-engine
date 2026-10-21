# Bus aerodynamics: KSRTC intercity buses

Does rounding the front edges of an intercity bus save enough diesel to matter
to Karnataka State Road Transport Corporation (KSRTC)? The first corridor
studied is Mysuru-Bengaluru, most of which runs on the access-controlled
expressway.

## Files

| File | Contents |
|---|---|
| `data/ksrtc_2024_25.json` | Figures transcribed from KSRTC's Annual Administration Report 2024-25: fleet by type, KMPL by division, vehicle utilisation, new bus bodies. Each entry gives its printed page number. |
| `estimate.py` | First estimate of the diesel a front fairing saves, as a Monte Carlo over stated ranges |
| `results/first_estimate.txt` | Output of `estimate.py` |

## Status

The estimate's aerodynamic inputs come from published tests on coaches:
- McDonald & Palmer (1980), SAE 801404: a front fairing cut drag by 17-27% in the wind tunnel and fuel use by 11.7% on the road at a steady 88 km/h;
- the range used for a retrofit on an Indian body (8-20%) is an assumption.

The section model in `core/` is not used. Its wake term had no skill against
DrivAerML (`paper/drivaerml/`), and a bus's drag is mostly wake and
front-edge separation.

Every number in `estimate.py` is either sourced, with the citation printed, or
an assumed range. The two inputs that matter most are:
1. the drag reduction a fairing achieves on these buses;
2. the actual cruise speed on the expressway.

The data requested from KSRTC are meant to replace these.
