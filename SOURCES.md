# Source documents and datasets

Downloaded copies live in `sources/` on the D: drive and are not committed
(see `.gitignore`). Each can be fetched again from the link given.

| Folder | Document | Link |
|---|---|---|
| `sources/ksrtc/` | KSRTC Annual Administration Reports 2023-24 and 2024-25 (scanned) | <https://ksrtc.karnataka.gov.in/61/annual-administrative-report/en> |
| `sources/ksrtc/` | KSRTC officers' directories (`hods.pdf`, `allmob.pdf`, `e1.pdf`) | <https://ksrtc.karnataka.gov.in/9/contact-us/en> |
| `sources/nasa/` | Saltzman & Meyer, NASA TM X-56023 (1974): rounded vertical corners on a box-shaped ground vehicle | <https://www.osti.gov/servlets/purl/7104927> |
| `sources/nasa/` | Saltzman & Meyer, NASA TP-1999-206574: heavy-duty truck aerodynamic design features | <https://ntrs.nasa.gov/api/citations/19990047711/downloads/19990047711.pdf> |
| `sources/ahmedml/` | AhmedML OpenFOAM case setup and summary tables (CC BY-SA 4.0) | <https://huggingface.co/datasets/neashton/ahmedml> |
| `sources/drivaernetpp/` | DrivAerNet++ drag, frontal-area and parameter tables (CC BY-NC 4.0) | <https://github.com/Mohamedelrefaie/DrivAerNet> |
| `sources/ppac/` | PPAC retail selling prices of petrol and diesel in metro cities, posted 24 Sep 2026 | <https://ppac.gov.in> |
| `sources/goel2016/` | Goel et al. (2016), Transportation Research Part D 44:254-265 | <https://doi.org/10.1016/j.trd.2015.05.006> |

The DrivAerML geometries (about 142 MB per run) are kept outside the
repository, also on D:, and are read by `paper/drivaerml/extract.py`.
