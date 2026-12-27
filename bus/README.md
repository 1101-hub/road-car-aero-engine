# Bus aerodynamics: KSRTC intercity buses

Does rounding the front edges of an intercity bus save enough diesel to matter
to Karnataka State Road Transport Corporation (KSRTC)? The first corridor
studied is Mysuru-Bengaluru, most of which runs on the access-controlled
expressway.

## Files

| File | Contents |
|---|---|
| `data/ksrtc_2024_25.json` | Figures transcribed from KSRTC's Annual Administration Report 2024-25: fleet by type, KMPL by division, vehicle utilisation, new bus bodies. Each entry gives its printed page number. |
| `data/ksrtc_bus_geometry.json` | Published dimensions of the Ashwamedha Classic and the Karnataka Sarige, each with its source |
| `data/ksrtc_measurements.json` | Front-corner radii and body heights measured on two KMS-bodied buses (31 October 2026) |
| `estimate.py` | Diesel saved per bus for a given drag reduction, as a Monte Carlo over stated ranges |
| `results/` | Output of `estimate.py`: the first estimate and one file per drag-reduction scenario |
| `cfd/` | OpenFOAM simulations: validation against a NASA road test, then the bus front-rounding sweep ([cfd/README.md](cfd/README.md)) |

## Status

1. **First estimate.** With the drag reduction taken from published coach tests
   (McDonald & Palmer 1980, SAE 801404) and an assumed 8-20% for a retrofit,
   rounder fronts save 1,171 L of diesel per bus per year (5th-95th
   percentile 679-1,841 L), 4.1% of the bus's diesel.
2. **CFD validation passed.** The solver reproduces NASA's full-scale road
   measurement: rounding a box van's vertical corners cut its drag by 39.8% on
   the road and by 41.3% in the simulation (fine mesh). The pass band, fixed
   before any run, was 30-50%.
3. **Bus sweep.** On a model the size of an Ashwamedha Classic at 75 km/h, Cd
   is 0.934, 0.645, 0.378 and 0.344 for front radii of 0, 0.15, 0.30 and
   0.52 m (coarse mesh). Most of the drop lies between 0.15 and 0.30 m, where
   the flow switches from separated to attached. The validation did not test
   that switch.
4. **Measured buses.** Two KMS-bodied buses in Mysuru have front-corner radii
   of 0.30-0.33 m. Rounding them further to 0.52 m cuts drag by 7.9-8.8%, about
   670-750 L of diesel per bus per year.
5. **Not yet measured:** the Ashwamedha Classic, whose front looks boxier.
   Its saving is not stated until its corners are measured.

The section model in `core/` is not used here. Its wake term had no skill
against DrivAerML (`paper/drivaerml/`), and a bus's drag is mostly wake and
front-edge separation.
