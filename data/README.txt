wltp_cycle.csv — official WLTC Class 3b speed trace, 1 Hz, t = 0..1800 s
=======================================================================

Source: UN GTR No. 15 (WLTP), Annex 1, Class 3b vehicle cycle, as tabulated in
the European Commission JRC `wltp` project:
    https://github.com/JRCSTU/wltp  (wltp/cycles/V_class3b.txt)

Integrity check (the JRC project publishes these checksums = sum of the km/h
values, per phase and in total):
    low 11140.3 | medium 17121.2 | high 25782.2 | extra-high 29714.9
    total 83758.6            (verified when this file was written)

Phase distances by trapezoidal integration: 3.095 / 4.756 / 7.162 / 8.254 km,
total 23.266 km; maximum speed 131.3 km/h.

core/wltp.py loads this file automatically. If it is removed or emptied, the
code falls back to a waypoint reconstruction that overstates the aerodynamic
energy term, sum(v^3)/sum(v), by about 11% — every fuel saving would then be
about 11% too high. test/test_wltp.py checks the checksums above.
