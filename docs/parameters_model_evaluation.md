# Parameters of the model evaluation

Every parameter of the quasi-static model evaluation (Section 3.1.2 and Figure 4 of the
manuscript *Adaptive Center of Gravity Control for Push-Pull Locomotion Rovers on Slopes*)
with its value, unit, source, and note. This table was Table 3 of the first submission; the revised manuscript
refers to this file from its Data Availability Statement. It is written by `pplcog/run_all.py` from
the defaults in `pplcog/params.py`; edit the defaults, not this file.

Sources:

- *photo* = read from the labelled scale of Figure 1(a) of the manuscript;
- *sibling* = published rovers of the same laboratory (Higa, Fujiwara and Iizuka 2024, HFI24;
  Sugimoto, Fujiwara and Iizuka 2025, SFI25);
- *literature* = silica sand No. 5 properties (SFI25), Bekker constants for dry sand
  (Wong 2008, *Theory of Ground Vehicles*, Wo08), and the rigid-wheel model of
  Wong and Reece (1967, WR67);
- *measured* = parameter sheet of the built rover (Q. He, 2026-11-29; wheel correction 2026-12-04);
- *datasheet* = component datasheets quoted on that sheet;
- *assumed* = not available for the present build;
- *manuscript* = design choice stated in the text;
- *study* = design of this evaluation.

All photo and assumed values are estimates with an uncertainty of about +-20 %.

| Parameter | Value | Unit | Source | Note |
|---|---|---|---|---|
| M | 21.9 | kg | measured | parameter sheet of the built rover (Q. He, 2026-11-29): 16.93 kg weighed plus the 5 kg movable mass |
| f = m_m/M | 0.2283 | - | measured | 5 kg movable mass; set by hand, no rail actuator fitted |
| m_{pair}/M | 0.12 | - | assumed | sheet: integrated chassis, not separated; 3D page value |
| L_{max} | 0.375 | m | measured | parameter sheet of the built rover (Q. He, 2026-11-29) |
| L_{max}-L_{min} | 0.18 | m | measured | parameter sheet of the built rover (Q. He, 2026-11-29): wheelbase 195 to 375 mm; stroke used in trials not stated |
| r | 0.085 | m | measured | wheel diameter 170 mm (correction of 2026-12-04) |
| b | 0.06 | m | measured | wheel width 60 mm (correction of 2026-12-04) |
| rail frame | rear | - | assumed | chassis and rail fixed to the rear pair; not stated on the sheet |
| \xi_{rail,0} | -0.111 | m | assumed | rail zero 111 mm behind the rear contact (3D page); swept +-50 mm |
| R | 0.507 | m | measured | parameter sheet of the built rover (Q. He, 2026-11-29): 507 mm usable of a 530 mm rail |
| \xi_b | 0.174 | m | measured | from the measured front-load fraction 0.488 at L = 360 mm, pairs at the contacts |
| h_b | 0.2563 | m | measured | from the base CoG height 203 mm (inclined weighing, corrected 2026-12-04), pairs at r |
| h_{rail} | 0.31 | m | assumed | CoG of the movable mass; mounting plane 282 mm measured, 310 mm assumed |
| N_{min}/(Mg) | 0.1 | - | manuscript | design choice for the stability margin |
| g | 9.81 | m/s^2 | literature |  |
| k_c | 990 | N/m^(n+1) | literature | Wong 2008 dry sand; fallback, not measured for silica sand No. 5 |
| k_\phi | 1.53e+06 | N/m^(n+2) | literature | Wong 2008 dry sand; fallback |
| n | 1.1 | - | literature | Wong 2008 dry sand; fallback |
| c | 761.8 | Pa | literature | silica sand No. 5, SFI25 Table 4 (unit printed as N/m3, read as Pa) |
| \phi_s | 0.3892 | rad | literature | silica sand No. 5, 22.3 deg, SFI25 Table 4 after Matsumoto 2013 |
| K | 0.01 | m | literature | Wong 2008 range 0.001 to 0.025 m as quoted in SFI25 Table 4, log-midpoint |
| s_{ref} | 0.5 | - | assumed | slip at which H_max is evaluated |
| \tau | 0.3 | s | assumed | proposed rail actuator; none fitted |
| v_{max} | 0.3 | m/s | assumed | proposed rail actuator; none fitted |
| a_{max} | 2 | m/s^2 | assumed | proposed rail actuator; none fitted |
| T_{phase} | 2.5 | s | study | peak wheelbase rate of the 180 mm stroke below the 115 mm/s no-load speed (datasheet) |
| \Delta t | 0.002 | s | study | integration step |
| K_p | 0.1 | m | assumed | PI on the load fraction |
| K_i | 0.2 | m/s | assumed | PI on the load fraction |
| \delta x_b/L | 0.03 | - | study | plant mismatch that gives the PI a task |
| f | (0.15, 0.228, 0.3, 0.4) | - | study | swept around the measured 0.228 |
| \theta_{ref} | 20 | deg | study |  |
| \rho^\ast | 1 | - | manuscript | target load ratio |
| seed | 20261001 | - | study | Monte Carlo seed |
| n_{MC} | 200 | - | study | soil and geometry samples |
| cycles | 3 | - | study | simulated PPL cycles |
