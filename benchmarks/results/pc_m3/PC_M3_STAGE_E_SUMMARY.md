# PC-M3 Stage E summary

The per-model restart setting stands. Report solver E as an observation.

Source: `pc_m3_stage_e.json`, `/decision`.

The [hosted workflow](https://github.com/GVourvachakis/moljax/actions/runs/48995188507) at `c5a3b2df37ac3c43606017831adbc9efbd9edaae` returned the paired and control checkpoints as fork Git commits.

Source: `pc_m3_stage_e.json`, `/hosted_run`, `/revision` and `/route`.

## Registered hypotheses

| Hypothesis | Status | Comparison |
| --- | --- | --- |
| HE1 | pass | Control E/D0 median ratios |
| HE2 | fail | Schnakenberg E/D1 medians and E maximum against Stage B B0 minimum |
| HE3 | pass | 7 JVP and 8 endpoint passes from 8 pairs |

Source: `pc_m3_stage_e.json`, `/hypotheses`.

## Control ratios

| Configuration | E / D0 | D0d / D0 |
| --- | --- | --- |
| gray_scott_64_periodic_cn_0.0001_D1 | 1.02628 | 1.012 |
| hopf_64_periodic_cn_0.0001_D1 | 0.994189 | 0.973312 |
| turing_64_periodic_cn_0.0001_D1 | 1.03344 | 1.00054 |

Source: `pc_m3_stage_e.json`, `/hypotheses/HE1/ratios`, and `pc_m3_stage_e.json`, `/descriptive/laptop_D0d_over_D0`.

## Timed Schnakenberg comparisons

| Configuration | E / D1 median | E maximum s | Stage B B0 minimum s |
| --- | --- | --- | --- |
| schnakenberg_64_periodic_cn_0.0001_D1 | 1.21338 | 470.567 | 837.496 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 0.946526 | 215.686 | 1027.37 |

Source: `pc_m3_stage_e.json`, `/hypotheses/HE2/by_configuration`, and `pc_m3_stage_b.json`, `/timing`.

## Hosted pairs and counts

| Configuration | Runner CPU | Arm | Accepted | Rejected | S | E rejection | O | O-terminal | JVPs | Applies | Residuals | Krylov iterations | Exhausted | Newton iterations | Grown cycles | Runner s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| schnakenberg_64_periodic_cn_0.0001_D1 | INTEL(R) XEON(R) PLATINUM 8573C | D1 | 1576 | 1074 | 1070 | 4 | 0 | 0 | 1257746 | 1283487 | 65981 | 1206264 | 23536 | 25741 | — | 843.535 |
| schnakenberg_64_periodic_cn_0.0001_D1 | INTEL(R) XEON(R) PLATINUM 8573C | E | 1576 | 1074 | 1070 | 4 | 0 | 0 | 1257746 | 1283487 | 65981 | 1206264 | 23536 | 25741 | 23989 | 621.502 |
| schnakenberg_64_periodic_cn_1e-06_D1 | Intel(R) Xeon(R) 6975P-C | D1 | 6826 | 1073 | 1068 | 5 | 0 | 0 | 1316214 | 1352458 | 97232 | 1243726 | 22911 | 36244 | — | 810.026 |
| schnakenberg_64_periodic_cn_1e-06_D1 | Intel(R) Xeon(R) 6975P-C | E | 6826 | 1073 | 1068 | 5 | 0 | 0 | 1316214 | 1352458 | 97232 | 1243726 | 22911 | 36244 | 23697 | 570.599 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | INTEL(R) XEON(R) PLATINUM 8573C | D1 | 1552 | 1024 | 1020 | 4 | 0 | 0 | 668933 | 683347 | 39116 | 640105 | 12152 | 14414 | — | 425.854 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | INTEL(R) XEON(R) PLATINUM 8573C | E | 1552 | 1024 | 1020 | 4 | 0 | 0 | 668933 | 683347 | 39116 | 640105 | 12152 | 14414 | 12665 | 313.299 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | Intel(R) Xeon(R) 6975P-C | D1 | 6772 | 995 | 990 | 5 | 0 | 0 | 748985 | 774849 | 72343 | 697257 | 11731 | 25864 | — | 467.245 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | Intel(R) Xeon(R) 6975P-C | E | 6772 | 995 | 990 | 5 | 0 | 0 | 748985 | 774849 | 72343 | 697257 | 11731 | 25864 | 12565 | 316.518 |
| schnakenberg_128_periodic_cn_0.0001_D1 | AMD EPYC 7763 64-Core Processor | D1 | 1028 | 488 | 483 | 5 | 0 | 0 | 628023 | 641628 | 35749 | 600813 | 11340 | 13605 | — | 652.094 |
| schnakenberg_128_periodic_cn_0.0001_D1 | AMD EPYC 7763 64-Core Processor | E | 1196 | 681 | 676 | 5 | 0 | 0 | 743677 | 759505 | 42599 | 712021 | 13604 | 15828 | 14106 | 747.379 |
| schnakenberg_128_periodic_cn_1e-06_D1 | Intel(R) Xeon(R) 6975P-C | D1 | 6406 | 1010 | 1004 | 6 | 0 | 0 | 1212622 | 1246172 | 90137 | 1145522 | 21153 | 33550 | — | 2074.81 |
| schnakenberg_128_periodic_cn_1e-06_D1 | Intel(R) Xeon(R) 6975P-C | E | 6406 | 1010 | 1004 | 6 | 0 | 0 | 1212622 | 1246172 | 90137 | 1145522 | 21153 | 33550 | 21834 | 1862.79 |
| schnakenberg_128_periodic_bdf2_0.0001_D1 | AMD EPYC 7763 64-Core Processor | D1 | 987 | 437 | 430 | 7 | 0 | 0 | 344184 | 352342 | 24382 | 327868 | 5972 | 8158 | — | 355.784 |
| schnakenberg_128_periodic_bdf2_0.0001_D1 | AMD EPYC 7763 64-Core Processor | E | 987 | 437 | 430 | 7 | 0 | 0 | 344184 | 352342 | 24382 | 327868 | 5972 | 8158 | 6420 | 353.134 |
| schnakenberg_128_periodic_bdf2_1e-06_D1 | AMD EPYC 7763 64-Core Processor | D1 | 5907 | 435 | 429 | 6 | 0 | 0 | 426396 | 445088 | 55124 | 389012 | 5797 | 18692 | — | 467.055 |
| schnakenberg_128_periodic_bdf2_1e-06_D1 | AMD EPYC 7763 64-Core Processor | E | 5907 | 435 | 429 | 6 | 0 | 0 | 426396 | 445088 | 55124 | 389012 | 5797 | 18692 | 6619 | 432.346 |

Source: `pc_m3_stage_e.json`, `/hosted_pairs`.

## Hosted controls

| Configuration | Runner CPU | Arm | Accepted | Rejected | S | E rejection | O | O-terminal | JVPs | Applies | Residuals | Krylov iterations | Exhausted | Newton iterations | Grown cycles | Runner s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gray_scott_64_periodic_cn_0.0001_D1 | INTEL(R) XEON(R) PLATINUM 8573C | E | 2504 | 0 | 0 | 0 | 0 | 0 | 12730 | 14627 | 8802 | 8936 | 0 | 1897 | 0 | 13.4515 |
| hopf_64_periodic_cn_0.0001_D1 | INTEL(R) XEON(R) PLATINUM 8573C | E | 7303 | 0 | 0 | 0 | 0 | 0 | 179444 | 208653 | 73024 | 121026 | 0 | 29209 | 0 | 69.7281 |
| turing_64_periodic_cn_0.0001_D1 | INTEL(R) XEON(R) PLATINUM 8573C | E | 360 | 1 | 0 | 1 | 0 | 0 | 17349 | 18758 | 3540 | 14531 | 0 | 1409 | 85 | 11.088 |

Source: `pc_m3_stage_e.json`, `/hosted_controls`.

## Paired interior endpoints

| Configuration | E / D1 JVPs | Relative interior difference |
| --- | --- | --- |
| schnakenberg_64_periodic_cn_0.0001_D1 | 1 | 0 |
| schnakenberg_64_periodic_cn_1e-06_D1 | 1 | 0 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 1 | 0 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 1 | 0 |
| schnakenberg_128_periodic_cn_0.0001_D1 | 1.18416 | 9.27949e-12 |
| schnakenberg_128_periodic_cn_1e-06_D1 | 1 | 0 |
| schnakenberg_128_periodic_bdf2_0.0001_D1 | 1 | 0 |
| schnakenberg_128_periodic_bdf2_1e-06_D1 | 1 | 0 |

Source: `pc_m3_stage_e.json`, `/hosted_pairs`.

## Laptop wall time

| Configuration | Arm | Repetitions | Minimum s | Median s | Maximum s | IQR s |
| --- | --- | --- | --- | --- | --- | --- |
| gray_scott_64_periodic_cn_0.0001_D1 | D0 | 5/5 | 2.871 | 2.94114 | 2.95852 | 0.0189182 |
| gray_scott_64_periodic_cn_0.0001_D1 | D1 | 5/5 | 4.20398 | 4.29812 | 4.34615 | 0.103353 |
| gray_scott_64_periodic_cn_0.0001_D1 | E | 5/5 | 2.98957 | 3.01844 | 3.05362 | 0.0437737 |
| gray_scott_64_periodic_cn_0.0001_D1 | D0d | 5/5 | 2.93553 | 2.97644 | 3.0275 | 0.0351989 |
| hopf_64_periodic_cn_0.0001_D1 | D0 | 5/5 | 37.1356 | 38.9763 | 40.674 | 1.93987 |
| hopf_64_periodic_cn_0.0001_D1 | D1 | 5/5 | 54.4962 | 55.1757 | 57.1316 | 0.959603 |
| hopf_64_periodic_cn_0.0001_D1 | E | 5/5 | 38.667 | 38.7498 | 39.7192 | 0.855131 |
| hopf_64_periodic_cn_0.0001_D1 | D0d | 5/5 | 37.6378 | 37.936 | 40.9581 | 0.707516 |
| turing_64_periodic_cn_0.0001_D1 | D0 | 5/5 | 3.42949 | 3.51379 | 3.5318 | 0.085206 |
| turing_64_periodic_cn_0.0001_D1 | D1 | 5/5 | 5.39408 | 5.53346 | 5.64962 | 0.050536 |
| turing_64_periodic_cn_0.0001_D1 | E | 5/5 | 3.57817 | 3.6313 | 4.42282 | 0.337484 |
| turing_64_periodic_cn_0.0001_D1 | D0d | 5/5 | 3.38671 | 3.51569 | 3.62724 | 0.0736708 |
| schnakenberg_64_periodic_cn_0.0001_D1 | D1 | 3/3 | 375.02 | 379.055 | 444.715 | 34.8476 |
| schnakenberg_64_periodic_cn_0.0001_D1 | E | 3/3 | 453.883 | 459.938 | 470.567 | 8.34212 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | D1 | 1/1 | 227.872 | 227.872 | 227.872 | 0 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | E | 1/1 | 215.686 | 215.686 | 215.686 | 0 |

Source: `pc_m3_stage_e.json`, `/timing`.

## Laptop endpoint identity

| Configuration | E equals D0 | E equals D1 | D0 reference |
| --- | --- | --- | --- |
| gray_scott_64_periodic_cn_0.0001_D1 | yes | yes | Stage E laptop D0 |
| hopf_64_periodic_cn_0.0001_D1 | yes | yes | Stage E laptop D0 |
| turing_64_periodic_cn_0.0001_D1 | no | yes | Stage E laptop D0 |
| schnakenberg_64_periodic_cn_0.0001_D1 | no | no | Stage B laptop B0 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | no | yes | Stage B laptop B0 |

Source: `pc_m3_stage_e.json`, `/descriptive/laptop`, and `pc_m3_stage_b.json`, `/timing`.

## Hosted endpoint identity

| Configuration | E equals D0 | E equals D1 | D0 reference | D1 reference | Grown cycles |
| --- | --- | --- | --- | --- | --- |
| schnakenberg_64_periodic_cn_0.0001_D1 | no | yes | Stage B hosted B0 | Stage E paired D1 | 23989 |
| schnakenberg_64_periodic_cn_1e-06_D1 | no | yes | Stage B hosted B0 | Stage E paired D1 | 23697 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | no | yes | Stage B hosted B0 | Stage E paired D1 | 12665 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | no | yes | Stage B hosted B0 | Stage E paired D1 | 12565 |
| schnakenberg_128_periodic_cn_0.0001_D1 | no | no | Stage B hosted B0 | Stage E paired D1 | 14106 |
| schnakenberg_128_periodic_cn_1e-06_D1 | no | yes | Stage B hosted B0 | Stage E paired D1 | 21834 |
| schnakenberg_128_periodic_bdf2_0.0001_D1 | no | yes | Stage B hosted B0 | Stage E paired D1 | 6420 |
| schnakenberg_128_periodic_bdf2_1e-06_D1 | no | yes | Stage B hosted B0 | Stage E paired D1 | 6619 |
| gray_scott_64_periodic_cn_0.0001_D1 | yes | yes | Stage B hosted B0 | Stage B hosted B1 | 0 |
| hopf_64_periodic_cn_0.0001_D1 | no | no | Stage B hosted B0 | Stage B hosted B1 | 0 |
| turing_64_periodic_cn_0.0001_D1 | no | yes | Stage B hosted B0 | Stage B hosted B1 | 85 |

Source: `pc_m3_stage_e.json`, `/descriptive/hosted`, and `pc_m3_stage_b.json`, `/counts`.

## Protocol and execution notes

The protocol's Stage D opening describes identical endpoints. Stage D's D0/D1 comparison had identical endpoint digests for Gray–Scott and Hopf. Turing's digests differed. The Stage E design and thresholds apply as registered.

Source: `pc_m3_stage_e.json`, `/introductory_qualification`, and `pc_m3_stage_d.json`, `/descriptive/endpoint_identity`.

The laptop block completed 68 trajectories in 4904 s of elapsed wall time.

Source: `pc_m3_stage_e.json`, `/projection/completed_laptop_trajectories` and `/projection/actual_wall_seconds`.

- The laptop rebooted during the initial CN E call. Its interrupted call produced no record. The completed D1 record was retained and the unfinished E repetition resumed manually in the original interleaving. The original two-hour wall budget included the interruption.

Source: `pc_m3_stage_e.json`, `/deviations` and `/projection`.

## Descriptive notes (not registered; no outcome changes)

### Laptop Schnakenberg realizations

| Configuration | Arm | Repetitions | Accepted | Rejected | Endpoint digest | Median s | Median ms per attempt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| schnakenberg_64_periodic_cn_0.0001_D1 | D1 | 3 | 1462 | 945 | `1b07cbfc87591339748eb71929e669d54800619ee3b2110d3773b092daffa5d8` | 379.055 | 157.48 |
| schnakenberg_64_periodic_cn_0.0001_D1 | E | 3 | 1715 | 1227 | `66305f7b799eb22f80bb6ee8c681daf462bde7c8178ba89e43490c6e4134bd21` | 459.938 | 156.34 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | D1 | 1 | 1536 | 1017 | `3e72b6d85bbd44fb8901866c94d8e941ee070a31f44f3db1f5438d4d618e320b` | 227.872 | 89.26 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | E | 1 | 1536 | 1017 | `3e72b6d85bbd44fb8901866c94d8e941ee070a31f44f3db1f5438d4d618e320b` | 215.686 | 84.48 |

Source: `pc_m3_stage_e.json`, `/descriptive/schnakenberg_laptop_realizations`.

One initial JVP and one residual-check JVP per cycle imply one cycle per solve on average when the ratio is 2.

### Hosted extra JVPs per Newton iteration

| Configuration | Arm | (JVPs − Krylov iterations) / Newton iterations |
| --- | --- | --- |
| schnakenberg_128_periodic_bdf2_0.0001_D1 | D1 | 2.0000 |
| schnakenberg_128_periodic_bdf2_0.0001_D1 | E | 2.0000 |
| schnakenberg_128_periodic_bdf2_1e-06_D1 | D1 | 2.0000 |
| schnakenberg_128_periodic_bdf2_1e-06_D1 | E | 2.0000 |
| schnakenberg_128_periodic_cn_0.0001_D1 | D1 | 2.0000 |
| schnakenberg_128_periodic_cn_0.0001_D1 | E | 2.0000 |
| schnakenberg_128_periodic_cn_1e-06_D1 | D1 | 2.0000 |
| schnakenberg_128_periodic_cn_1e-06_D1 | E | 2.0000 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | D1 | 2.0000 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | E | 2.0000 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | D1 | 2.0000 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | E | 2.0000 |
| schnakenberg_64_periodic_cn_0.0001_D1 | D1 | 2.0000 |
| schnakenberg_64_periodic_cn_0.0001_D1 | E | 2.0000 |
| schnakenberg_64_periodic_cn_1e-06_D1 | D1 | 2.0000 |
| schnakenberg_64_periodic_cn_1e-06_D1 | E | 2.0000 |
| gray_scott_64_periodic_cn_0.0001_D1 | E | 2.0000 |
| hopf_64_periodic_cn_0.0001_D1 | E | 2.0000 |
| turing_64_periodic_cn_0.0001_D1 | E | 2.0000 |

Source: `pc_m3_stage_e.json`, `/descriptive/hosted_extra_jvps_per_newton_iteration`.

Runner timing is descriptive. It includes compilation and the observer, with arms run in sequence.

### Hosted runner time

| Configuration | E / D1 seconds | E / D1 seconds per attempt |
| --- | --- | --- |
| schnakenberg_128_periodic_bdf2_0.0001_D1 | 0.993 | 0.993 |
| schnakenberg_128_periodic_bdf2_1e-06_D1 | 0.926 | 0.926 |
| schnakenberg_128_periodic_cn_0.0001_D1 | 1.146 | 0.926 |
| schnakenberg_128_periodic_cn_1e-06_D1 | 0.898 | 0.898 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 0.736 | 0.736 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 0.677 | 0.677 |
| schnakenberg_64_periodic_cn_0.0001_D1 | 0.737 | 0.737 |
| schnakenberg_64_periodic_cn_1e-06_D1 | 0.704 | 0.704 |

Source: `pc_m3_stage_e.json`, `/descriptive/hosted_time_ratios`.

Stage D's hosted pairs contained D1v and D1vg. The no-restart comparison below uses the D1v records.

### Rounding-equivalent realizations

| Configuration | Stage | Arm | Host or CPU model | Accepted | Rejected | Endpoint digest | Pointer in stage JSON |
| --- | --- | --- | --- | --- | --- | --- | --- |
| schnakenberg_64_periodic_cn_0.0001_D1 | B | B1 | laptop CPU (AMD Ryzen 7 5800H) | 1462 | 945 | `1b07cbfc87591339748eb71929e669d54800619ee3b2110d3773b092daffa5d8` | `/timing/schnakenberg_64_periodic_cn_0.0001_D1/records/1` |
| schnakenberg_64_periodic_cn_0.0001_D1 | B | B1 | laptop CPU (AMD Ryzen 7 5800H) | 1462 | 945 | `1b07cbfc87591339748eb71929e669d54800619ee3b2110d3773b092daffa5d8` | `/timing/schnakenberg_64_periodic_cn_0.0001_D1/records/4` |
| schnakenberg_64_periodic_cn_0.0001_D1 | B | B1 | laptop CPU (AMD Ryzen 7 5800H) | 1462 | 945 | `1b07cbfc87591339748eb71929e669d54800619ee3b2110d3773b092daffa5d8` | `/timing/schnakenberg_64_periodic_cn_0.0001_D1/records/7` |
| schnakenberg_64_periodic_cn_0.0001_D1 | B | B1 | AMD EPYC 9V74 80-Core Processor | 1576 | 1074 | `1b2491569c3f10ab2603294ee97948a29acce62f944b845a49b5126249d8ba6a` | `/counts/schnakenberg_64_periodic_cn_0.0001_D1~1B1` |
| schnakenberg_64_periodic_cn_0.0001_D1 | D | D1 | laptop CPU (AMD Ryzen 7 5800H) | 1462 | 945 | `1b07cbfc87591339748eb71929e669d54800619ee3b2110d3773b092daffa5d8` | `/timing/schnakenberg_64_periodic_cn_0.0001_D1/records/0` |
| schnakenberg_64_periodic_cn_0.0001_D1 | D | D1v | laptop CPU (AMD Ryzen 7 5800H) | 1462 | 945 | `1b07cbfc87591339748eb71929e669d54800619ee3b2110d3773b092daffa5d8` | `/timing/schnakenberg_64_periodic_cn_0.0001_D1/records/1` |
| schnakenberg_64_periodic_cn_0.0001_D1 | D | D1 | laptop CPU (AMD Ryzen 7 5800H) | 1462 | 945 | `1b07cbfc87591339748eb71929e669d54800619ee3b2110d3773b092daffa5d8` | `/timing/schnakenberg_64_periodic_cn_0.0001_D1/records/3` |
| schnakenberg_64_periodic_cn_0.0001_D1 | D | D1v | laptop CPU (AMD Ryzen 7 5800H) | 1462 | 945 | `1b07cbfc87591339748eb71929e669d54800619ee3b2110d3773b092daffa5d8` | `/timing/schnakenberg_64_periodic_cn_0.0001_D1/records/4` |
| schnakenberg_64_periodic_cn_0.0001_D1 | D | D1 | laptop CPU (AMD Ryzen 7 5800H) | 1462 | 945 | `1b07cbfc87591339748eb71929e669d54800619ee3b2110d3773b092daffa5d8` | `/timing/schnakenberg_64_periodic_cn_0.0001_D1/records/6` |
| schnakenberg_64_periodic_cn_0.0001_D1 | D | D1v | laptop CPU (AMD Ryzen 7 5800H) | 1462 | 945 | `1b07cbfc87591339748eb71929e669d54800619ee3b2110d3773b092daffa5d8` | `/timing/schnakenberg_64_periodic_cn_0.0001_D1/records/7` |
| schnakenberg_64_periodic_cn_0.0001_D1 | D | D1v | AMD EPYC 9V74 80-Core Processor | 1576 | 1074 | `1b2491569c3f10ab2603294ee97948a29acce62f944b845a49b5126249d8ba6a` | `/hosted_pairs/schnakenberg_64_periodic_cn_0.0001_D1/arms/D1v` |
| schnakenberg_64_periodic_cn_0.0001_D1 | E | D1 | laptop CPU (AMD Ryzen 7 5800H) | 1462 | 945 | `1b07cbfc87591339748eb71929e669d54800619ee3b2110d3773b092daffa5d8` | `/timing/schnakenberg_64_periodic_cn_0.0001_D1/records/0` |
| schnakenberg_64_periodic_cn_0.0001_D1 | E | E | laptop CPU (AMD Ryzen 7 5800H) | 1715 | 1227 | `66305f7b799eb22f80bb6ee8c681daf462bde7c8178ba89e43490c6e4134bd21` | `/timing/schnakenberg_64_periodic_cn_0.0001_D1/records/1` |
| schnakenberg_64_periodic_cn_0.0001_D1 | E | D1 | laptop CPU (AMD Ryzen 7 5800H) | 1462 | 945 | `1b07cbfc87591339748eb71929e669d54800619ee3b2110d3773b092daffa5d8` | `/timing/schnakenberg_64_periodic_cn_0.0001_D1/records/2` |
| schnakenberg_64_periodic_cn_0.0001_D1 | E | E | laptop CPU (AMD Ryzen 7 5800H) | 1715 | 1227 | `66305f7b799eb22f80bb6ee8c681daf462bde7c8178ba89e43490c6e4134bd21` | `/timing/schnakenberg_64_periodic_cn_0.0001_D1/records/3` |
| schnakenberg_64_periodic_cn_0.0001_D1 | E | D1 | laptop CPU (AMD Ryzen 7 5800H) | 1462 | 945 | `1b07cbfc87591339748eb71929e669d54800619ee3b2110d3773b092daffa5d8` | `/timing/schnakenberg_64_periodic_cn_0.0001_D1/records/4` |
| schnakenberg_64_periodic_cn_0.0001_D1 | E | E | laptop CPU (AMD Ryzen 7 5800H) | 1715 | 1227 | `66305f7b799eb22f80bb6ee8c681daf462bde7c8178ba89e43490c6e4134bd21` | `/timing/schnakenberg_64_periodic_cn_0.0001_D1/records/5` |
| schnakenberg_64_periodic_cn_0.0001_D1 | E | D1 | INTEL(R) XEON(R) PLATINUM 8573C | 1576 | 1074 | `1b2491569c3f10ab2603294ee97948a29acce62f944b845a49b5126249d8ba6a` | `/hosted_pairs/schnakenberg_64_periodic_cn_0.0001_D1/arms/D1` |
| schnakenberg_64_periodic_cn_0.0001_D1 | E | E | INTEL(R) XEON(R) PLATINUM 8573C | 1576 | 1074 | `1b2491569c3f10ab2603294ee97948a29acce62f944b845a49b5126249d8ba6a` | `/hosted_pairs/schnakenberg_64_periodic_cn_0.0001_D1/arms/E` |
| schnakenberg_128_periodic_cn_0.0001_D1 | B | B1 | AMD EPYC 7763 64-Core Processor | 1028 | 488 | `baf36da0c0d26881a9773eb9cf1b110d8f6e4ff33f15c35f95d9e84d1a0930b6` | `/counts/schnakenberg_128_periodic_cn_0.0001_D1~1B1` |
| schnakenberg_128_periodic_cn_0.0001_D1 | D | D1v | Intel(R) Xeon(R) 6975P-C | 1027 | 487 | `c15d72906afb3978d87a9b282c59c11003add9393efa95d70674fb9d1394af26` | `/hosted_pairs/schnakenberg_128_periodic_cn_0.0001_D1/arms/D1v` |
| schnakenberg_128_periodic_cn_0.0001_D1 | E | D1 | AMD EPYC 7763 64-Core Processor | 1028 | 488 | `baf36da0c0d26881a9773eb9cf1b110d8f6e4ff33f15c35f95d9e84d1a0930b6` | `/hosted_pairs/schnakenberg_128_periodic_cn_0.0001_D1/arms/D1` |
| schnakenberg_128_periodic_cn_0.0001_D1 | E | E | AMD EPYC 7763 64-Core Processor | 1196 | 681 | `7e12826673b4d3150c60f9ed5a0d60591dc3b32ca33e675ed01d5ed2d90acd89` | `/hosted_pairs/schnakenberg_128_periodic_cn_0.0001_D1/arms/E` |

Source: `pc_m3_stage_e.json`, `/descriptive/rounding_equivalent_realizations`.

### Against the laptop default

| Configuration | E / Stage B B0 median | Stage B B1 median s | Stage E D1 median s |
| --- | --- | --- | --- |
| schnakenberg_64_periodic_cn_0.0001_D1 | 0.492 | 371.0 | 379.1 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 0.210 | 229.9 | 227.9 |

Source: `pc_m3_stage_e.json`, `/descriptive/against_default`.
