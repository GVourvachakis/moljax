# PC-M3 Stage D summary

Propose only a documented per-model restart setting.
Report ghost decoupling as an observation only.

Source: `pc_m3_stage_d.json`, `/decision`.

The [registered protocol](PC_M3_STAGE_D_PROTOCOL.md) defines the active-basis variant, the paired ghost arm, and the laptop timing conditions.
The [hosted workflow](https://github.com/GVourvachakis/moljax/actions/runs/48923587870) ran the two arms of each pair sequentially and returned each checkpoint by fork Git commit.
The measurement revision is `44e0ece18589391fe000ea859a581224b2515197`. All timed trajectories use the short-horizon warm-up executable for the full horizon.

Source: `pc_m3_stage_d.json`, `/hosted_run`, `/revision`, `/timing`, and `/route`.

## Registered outcomes

| Hypothesis | Status | Registered comparison |
|---|---|---|
| HD1 | fail | Control D1v/D0 ratios |
| HD2 | pass | Schnakenberg D1v maximum below Stage B B0 minimum and D1v median at most D1 median |
| HD3 | fail | Control D0v/D0 ratios |
| HD4 | fail | 4 paired JVP passes and 8 endpoint passes |

Source: `pc_m3_stage_d.json`, `/hypotheses`.

| Control | Median D1v/D0 (HD1) | Median D0v/D0 (HD3) |
|---|---:|---:|
| gray_scott_64_periodic_cn_0.0001_D1 | 1.28316 | 1.2091 |
| hopf_64_periodic_cn_0.0001_D1 | 1.21025 | 1.25984 |
| turing_64_periodic_cn_0.0001_D1 | 1.22073 | 1.38087 |

Source: `pc_m3_stage_d.json`, `/hypotheses/HD1/ratios` and `/hypotheses/HD3/ratios`.

## Hosted pairs

| Configuration | Runner CPU model | Arm | Accepted | Rejected | S | E | O | O-terminal | JVPs | Applies | Residuals | Krylov iterations | Exhausted | Newton iterations | Runner s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| schnakenberg_64_periodic_cn_0.0001_D1 | AMD EPYC 9V74 80-Core Processor | D1v | 1576 | 1074 | 1070 | 4 | 0 | 0 | 1257746 | 1283487 | 65981 | 1206264 | 23536 | 25741 | 334.022 |
| schnakenberg_64_periodic_cn_0.0001_D1 | AMD EPYC 9V74 80-Core Processor | D1vg | 1124 | 564 | 560 | 4 | 0 | 0 | 849843 | 867699 | 43315 | 814131 | 15681 | 17856 | 231.826 |
| schnakenberg_64_periodic_cn_1e-06_D1 | Intel(R) Xeon(R) 6975P-C | D1v | 6826 | 1073 | 1068 | 5 | 0 | 0 | 1316214 | 1352458 | 97232 | 1243726 | 22911 | 36244 | 607.441 |
| schnakenberg_64_periodic_cn_1e-06_D1 | Intel(R) Xeon(R) 6975P-C | D1vg | 6352 | 542 | 537 | 5 | 0 | 0 | 904287 | 931377 | 71466 | 850107 | 15469 | 27090 | 420.263 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | AMD EPYC 9V74 80-Core Processor | D1v | 1507 | 975 | 971 | 4 | 0 | 0 | 634922 | 648682 | 37674 | 607402 | 11498 | 13760 | 177.961 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | AMD EPYC 9V74 80-Core Processor | D1vg | 991 | 403 | 399 | 4 | 0 | 0 | 314924 | 322479 | 20275 | 299814 | 5331 | 7555 | 89.8173 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | Intel(R) Xeon(R) 6975P-C | D1v | 6782 | 1002 | 997 | 5 | 0 | 0 | 738453 | 764114 | 72200 | 687131 | 11531 | 25661 | 338.648 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | Intel(R) Xeon(R) 6975P-C | D1vg | 6233 | 392 | 387 | 5 | 0 | 0 | 372065 | 388899 | 49479 | 338397 | 5139 | 16834 | 168.198 |
| schnakenberg_128_periodic_cn_0.0001_D1 | Intel(R) Xeon(R) 6975P-C | D1v | 1027 | 487 | 482 | 5 | 0 | 0 | 667124 | 681479 | 37019 | 638414 | 12169 | 14355 | 1299.24 |
| schnakenberg_128_periodic_cn_0.0001_D1 | Intel(R) Xeon(R) 6975P-C | D1vg | 992 | 448 | 443 | 5 | 0 | 0 | 677637 | 692161 | 37761 | 648589 | 12446 | 14524 | 1291.8 |
| schnakenberg_128_periodic_cn_1e-06_D1 | AMD EPYC 9V45 96-Core Processor | D1v | 6406 | 1010 | 1004 | 6 | 0 | 0 | 1212622 | 1246172 | 90137 | 1145522 | 21153 | 33550 | 792.942 |
| schnakenberg_128_periodic_cn_1e-06_D1 | AMD EPYC 9V45 96-Core Processor | D1vg | 6249 | 837 | 831 | 6 | 0 | 0 | 1299052 | 1333217 | 86711 | 1230722 | 23251 | 34165 | 819.761 |
| schnakenberg_128_periodic_bdf2_0.0001_D1 | AMD EPYC 9V45 96-Core Processor | D1v | 990 | 441 | 434 | 7 | 0 | 0 | 346695 | 354900 | 24359 | 330285 | 6024 | 8205 | 290.859 |
| schnakenberg_128_periodic_bdf2_0.0001_D1 | AMD EPYC 9V45 96-Core Processor | D1vg | 987 | 437 | 430 | 7 | 0 | 0 | 352771 | 361053 | 29451 | 336207 | 6179 | 8282 | 295.637 |
| schnakenberg_128_periodic_bdf2_1e-06_D1 | AMD EPYC 7763 64-Core Processor | D1v | 5902 | 430 | 424 | 6 | 0 | 0 | 427452 | 446164 | 55133 | 390028 | 5817 | 18712 | 457.786 |
| schnakenberg_128_periodic_bdf2_1e-06_D1 | AMD EPYC 7763 64-Core Processor | D1vg | 5905 | 433 | 427 | 6 | 0 | 0 | 410389 | 427436 | 56867 | 376295 | 6036 | 17047 | 444.883 |

Source: `pc_m3_stage_d.json`, `/hosted_pairs`.

| Configuration | D1vg/D1v JVPs | Relative interior endpoint difference |
|---|---:|---:|
| schnakenberg_64_periodic_cn_0.0001_D1 | 0.675687 | 2.72932e-09 |
| schnakenberg_64_periodic_cn_1e-06_D1 | 0.687036 | 2.58033e-10 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 0.496004 | 2.69283e-10 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 0.503844 | 8.38996e-10 |
| schnakenberg_128_periodic_cn_0.0001_D1 | 1.01576 | 1.82338e-10 |
| schnakenberg_128_periodic_cn_1e-06_D1 | 1.07128 | 1.46112e-09 |
| schnakenberg_128_periodic_bdf2_0.0001_D1 | 1.01753 | 1.28834e-11 |
| schnakenberg_128_periodic_bdf2_1e-06_D1 | 0.960082 | 5.18958e-09 |

Source: `pc_m3_stage_d.json`, `/hosted_pairs`.

## Laptop wall time

| Configuration | Arm | Complete repetitions | Minimum s | Median s | Maximum s | IQR s |
|---|---|---:|---:|---:|---:|---:|
| gray_scott_64_periodic_cn_0.0001_D1 | D0 | 5/5 | 2.87818 | 3.02272 | 3.13789 | 0.0274049 |
| gray_scott_64_periodic_cn_0.0001_D1 | D0v | 5/5 | 3.52797 | 3.65478 | 3.91516 | 0.25889 |
| gray_scott_64_periodic_cn_0.0001_D1 | D1 | 5/5 | 4.23566 | 4.32511 | 4.49466 | 0.167755 |
| gray_scott_64_periodic_cn_0.0001_D1 | D1v | 5/5 | 3.67628 | 3.87863 | 4.23347 | 0.307331 |
| hopf_64_periodic_cn_0.0001_D1 | D0 | 5/5 | 39.4808 | 40.0027 | 40.6892 | 0.341835 |
| hopf_64_periodic_cn_0.0001_D1 | D0v | 5/5 | 48.8854 | 50.3971 | 51.0946 | 1.07066 |
| hopf_64_periodic_cn_0.0001_D1 | D1 | 5/5 | 57.4278 | 59.1885 | 59.8945 | 1.5756 |
| hopf_64_periodic_cn_0.0001_D1 | D1v | 5/5 | 48.2116 | 48.4132 | 49.9272 | 1.43809 |
| turing_64_periodic_cn_0.0001_D1 | D0 | 5/5 | 3.4723 | 3.59789 | 3.71072 | 0.122749 |
| turing_64_periodic_cn_0.0001_D1 | D0v | 5/5 | 4.8059 | 4.96823 | 5.53604 | 0.0958233 |
| turing_64_periodic_cn_0.0001_D1 | D1 | 5/5 | 5.23566 | 5.68705 | 6.02871 | 0.324345 |
| turing_64_periodic_cn_0.0001_D1 | D1v | 5/5 | 3.95313 | 4.39207 | 4.65141 | 0.384538 |
| schnakenberg_64_periodic_cn_0.0001_D1 | D1 | 3/3 | 366.851 | 372.592 | 437.156 | 35.152 |
| schnakenberg_64_periodic_cn_0.0001_D1 | D1v | 3/3 | 321.187 | 322.463 | 358.528 | 18.6705 |
| schnakenberg_64_periodic_cn_0.0001_D1 | D1vg | 3/3 | 228.586 | 229.181 | 229.233 | 0.323637 |
| schnakenberg_64_periodic_cn_0.0001_D1 | D0 (Stage B) | 3/3 | 837.496 | 935.712 | 1102.21 | 132.359 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | D1 | 1/1 | 229.019 | 229.019 | 229.019 | 0 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | D1v | 1/1 | 191.064 | 191.064 | 191.064 | 0 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | D1vg | 1/1 | 93.5384 | 93.5384 | 93.5384 | 0 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | D0 (Stage B) | 1/1 | 1027.37 | 1027.37 | 1027.37 | 0 |

Source: `pc_m3_stage_d.json`, `/timing`. Schnakenberg D0 timings are from `pc_m3_stage_b.json`, `/timing`.

The laptop block completed 72 trajectories in 4701 s of elapsed wall time.

Source: `pc_m3_stage_d.json`, `/projection/completed_laptop_trajectories` and `/projection/actual_wall_seconds`.

## Deviations

- No Stage D execution deviations.

Source: `pc_m3_stage_d.json`, `/deviations` and `/projection`.

## Descriptive notes (not registered; no outcome changes)

### Laptop endpoint identity

| Control | D0 / D0v | D1 / D1v | D0 / D1 |
| --- | --- | --- | --- |
| gray_scott_64_periodic_cn_0.0001_D1 | yes | yes | yes |
| hopf_64_periodic_cn_0.0001_D1 | yes | yes | yes |
| turing_64_periodic_cn_0.0001_D1 | yes | yes | no |

Source: `pc_m3_stage_d.json`, `/descriptive/endpoint_identity`, and `pc_m3_stage_d.json`, `/timing`.

### Schnakenberg laptop counts and endpoints

| Configuration | D1 accepted / rejected | D1v accepted / rejected | D1 / D1v digest |
| --- | --- | --- | --- |
| schnakenberg_64_periodic_cn_0.0001_D1 | 1462/945 | 1462/945 | yes |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 1536/1017 | 1567/1041 | no |

Source: `pc_m3_stage_d.json`, `/descriptive/endpoint_identity`.

### Laptop median time ratios

| Configuration | D1 / D0 | D1v / D1 | D1v / D0v |
| --- | --- | --- | --- |
| gray_scott_64_periodic_cn_0.0001_D1 | 1.43087 | 0.89677 | 1.06125 |
| hopf_64_periodic_cn_0.0001_D1 | 1.47961 | 0.817949 | 0.960634 |
| turing_64_periodic_cn_0.0001_D1 | 1.58066 | 0.772293 | 0.884031 |
| schnakenberg_64_periodic_cn_0.0001_D1 | unavailable | 0.865458 | unavailable |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | unavailable | 0.834271 | unavailable |

Source: `pc_m3_stage_d.json`, `/descriptive/ratios`, and `pc_m3_stage_d.json`, `/timing`.

The per-iteration estimates divide laptop time differences by Stage B hosted B0 Krylov counts. Hopf's endpoint digest agrees with the laptop. For Gray–Scott and Turing the digests differ, so the denominators are approximate.

### Excess laptop time per hosted Krylov iteration

| Control | D0v − D0, µs | D1 − D0, µs | Hosted B0 Krylov iterations | Hosted B0 CPU | Endpoint digest agrees |
| --- | --- | --- | --- | --- | --- |
| gray_scott_64_periodic_cn_0.0001_D1 | 70.732 | 145.747 | 8936 | AMD EPYC 9V74 80-Core Processor | no |
| hopf_64_periodic_cn_0.0001_D1 | 85.886 | 158.526 | 121026 | AMD EPYC 7763 64-Core Processor | yes |
| turing_64_periodic_cn_0.0001_D1 | 93.852 | 143.083 | 14601 | AMD EPYC 9V45 96-Core Processor | no |

Source: `pc_m3_stage_d.json`, `/descriptive/per_iteration_microseconds`, `pc_m3_stage_d.json`, `/timing`, and `pc_m3_stage_b.json`, `/counts`.

### S sample against the Stage B trajectories

| Control | S core-20 counts | Hosted B0 Krylov / Newton | S final 20 / core 20 | Laptop D0v / D0 |
| --- | --- | --- | --- | --- |
| gray_scott_64_periodic_cn_0.0001_D1 | 3, 3, 3, 3, 3 | 4.7106 | 0.938041 | 1.2091 |
| hopf_64_periodic_cn_0.0001_D1 | 4, 4, 4, 4, 4 | 4.14345 | 0.959597 | 1.25984 |
| turing_64_periodic_cn_0.0001_D1 | 3, 3, 3, 4, 4 | 10.3627 | 0.948211 | 1.38087 |

Source: `pc_m3_stage_d.json`, `/descriptive/S_sample`, `stage_c_final.json`, `/S/rows` and `/S/groups`, and `pc_m3_stage_b.json`, `/counts`.

### Hosted Stage D D1v against Stage B B1

| Configuration | Counts match | Digest matches | Stage D D1v CPU | Stage B B1 CPU |
| --- | --- | --- | --- | --- |
| schnakenberg_64_periodic_cn_0.0001_D1 | yes | yes | AMD EPYC 9V74 80-Core Processor | AMD EPYC 9V74 80-Core Processor |
| schnakenberg_64_periodic_cn_1e-06_D1 | yes | yes | Intel(R) Xeon(R) 6975P-C | Intel(R) Xeon(R) 6975P-C |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | no | no | AMD EPYC 9V74 80-Core Processor | Intel(R) Xeon(R) 6975P-C |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | no | no | Intel(R) Xeon(R) 6975P-C | INTEL(R) XEON(R) PLATINUM 8573C |
| schnakenberg_128_periodic_cn_0.0001_D1 | no | no | Intel(R) Xeon(R) 6975P-C | AMD EPYC 7763 64-Core Processor |
| schnakenberg_128_periodic_cn_1e-06_D1 | yes | yes | AMD EPYC 9V45 96-Core Processor | AMD EPYC 9V74 80-Core Processor |
| schnakenberg_128_periodic_bdf2_0.0001_D1 | no | no | AMD EPYC 9V45 96-Core Processor | AMD EPYC 9V45 96-Core Processor |
| schnakenberg_128_periodic_bdf2_1e-06_D1 | no | no | AMD EPYC 7763 64-Core Processor | Intel(R) Xeon(R) 6975P-C |

Source: `pc_m3_stage_d.json`, `/descriptive/hosted_D1v_vs_Stage_B_B1`, `pc_m3_stage_d.json`, `/hosted_pairs`, and `pc_m3_stage_b.json`, `/counts`.

### Ghost decoupling by resolution

| Configuration | D1v S rejections | D1vg S rejections | D1vg / D1v JVPs |
| --- | --- | --- | --- |
| schnakenberg_64_periodic_cn_0.0001_D1 | 1070 | 560 | 0.675687 |
| schnakenberg_64_periodic_cn_1e-06_D1 | 1068 | 537 | 0.687036 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 971 | 399 | 0.496004 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 997 | 387 | 0.503844 |
| schnakenberg_128_periodic_cn_0.0001_D1 | 482 | 443 | 1.01576 |
| schnakenberg_128_periodic_cn_1e-06_D1 | 1004 | 831 | 1.07128 |
| schnakenberg_128_periodic_bdf2_0.0001_D1 | 434 | 430 | 1.01753 |
| schnakenberg_128_periodic_bdf2_1e-06_D1 | 424 | 427 | 0.960082 |

Source: `pc_m3_stage_d.json`, `/descriptive/ghost_by_resolution`.
