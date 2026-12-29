# PC-D1 results

The run used 5.4039 runner-hours against 6.8753 planned.
F50 used an attempt cap of 3,000. [GitHub Actions run 52468713953](https://github.com/GVourvachakis/moljax/actions/runs/52468713953)

The plan SHA-256 is `1c741c10cdf16e64b1e1a943f65082259754aa9d26f248e4ab58f0428b78f346`.

All 15 measurement jobs succeeded. The hosted summary step called the PC-M12 module and
failed with `FileNotFoundError` on that module's default-program artifact. The PC-D1 summary
and the tables below were assembled with plain Python from the 15 individually verified
archives. The workflow entry point was corrected afterwards, without another launch.

## Pre-registration checks

| Grid case | Preconditioner | A relative error | Transpose relative error | ν absolute error |
| --- | --- | ---: | ---: | ---: |
| schnakenberg 16² | FFT | 2.0324e-15 | 9.41194e-16 | 0 |
| schnakenberg 16² | mean-field | 2.3329e-13 | 1.88242e-13 | 3.64153e-14 |
| three-field-brusselator 16² | FFT | 1.08684e-15 | 8.28101e-16 | 1.06581e-14 |
| three-field-brusselator 16² | mean-field | 3.26885e-14 | 3.07095e-14 | 4.57412e-14 |

| Core interior residual | FFT relative error | Mean-field relative error |
| --- | ---: | ---: |
| CN | 5.36419e-15 | 1.3186e-14 |
| BDF2 | 8.63851e-16 | 1.18294e-14 |

Core and trial GMRES used the same number of iterations in 24 of 24 comparisons over 12 recorded systems. See the JSON for the counts.
The attempt-cap test stopped with 0 accepted, 3 rejected and 3 total attempts.

## Decisions

| Question | Passing | Required | Holds |
| --- | ---: | --- | --- |
| Q1 | 1441/1441 | all positive ν | Yes |
| Q2 | 548/937 | 80% | No |
| Q3 | 6/281 | 50% | No |
| Q4 | 14/15 | 13 | Yes |
| Q5 | 14/15 | 14 | Yes |
| Q6 | 15/15 | 14 | Yes |

| Limit | Closest cell or problem | Value |
| --- | --- | ---: |
| Q1 | fitzhugh-nagumo-bdf2 solve 2057 | 18 |
| Q2_cell | rescaled-brusselator-bdf2 | 0.654762 |
| Q3_cell | lengyel-epstein-bdf2 | 0.25 |
| Q4 | fitzhugh-nagumo-bdf2 | 0.260708 |
| Q5_K | hopf-cn | 31 |
| Q5_F50 | fitzhugh-nagumo-bdf2 | 0.0135747 |
| Q6_FB | rescaled-brusselator-cn | 0.00375235 |

A positive ν excluded all observed high-iteration cases. A nonpositive ν and the two
signs did not meet the thresholds for identifying hard systems or choosing the
preconditioner. The trial-solve gain met its condition in 14 of 15 cells. The early-state
forecast matched 14 of 15 cells and its selected budget sufficed in all 15.

## Field of values and trial solves

| Population | Systems | Q1 passes / positive ν | Largest k when ν > 0 | Q2 k > 50 / nonpositive ν | Q3 signs differ / eligible | Spearman −ν | Spearman σ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 2378 | 1441/1441 | 18 | 548/937 | 6/281 | 0.976689 | 0.971455 |
| fitzhugh-nagumo | 305 | 246/246 | 18 | 31/59 | 4/23 | 0.985545 | 0.988359 |
| gierer-meinhardt | 322 | 189/189 | 12 | 58/133 | 1/58 | 0.977349 | 0.97106 |
| gray-scott | 166 | 166/166 | 2 | 0/0 | 0/0 | — | — |
| hopf | 150 | 150/150 | 4 | 0/0 | 0/0 | 0.257239 | 0.275274 |
| lengyel-epstein | 304 | 103/103 | 16 | 198/201 | 1/24 | 0.905962 | 0.907285 |
| rescaled-brusselator | 307 | 139/139 | 13 | 106/168 | 0/83 | 0.971971 | 0.960174 |
| schnakenberg | 356 | 153/153 | 11 | 67/203 | 0/55 | 0.983199 | 0.979035 |
| three-field-brusselator | 318 | 146/146 | 16 | 88/172 | 0/38 | 0.978985 | 0.972356 |
| turing | 150 | 149/149 | 14 | 0/1 | 0/0 | 0.856044 | 0.846628 |

## Diagnostic cost and residuals

| Population | Arm | Residual after 50, min / median / max | ν products A / Aᵀ | Trial products A |
| --- | --- | --- | ---: | ---: |
| All | FFT | 6.53787e-12 / 4.64077e-07 / 0.132515 | 69830 / 69830 | 70454 |
| All | mean-field | 5.91063e-12 / 3.38176e-07 / 0.00357479 | 86306 / 86306 | 39568 |
| fitzhugh-nagumo | FFT | 6.53787e-12 / 3.60979e-07 / 0.0353455 | 8513 / 8513 | 4840 |
| fitzhugh-nagumo | mean-field | 7.32095e-12 / 1.76533e-07 / 0.000313256 | 10769 / 10769 | 2558 |
| gierer-meinhardt | FFT | 5.56027e-10 / 4.89844e-07 / 0.0076319 | 8398 / 8398 | 7203 |
| gierer-meinhardt | mean-field | 9.57059e-12 / 4.09523e-07 / 9.98883e-07 | 8290 / 8290 | 5303 |
| gray-scott | FFT | 5.03269e-11 / 7.75645e-10 / 2.97851e-07 | 4150 / 4150 | 332 |
| gray-scott | mean-field | 3.48153e-11 / 5.97731e-10 / 1.66992e-07 | 4150 / 4150 | 332 |
| hopf | FFT | 7.87616e-10 / 1.1548e-08 / 8.93785e-07 | 3762 / 3762 | 448 |
| hopf | mean-field | 7.76434e-10 / 1.14819e-08 / 9.28869e-07 | 3750 / 3750 | 444 |
| lengyel-epstein | FFT | 1.04416e-08 / 0.000422986 / 0.0289464 | 8776 / 8776 | 23163 |
| lengyel-epstein | mean-field | 1.24591e-09 / 4.38148e-06 / 9.5287e-05 | 22768 / 22768 | 13666 |
| rescaled-brusselator | FFT | 2.95267e-09 / 6.4033e-07 / 0.0839691 | 9487 / 9487 | 10797 |
| rescaled-brusselator | mean-field | 5.05248e-11 / 5.81558e-07 / 0.00357479 | 10111 / 10111 | 5591 |
| schnakenberg | FFT | 4.05946e-10 / 5.81076e-07 / 0.0213945 | 11072 / 11072 | 9260 |
| schnakenberg | mean-field | 5.91063e-12 / 4.86385e-07 / 8.42071e-05 | 11336 / 11336 | 5463 |
| three-field-brusselator | FFT | 3.00822e-10 / 6.70044e-07 / 0.132515 | 10518 / 10518 | 13690 |
| three-field-brusselator | mean-field | 1.56891e-10 / 5.10945e-07 / 0.00245822 | 10494 / 10494 | 5664 |
| turing | FFT | 8.12306e-09 / 1.9952e-07 / 8.8089e-07 | 5154 / 5154 | 721 |
| turing | mean-field | 1.01062e-11 / 1.09041e-07 / 9.98936e-07 | 4638 / 4638 | 547 |

σ uses no products with A or Aᵀ. The JSON gives the sampled residuals and the product counts per system, including the early-state diagnostics.

## Forecasts per cell

| Cell | Samples / stride | Q4 predicted / observed | Relative error | K / B | F50 failures | FB failures | ν forecast | σ forecast | max k_M | M50 failures | Q4 / Q5 / Q6 |
| --- | ---: | --- | ---: | --- | ---: | ---: | --- | --- | ---: | ---: | --- |
| three-field-brusselator-cn | 158 / 7 | 2.41924 / 2.44862 | -1.2% | 159 / 199 | 44.1% | 0.3623% | True | True | 56 | 0.1805% | pass / pass / pass |
| fitzhugh-nagumo-cn | 152 / 17 | 1.9124 / 2.0407 | -6.287% | 96 / 120 | 21.27% | 0% | True | True | 64 | 0% | pass / pass / pass |
| gierer-meinhardt-cn | 160 / 7 | 1.36292 / 1.42901 | -4.625% | 83 / 104 | 31.9% | 0.3571% | True | True | 48 | 0.3571% | pass / pass / pass |
| lengyel-epstein-cn | 151 / 41 | 1.71426 / 1.91161 | -10.32% | 190 / 238 | 27.33% | 0% | True | True | 101 | 0% | pass / pass / pass |
| schnakenberg-cn | 177 / 7 | 1.67622 / 1.85851 | -9.809% | 81 / 102 | 40.82% | 0% | True | True | 47 | 0% | pass / pass / pass |
| rescaled-brusselator-cn | 153 / 7 | 1.92378 / 2.31964 | -17.07% | 118 / 148 | 44.47% | 0.3752% | True | True | 44 | 0.1876% | pass / pass / pass |
| three-field-brusselator-bdf2 | 160 / 7 | 2.41497 / 3.01096 | -19.79% | 159 / 199 | 44.07% | 0.3591% | True | True | 72 | 0.1789% | pass / pass / pass |
| hopf-cn | 150 / 849 | 1.00901 / 1.00215 | 0.6841% | 31 / 50 | 0% | 0% | True | False | 3 | 0% | pass / pass / pass |
| rescaled-brusselator-bdf2 | 154 / 7 | 1.93765 / 1.99487 | -2.868% | 108 / 135 | 44.37% | 0.3724% | True | True | 65 | 0.1862% | pass / pass / pass |
| fitzhugh-nagumo-bdf2 | 153 / 17 | 1.87389 / 2.5347 | -26.07% | 96 / 120 | 1.357% | 0% | True | True | 65 | 0% | fail / pass / pass |
| gierer-meinhardt-bdf2 | 162 / 7 | 1.35363 / 1.54009 | -12.11% | 80 / 100 | 0.354% | 0.354% | True | True | 50 | 0.354% | pass / fail / pass |
| lengyel-epstein-bdf2 | 153 / 35 | 1.67952 / 1.90156 | -11.68% | 163 / 204 | 34.9% | 0% | True | True | 92 | 0% | pass / pass / pass |
| schnakenberg-bdf2 | 179 / 7 | 1.71281 / 1.81374 | -5.564% | 80 / 100 | 38.33% | 0% | True | True | 56 | 0% | pass / pass / pass |
| turing-cn | 150 / 29 | 1.3181 / 1.29879 | 1.486% | 18 / 50 | 0% | 0% | False | False | 7 | 0% | pass / pass / pass |
| gray-scott-cn | 166 / 9 | 1 / 1.00067 | -0.0668% | 5 / 50 | 0% | 0% | False | False | 2 | 0% | pass / pass / pass |

| Early forecast | Agreements with the F50 outcome | Available cells |
| --- | ---: | ---: |
| Trial iterations | 14 | 15 |
| Nonpositive ν | 13 | 15 |
| Reaction size above 100 | 14 | 15 |

Cells with k_M above 50 and M50 failures at or below 1%: three-field-brusselator-cn, fitzhugh-nagumo-cn, lengyel-epstein-cn, three-field-brusselator-bdf2, rescaled-brusselator-bdf2, fitzhugh-nagumo-bdf2, lengyel-epstein-bdf2, schnakenberg-bdf2.

## Counted trajectories

Each entry shows attempts / accepted / solver failures / Krylov iterations / JVPs. An asterisk denotes an incomplete integration.

| Cell | Processor | F150 | M150 | F50 | M50 | FB |
| --- | --- | --- | --- | --- | --- | --- |
| three-field-brusselator-cn | INTEL(R) XEON(R) PLATINUM 8573C | 552 / 548 / 2 / 95986 / 100420 | 552 / 548 / 2 / 39200 / 43608 | 3000 / 1673 / 1323 / 1305890 / 1360644* | 554 / 549 / 1 / 33959 / 38347 | 552 / 548 / 2 / 101399 / 105847 |
| fitzhugh-nagumo-cn | AMD EPYC 7763 64-Core Processor | 1290 / 1284 / 0 / 68649 / 75975 | 1290 / 1284 / 0 / 33640 / 40466 | 2069 / 1625 / 440 / 707666 / 741134 | 1290 / 1284 / 0 / 33524 / 40426 | 1290 / 1284 / 0 / 68649 / 75975 |
| gierer-meinhardt-cn | Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz | 560 / 555 / 2 / 54478 / 58888 | 560 / 555 / 2 / 38123 / 42613 | 1282 / 870 / 409 / 516004 / 539284 | 560 / 555 / 2 / 37579 / 42073 | 560 / 555 / 2 / 54511 / 58927 |
| lengyel-epstein-cn | AMD EPYC 7763 64-Core Processor | 3091 / 2808 / 0 / 1552407 / 1586703 | 3091 / 2808 / 0 / 812094 / 845636 | 3000 / 2176 / 820 / 1141185 / 1195161* | 3091 / 2808 / 0 / 724180 / 762870 | 3091 / 2808 / 0 / 1553070 / 1587344 |
| schnakenberg-cn | AMD EPYC 9V45 96-Core Processor | 618 / 612 / 0 / 65074 / 69936 | 618 / 612 / 0 / 35014 / 39876 | 2457 / 1450 / 1003 / 1129607 / 1177617 | 618 / 612 / 0 / 34413 / 39275 | 618 / 612 / 0 / 65037 / 69901 |
| rescaled-brusselator-cn | Intel(R) Xeon(R) 6975P-C | 533 / 526 / 2 / 84843 / 89237 | 533 / 526 / 2 / 36576 / 40848 | 3000 / 1660 / 1334 / 1520168 / 1583154* | 533 / 526 / 1 / 40175 / 44631 | 533 / 526 / 2 / 84840 / 89234 |
| three-field-brusselator-bdf2 | AMD EPYC 7763 64-Core Processor | 557 / 553 / 2 / 78869 / 83191 | 557 / 553 / 2 / 26194 / 30382 | 3000 / 1674 / 1322 / 876130 / 913676* | 559 / 554 / 1 / 25477 / 29679 | 557 / 553 / 2 / 78712 / 83018 |
| hopf-cn | AMD EPYC 7763 64-Core Processor | 63386 / 63384 / 0 / 378306 / 631854 | 63386 / 63384 / 0 / 377493 / 631041 | 3000 / 2998 / 0 / 18103 / 30107* | 63386 / 63384 / 0 / 377493 / 631041 | 63386 / 63384 / 0 / 378306 / 631854 |
| rescaled-brusselator-bdf2 | AMD EPYC 7763 64-Core Processor | 537 / 530 / 2 / 59868 / 63874 | 537 / 530 / 2 / 30011 / 34131 | 3000 / 1663 / 1331 / 790639 / 824451* | 537 / 530 / 1 / 28570 / 32666 | 537 / 530 / 2 / 59841 / 63845 |
| fitzhugh-nagumo-bdf2 | AMD EPYC 9V45 96-Core Processor | 1297 / 1291 / 0 / 59890 / 67522 | 1297 / 1291 / 0 / 23628 / 30988 | 1326 / 1304 / 18 / 76195 / 84875 | 1297 / 1291 / 0 / 23368 / 30728 | 1297 / 1291 / 0 / 59890 / 67522 |
| gierer-meinhardt-bdf2 | AMD EPYC 7763 64-Core Processor | 565 / 560 / 2 / 43968 / 48396 | 565 / 560 / 2 / 28549 / 32953 | 565 / 560 / 2 / 42703 / 47253 | 565 / 560 / 2 / 28504 / 32908 | 565 / 560 / 2 / 43961 / 48395 |
| lengyel-epstein-bdf2 | AMD EPYC 9V74 80-Core Processor | 2677 / 2388 / 0 / 1484009 / 1514053 | 2677 / 2388 / 0 / 780417 / 809361 | 3000 / 1949 / 1047 / 1453858 / 1517814* | 2677 / 2388 / 0 / 706162 / 741592 | 2677 / 2388 / 0 / 1487759 / 1517791 |
| schnakenberg-bdf2 | AMD EPYC 9V45 96-Core Processor | 624 / 618 / 0 / 53264 / 57912 | 624 / 618 / 0 / 29367 / 34005 | 2090 / 1285 / 801 / 498719 / 521497 | 624 / 618 / 0 / 28866 / 33504 | 624 / 618 / 0 / 53207 / 57857 |
| turing-cn | AMD EPYC 9V74 80-Core Processor | 2169 / 2166 / 0 / 20043 / 28723 | 2169 / 2166 / 0 / 15432 / 24112 | 2169 / 2166 / 0 / 20043 / 28723 | 2169 / 2166 / 0 / 15432 / 24112 | 2169 / 2166 / 0 / 20043 / 28723 |
| gray-scott-cn | Intel(R) Xeon(R) 6975P-C | 747 / 745 / 0 / 2994 / 5986 | 747 / 745 / 0 / 2992 / 5984 | 747 / 745 / 0 / 2994 / 5986 | 747 / 745 / 0 / 2992 / 5984 | 747 / 745 / 0 / 2994 / 5986 |

The [JSON assembled from the sealed archives](pc_d1.json) retains all observations and the check results.
