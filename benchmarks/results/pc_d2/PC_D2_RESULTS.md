# PC-D2 results

The run used 5.2594 runner-hours against 12.7539 planned. The pre-registration checks used a separate 0.0356 runner-hours.
The plan SHA-256 is `72d02fcfb569752303bd4aef8c9fee20dfae1aa750c0ad59700b0fba3ad85901`.
[Hosted run 52507080311](https://github.com/GVourvachakis/moljax/actions/runs/52507080311)

Applied trims: omit step 6 for every cell.

## Validation before registration

| Fields | Dimension | Projected inverse relative error | High-mode relative error | Exact below threshold |
| ---: | ---: | ---: | ---: | --- |
| 2 | 98 | 1.3752e-14 | 1.291e-16 | yes |
| 3 | 147 | 2.701e-14 | 2.5786e-16 | yes |

CN matched 249 attempts and 245 acceptances, and all 16 recorded solve statistics. The timed scan and full-run checks recorded zero backend compile events.

BDF2 matched 251 attempts and 247 acceptances, and all 16 recorded solve statistics. The timed scan and full-run checks recorded zero backend compile events.

## Decisions

| Question | Passing | Required | Holds | Closest cell | Candidate | Value |
| --- | ---: | ---: | --- | --- | --- | ---: |
| Q1 | 81/95 | 86 | no | lengyel-epstein-64-cn | F | 0.23219 |
| Q2 | 17/19 | 17 | yes | three-field-brusselator-64-cn | L5 | 1.1105 |
| Q3 | 6/16 | 8 | no | schnakenberg-128-cn | L6 | 1.2118 |

The decision procedure stays with iterations, and mean-field remains the recommendation. In Lengyel–Epstein BDF2 the replay predicted a gain of 0.898 for L6 and measured 1.600 over the full run. M recorded 883 attempts with seed 62 and took 1,581 with seed 63. In the 64² three-field Brusselator CN cell, every arm took 598 attempts with seed 63, yet L5's forecast gain of 1.157 fell to 0.901. The replay times common successful solves on M's recorded states. The omitted seed-62 full runs leave the contribution of the seed change to the timing gaps unresolved.

Unassessed or missing cells: none.

M reproduced the recorded Newton and Krylov iterations and convergence flags for all 1,256 sampled solves. The common successful set contained 1,255 solves. All six candidates were eligible in every cell.

### Comparisons outside the limits

| Question | Cell | Candidate | Relative forecast error, time ratio or gain |
| --- | --- | --- | ---: |
| Q1 | lengyel-epstein-64-bdf2 | L4 | -27.34% |
| Q1 | lengyel-epstein-64-bdf2 | L5 | -37% |
| Q1 | lengyel-epstein-64-bdf2 | L6 | -43.88% |
| Q1 | lengyel-epstein-64-bdf2 | L8 | -47.21% |
| Q1 | three-field-brusselator-64-cn | F | +67.99% |
| Q1 | three-field-brusselator-64-cn | L5 | +28.49% |
| Q1 | three-field-brusselator-64-cn | L6 | +32.88% |
| Q1 | three-field-brusselator-64-cn | L8 | +39.08% |
| Q1 | three-field-brusselator-64-bdf2 | F | +42.99% |
| Q1 | three-field-brusselator-64-bdf2 | L6 | +27.55% |
| Q1 | three-field-brusselator-64-bdf2 | L8 | +43.9% |
| Q1 | fitzhugh-nagumo-64-bdf2 | F | +36.29% |
| Q1 | rescaled-brusselator-64-bdf2 | L6 | -31.93% |
| Q1 | rescaled-brusselator-64-bdf2 | L8 | -37.76% |
| Q2 | lengyel-epstein-64-bdf2 | M | 1.6002 |
| Q2 | three-field-brusselator-64-cn | L5 | 1.1105 |
| Q3 | lengyel-epstein-64-bdf2 | M | 1 |
| Q3 | rescaled-brusselator-128-cn | L6 | 0.98128 |
| Q3 | three-field-brusselator-128-cn | L6 | 0.99212 |
| Q3 | three-field-brusselator-64-cn | L5 | 0.90051 |
| Q3 | fitzhugh-nagumo-64-cn | L4 | 1.0422 |
| Q3 | three-field-brusselator-64-bdf2 | L4 | 0.96612 |
| Q3 | fitzhugh-nagumo-64-bdf2 | L4 | 0.98039 |
| Q3 | rescaled-brusselator-64-cn | M | 1 |
| Q3 | rescaled-brusselator-64-bdf2 | M | 1 |
| Q3 | schnakenberg-64-bdf2 | L5 | 1.1822 |

Unassessed cells contribute five nonpassing pairs to Q1 and one nonpassing cell to Q2. A stiff unassessed cell also counts against Q3.

## Forecast and measured gains

Each entry is replay forecast / seed-63 measured gain relative to M. An asterisk denotes an unassessed cell.

| Cell | F | M | L4 | L5 | L6 | L8 | Chosen | Fastest | Fastest block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| fitzhugh-nagumo-64-cn | 0.44083 / 0.43143 | 1 / 1 | 1.1244 / 1.0422 | 1.0547 / 0.99569 | 1.0148 / 0.93202 | 0.79348 / 0.70069 | L4 | L4 | L4 |
| fitzhugh-nagumo-64-bdf2 | 0.43216 / 0.31709 | 1 / 1 | 1.0549 / 0.98039 | 0.9684 / 0.81186 | 0.8497 / 0.71953 | 0.59061 / 0.50529 | L4 | M | L4 |
| gierer-meinhardt-64-cn | 0.57961 / 0.62929 | 1 / 1 | 1.1326 / 1.2385 | 1.0858 / 1.1904 | 1.0174 / 1.2462 | 0.64154 / 0.82195 | L4 | L6 | L6 |
| gierer-meinhardt-64-bdf2 | 0.44893 / 0.43371 | 1 / 1 | 1.2816 / 1.3283 | 1.1757 / 1.1627 | 1.0017 / 1.0342 | 0.56913 / 0.60561 | L4 | L4 | L4 |
| gierer-meinhardt-128-cn | 0.56682 / 0.49876 | 1 / 1 | 1.3056 / 1.2312 | 1.3961 / 1.2642 | 1.4735 / 1.3769 | 1.4955 / 1.389 | L8 | L8 | L8 |
| lengyel-epstein-64-cn | 0.38023 / 0.30858 | 1 / 1 | 1.2423 / 1.2337 | 1.5191 / 1.3945 | 1.4617 / 1.4313 | 1.3508 / 1.2787 | L5 | L6 | L6 |
| lengyel-epstein-64-bdf2 | 0.38157 / 0.34426 | 1 / 1 | 0.96735 / 1.3313 | 0.98011 / 1.5557 | 0.89804 / 1.6002 | 0.65819 / 1.2468 | M | L6 | L6 |
| rescaled-brusselator-64-cn | 0.34106 / 0.39162 | 1 / 1 | 0.93421 / 0.80139 | 0.85885 / 1.0118 | 0.7927 / 0.92583 | 0.50407 / 0.61642 | M | L5 | L5 |
| rescaled-brusselator-64-bdf2 | 0.2934 / 0.37364 | 1 / 1 | 0.96181 / 1.0643 | 0.85151 / 1.0198 | 0.64979 / 0.95453 | 0.39651 / 0.63704 | M | L4 | L4 |
| rescaled-brusselator-128-cn | 0.32356 / 0.30707 | 1 / 1 | 1.0347 / 0.86915 | 1.017 / 0.94977 | 1.0469 / 0.98128 | 1.0178 / 0.9874 | L6 | M | L8 |
| schnakenberg-64-cn | 0.51277 / 0.47238 | 1 / 1 | 1.0885 / 1.2056 | 1.1861 / 1.2989 | 1.07 / 1.1713 | 0.59575 / 0.61244 | L5 | L5 | L5 |
| schnakenberg-64-bdf2 | 0.48683 / 0.40093 | 1 / 1 | 1.1629 / 1.1556 | 1.2639 / 1.1822 | 0.98054 / 0.96564 | 0.50257 / 0.47849 | L5 | L5 | L5 |
| schnakenberg-128-cn | 0.42413 / 0.37838 | 1 / 1 | 1.2028 / 1.1181 | 1.3818 / 1.2291 | 1.4424 / 1.2118 | 1.097 / 0.96191 | L6 | L5 | L5 |
| three-field-brusselator-64-cn | 0.24899 / 0.14822 | 1 / 1 | 1.1569 / 0.99212 | 1.157 / 0.90051 | 1.0027 / 0.75461 | 0.59327 / 0.42658 | L5 | M | L4 |
| three-field-brusselator-64-bdf2 | 0.25781 / 0.1803 | 1 / 1 | 1.0486 / 0.96612 | 0.96374 / 0.85005 | 0.84596 / 0.66321 | 0.48016 / 0.33369 | L4 | M | L4 |
| three-field-brusselator-128-cn | 0.2407 / 0.2938 | 1 / 1 | 1.0666 / 0.95743 | 1.132 / 1.0144 | 1.1638 / 0.99212 | 1.0288 / 0.87473 | L6 | L5 | L5 |
| gray-scott-64-cn | 0.94196 / 0.96363 | 1 / 1 | 0.92519 / 0.93887 | 0.91216 / 0.91644 | 0.8469 / 0.83513 | 0.67853 / 0.61892 | M | M | L4 |
| hopf-64-cn | 0.961 / 0.96112 | 1 / 1 | 0.94611 / 0.95969 | 0.93514 / 0.93344 | 0.94239 / 0.90094 | 0.81571 / 0.81362 | M | M | L4 |
| turing-64-cn | 0.50874 / 0.50481 | 1 / 1 | 0.94377 / 0.9791 | 0.85195 / 0.84948 | 0.742 / 0.79664 | 0.49033 / 0.52435 | M | M | L4 |

### Recorded solves and replay eligibility

| Cell | Stride | Sampled attempts | M converged | Common converged | F / L4 / L5 / L6 / L8 failures where M converged | Gates with failures |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| fitzhugh-nagumo-64-cn | 55 | 30 | 60 | 60 | 0 / 0 / 0 / 0 / 0 | — |
| fitzhugh-nagumo-64-bdf2 | 55 | 30 | 60 | 60 | 0 / 0 / 0 / 0 / 0 | — |
| gierer-meinhardt-64-cn | 19 | 32 | 64 | 64 | 0 / 0 / 0 / 0 / 0 | — |
| gierer-meinhardt-64-bdf2 | 21 | 30 | 60 | 60 | 0 / 0 / 0 / 0 / 0 | — |
| gierer-meinhardt-128-cn | 19 | 31 | 62 | 62 | 0 / 0 / 0 / 0 / 0 | — |
| lengyel-epstein-64-cn | 41 | 30 | 59 | 59 | 0 / 0 / 0 / 0 / 0 | — |
| lengyel-epstein-64-bdf2 | 29 | 30 | 60 | 60 | 0 / 0 / 0 / 0 / 0 | — |
| rescaled-brusselator-64-cn | 21 | 31 | 62 | 62 | 0 / 0 / 0 / 0 / 0 | — |
| rescaled-brusselator-64-bdf2 | 21 | 31 | 62 | 62 | 0 / 0 / 0 / 0 / 0 | — |
| rescaled-brusselator-128-cn | 17 | 32 | 64 | 64 | 0 / 0 / 0 / 0 / 0 | — |
| schnakenberg-64-cn | 23 | 32 | 64 | 64 | 0 / 0 / 0 / 0 / 0 | — |
| schnakenberg-64-bdf2 | 23 | 32 | 64 | 64 | 0 / 0 / 0 / 0 / 0 | — |
| schnakenberg-128-cn | 23 | 30 | 60 | 60 | 0 / 0 / 0 / 0 / 0 | — |
| three-field-brusselator-64-cn | 21 | 30 | 60 | 60 | 0 / 0 / 0 / 0 / 0 | — |
| three-field-brusselator-64-bdf2 | 21 | 30 | 60 | 60 | 0 / 0 / 0 / 0 / 0 | — |
| three-field-brusselator-128-cn | 19 | 31 | 62 | 62 | 0 / 0 / 0 / 0 / 0 | — |
| gray-scott-64-cn | 1 | 76 | 152 | 152 | 0 / 0 / 0 / 0 / 0 | — |
| hopf-64-cn | 203 | 30 | 60 | 60 | 0 / 0 / 0 / 0 / 0 | — |
| turing-64-cn | 11 | 30 | 60 | 60 | 0 / 0 / 0 / 0 / 0 | — |

## Full-run timing

Entries are median seconds, with a range across warmed trials when more than one trial was run.

| Cell | Processor | F | M | L4 | L5 | L6 | L8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fitzhugh-nagumo-64-cn | AMD EPYC 9V74 80-Core Processor | 22.971 [22.964–23.122] | 9.9102 [9.4466–10.504] | 9.5089 [9.5066–9.5852] | 9.9531 [9.9146–9.9994] | 10.633 [10.531–10.67] | 14.143 [13.85–14.302] |
| fitzhugh-nagumo-64-bdf2 | Intel(R) Xeon(R) 6973P-C | 25.955 [25.944–26.042] | 8.23 [8.2088–8.3748] | 8.3946 [8.2132–8.4532] | 10.137 [10.029–10.214] | 11.438 [11.367–11.561] | 16.288 [16.195–16.475] |
| gierer-meinhardt-64-cn | AMD EPYC 9V74 80-Core Processor | 19.296 [19.292–19.361] | 12.143 [12.078–12.162] | 9.8044 [9.3262–9.8524] | 10.2 [10.184–10.224] | 9.7443 [9.3713–9.7565] | 14.773 [14.716–14.927] |
| gierer-meinhardt-64-bdf2 | Intel(R) Xeon(R) 6975P-C | 19.37 [19.26–20.129] | 8.4008 [8.3798–8.4247] | 6.3247 [6.3109–6.3758] | 7.2254 [7.1988–7.2455] | 8.1228 [8.0873–8.1593] | 13.872 [13.841–13.916] |
| gierer-meinhardt-128-cn | Intel(R) Xeon(R) 6973P-C | 108.16 | 53.944 [53.227–54.571] | 43.816 [43.381–44.156] | 42.669 [41.925–43.195] | 39.177 [38.335–39.862] | 38.837 [38.237–39.62] |
| lengyel-epstein-64-cn | AMD EPYC 9V45 96-Core Processor | 233.65 | 72.1 [70.442–72.279] | 58.443 [57.136–58.595] | 51.703 [49.845–52.157] | 50.374 [48.971–50.433] | 56.387 [56.11–57.391] |
| lengyel-epstein-64-bdf2 | AMD EPYC 9V74 80-Core Processor | 304.09 | 104.69 [100.31–106.47] | 78.635 [76.759–80.194] | 67.291 [65.94–68.711] | 65.423 [65.084–67.439] | 83.968 [83.767–86.37] |
| rescaled-brusselator-64-cn | AMD EPYC 9V74 80-Core Processor | 26.233 [26.222–26.334] | 10.273 [10.228–10.47] | 12.819 [12.435–12.872] | 10.153 [10.146–10.174] | 11.096 [10.834–11.225] | 16.666 [16.653–16.77] |
| rescaled-brusselator-64-bdf2 | Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz | 47.494 [47.472–47.553] | 17.746 [17.682–17.829] | 16.674 [16.519–16.784] | 17.402 [17.183–17.767] | 18.591 [18.403–18.724] | 27.857 [27.57–27.898] |
| rescaled-brusselator-128-cn | AMD EPYC 7763 64-Core Processor | 91.506 | 28.099 [28.023–28.564] | 32.329 [32.328–32.69] | 29.585 [29.54–29.688] | 28.635 [28.613–28.647] | 28.457 [28.4–28.518] |
| schnakenberg-64-cn | AMD EPYC 7763 64-Core Processor | 22.62 [22.526–22.756] | 10.685 [10.135–10.844] | 8.8632 [8.8018–9.0882] | 8.2268 [8.2247–8.2431] | 9.1225 [9.1087–9.1648] | 17.447 [17.242–17.601] |
| schnakenberg-64-bdf2 | AMD EPYC 9V45 96-Core Processor | 11.046 [11.014–11.062] | 4.4285 [4.4–4.4725] | 3.8323 [3.7794–3.8391] | 3.746 [3.7232–3.8359] | 4.5861 [4.5197–4.6595] | 9.2553 [9.188–9.2624] |
| schnakenberg-128-cn | AMD EPYC 7763 64-Core Processor | 73.546 | 27.828 [27.788–27.854] | 24.888 [24.76–25.038] | 22.642 [22.413–22.742] | 22.964 [22.938–23.083] | 28.93 [28.873–28.936] |
| three-field-brusselator-64-cn | Intel(R) Xeon(R) 6975P-C | 140.56 [140.36–140.71] | 20.833 [20.599–20.9] | 20.998 [20.676–21.048] | 23.134 [23.022–23.282] | 27.608 [27.588–27.668] | 48.837 [48.524–48.842] |
| three-field-brusselator-64-bdf2 | Intel(R) Xeon(R) 6973P-C | 91.896 [91.067–92.586] | 16.569 [16.51–16.619] | 17.15 [16.748–17.161] | 19.491 [19.452–19.721] | 24.982 [24.879–25.325] | 49.653 [48.346–49.695] |
| three-field-brusselator-128-cn | Intel(R) Xeon(R) 6975P-C | 266.82 | 78.393 [77.798–78.417] | 81.878 [81.692–82.45] | 77.281 [76.981–77.709] | 79.015 [78.185–79.103] | 89.62 [88.949–90.056] |
| gray-scott-64-cn | AMD EPYC 7763 64-Core Processor | 0.15446 [0.1496–0.16202] | 0.14884 [0.14499–0.15452] | 0.15853 [0.15772–0.16101] | 0.16242 [0.16115–0.16397] | 0.17823 [0.17566–0.17852] | 0.24049 [0.22297–0.2426] |
| hopf-64-cn | AMD EPYC 7763 64-Core Processor | 25.148 [25.032–25.951] | 24.17 [23.232–24.341] | 25.186 [25.177–25.266] | 25.894 [25.772–25.902] | 26.828 [26.511–26.842] | 29.707 [29.414–30.009] |
| turing-64-cn | Intel(R) Xeon(R) 6975P-C | 2.8587 [2.8528–2.8881] | 1.4431 [1.433–1.4458] | 1.4739 [1.4454–1.5352] | 1.6988 [1.6968–1.7031] | 1.8115 [1.8084–1.9105] | 2.7522 [2.7476–2.7675] |

## Descriptive results

### Seed 62

The first price trim omitted all seed-62 full runs. The seed-change comparison is unavailable.

### Krylov forecast and replay subsets

The 5-, 10- and 20-attempt samples chose the same candidate as the main replay in 13, 18 and 13 cells, respectively.

| Cell | Sample | F | M | L4 | L5 | L6 | L8 | Choice |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| fitzhugh-nagumo-64-cn | Krylov | 0.5218 | 1 | 1.1664 | 1.2028 | 1.2757 | 1.5253 | — |
| fitzhugh-nagumo-64-cn | 5 | 0.48201 | 1 | 0.91826 | 0.8739 | 0.88452 | 0.77813 | M |
| fitzhugh-nagumo-64-cn | 10 | 0.45774 | 1 | 1.1994 | 1.1063 | 1.0079 | 0.75298 | L4 |
| fitzhugh-nagumo-64-cn | 20 | 0.4482 | 1 | 1.0571 | 1.0256 | 0.98388 | 0.78784 | L4 |
| fitzhugh-nagumo-64-bdf2 | Krylov | 0.52473 | 1 | 1.0885 | 1.1018 | 1.1201 | 1.1916 | — |
| fitzhugh-nagumo-64-bdf2 | 5 | 0.42095 | 1 | 0.9589 | 0.94226 | 0.87132 | 0.71712 | M |
| fitzhugh-nagumo-64-bdf2 | 10 | 0.39755 | 1 | 1.2496 | 1.1616 | 1.0175 | 0.66888 | L4 |
| fitzhugh-nagumo-64-bdf2 | 20 | 0.4562 | 1 | 0.92511 | 0.85829 | 0.76174 | 0.52386 | M |
| gierer-meinhardt-64-cn | Krylov | 0.68362 | 1 | 1.2593 | 1.3114 | 1.5362 | 2.0104 | — |
| gierer-meinhardt-64-cn | 5 | 0.59716 | 1 | 1.0369 | 1.0357 | 0.96676 | 0.63621 | L4 |
| gierer-meinhardt-64-cn | 10 | 0.56468 | 1 | 1.1048 | 1.0745 | 1.0179 | 0.70462 | L4 |
| gierer-meinhardt-64-cn | 20 | 0.61231 | 1 | 1.1568 | 1.158 | 1.068 | 0.66146 | L5 |
| gierer-meinhardt-64-bdf2 | Krylov | 0.63708 | 1 | 1.3297 | 1.3806 | 1.5499 | 1.8636 | — |
| gierer-meinhardt-64-bdf2 | 5 | 0.44261 | 1 | 1.2715 | 1.2733 | 1.1704 | 0.71381 | L5 |
| gierer-meinhardt-64-bdf2 | 10 | 0.46398 | 1 | 1.2691 | 1.2333 | 0.98963 | 0.56183 | L4 |
| gierer-meinhardt-64-bdf2 | 20 | 0.43616 | 1 | 1.3021 | 1.1834 | 1.0315 | 0.5926 | L4 |
| gierer-meinhardt-128-cn | Krylov | 0.71776 | 1 | 1.3016 | 1.4219 | 1.5953 | 2.1035 | — |
| gierer-meinhardt-128-cn | 5 | 0.60008 | 1 | 1.3334 | 1.4266 | 1.4714 | 1.4845 | L8 |
| gierer-meinhardt-128-cn | 10 | 0.60226 | 1 | 1.3611 | 1.4258 | 1.4628 | 1.508 | L8 |
| gierer-meinhardt-128-cn | 20 | 0.55337 | 1 | 1.2811 | 1.4105 | 1.4973 | 1.5285 | L8 |
| lengyel-epstein-64-cn | Krylov | 0.59112 | 1 | 1.2628 | 1.5716 | 1.597 | 1.8625 | — |
| lengyel-epstein-64-cn | 5 | 0.3872 | 1 | 1.2197 | 1.3959 | 1.3564 | 1.2917 | L5 |
| lengyel-epstein-64-cn | 10 | 0.38726 | 1 | 1.2546 | 1.6068 | 1.5735 | 1.5167 | L5 |
| lengyel-epstein-64-cn | 20 | 0.36785 | 1 | 1.2159 | 1.4838 | 1.3797 | 1.2718 | L5 |
| lengyel-epstein-64-bdf2 | Krylov | 0.53345 | 1 | 1.0161 | 1.0642 | 1.1004 | 1.1743 | — |
| lengyel-epstein-64-bdf2 | 5 | 0.34089 | 1 | 0.95917 | 0.9518 | 0.90204 | 0.63319 | M |
| lengyel-epstein-64-bdf2 | 10 | 0.36784 | 1 | 0.95209 | 0.95386 | 0.87609 | 0.64242 | M |
| lengyel-epstein-64-bdf2 | 20 | 0.39319 | 1 | 0.99461 | 1.0052 | 0.89669 | 0.65748 | L5 |
| rescaled-brusselator-64-cn | Krylov | 0.46919 | 1 | 1.0356 | 1.0566 | 1.1906 | 1.4796 | — |
| rescaled-brusselator-64-cn | 5 | 0.33348 | 1 | 0.92457 | 0.82237 | 0.78541 | 0.45739 | M |
| rescaled-brusselator-64-cn | 10 | 0.34336 | 1 | 0.95634 | 0.85758 | 0.76661 | 0.50894 | M |
| rescaled-brusselator-64-cn | 20 | 0.35191 | 1 | 0.95727 | 0.88224 | 0.82607 | 0.50657 | M |
| rescaled-brusselator-64-bdf2 | Krylov | 0.46019 | 1 | 1.0749 | 1.1106 | 1.1024 | 1.3692 | — |
| rescaled-brusselator-64-bdf2 | 5 | 0.32867 | 1 | 0.67331 | 0.7637 | 0.46592 | 0.2844 | M |
| rescaled-brusselator-64-bdf2 | 10 | 0.31256 | 1 | 0.99713 | 0.90515 | 0.7352 | 0.45107 | M |
| rescaled-brusselator-64-bdf2 | 20 | 0.27727 | 1 | 0.93063 | 0.79222 | 0.58234 | 0.3583 | M |
| rescaled-brusselator-128-cn | Krylov | 0.45978 | 1 | 1.1133 | 1.1229 | 1.2468 | 1.6554 | — |
| rescaled-brusselator-128-cn | 5 | 0.3706 | 1 | 1.1664 | 1.1067 | 1.142 | 1.1493 | L4 |
| rescaled-brusselator-128-cn | 10 | 0.32159 | 1 | 1.073 | 1.0502 | 1.057 | 1.052 | L4 |
| rescaled-brusselator-128-cn | 20 | 0.31223 | 1 | 1.0335 | 1.0139 | 1.0517 | 1.018 | L6 |
| schnakenberg-64-cn | Krylov | 0.58608 | 1 | 1.1944 | 1.4098 | 1.5772 | 1.8674 | — |
| schnakenberg-64-cn | 5 | 0.49055 | 1 | 1.0078 | 1.1431 | 1.0365 | 0.55008 | L5 |
| schnakenberg-64-cn | 10 | 0.4701 | 1 | 1.1079 | 1.2235 | 1.1091 | 0.63865 | L5 |
| schnakenberg-64-cn | 20 | 0.49642 | 1 | 1.0889 | 1.2249 | 1.1031 | 0.61106 | L5 |
| schnakenberg-64-bdf2 | Krylov | 0.61744 | 1 | 1.2295 | 1.4958 | 1.5725 | 1.8087 | — |
| schnakenberg-64-bdf2 | 5 | 0.51621 | 1 | 1.0916 | 1.0713 | 0.87718 | 0.45793 | L4 |
| schnakenberg-64-bdf2 | 10 | 0.45514 | 1 | 1.1274 | 1.1559 | 0.95599 | 0.50404 | L5 |
| schnakenberg-64-bdf2 | 20 | 0.49702 | 1 | 1.1592 | 1.2683 | 0.96067 | 0.51581 | L5 |
| schnakenberg-128-cn | Krylov | 0.54127 | 1 | 1.2757 | 1.5064 | 1.7218 | 1.8656 | — |
| schnakenberg-128-cn | 5 | 0.41795 | 1 | 1.2263 | 1.3869 | 1.5754 | 1.1983 | L6 |
| schnakenberg-128-cn | 10 | 0.42115 | 1 | 1.2247 | 1.4056 | 1.5272 | 1.1324 | L6 |
| schnakenberg-128-cn | 20 | 0.42552 | 1 | 1.1963 | 1.3667 | 1.4013 | 1.0704 | L6 |
| three-field-brusselator-64-cn | Krylov | 0.47316 | 1 | 1.2334 | 1.4144 | 1.5207 | 1.9391 | — |
| three-field-brusselator-64-cn | 5 | 0.25709 | 1 | 1.1514 | 1.2342 | 1.0088 | 0.63809 | L5 |
| three-field-brusselator-64-cn | 10 | 0.25663 | 1 | 1.1532 | 1.1878 | 1.066 | 0.6205 | L5 |
| three-field-brusselator-64-cn | 20 | 0.25284 | 1 | 1.1895 | 1.1871 | 0.98788 | 0.59645 | L4 |
| three-field-brusselator-64-bdf2 | Krylov | 0.39907 | 1 | 1.123 | 1.2061 | 1.3098 | 1.7245 | — |
| three-field-brusselator-64-bdf2 | 5 | 0.23408 | 1 | 0.95218 | 0.8075 | 0.66838 | 0.41951 | M |
| three-field-brusselator-64-bdf2 | 10 | 0.24921 | 1 | 1.1291 | 1.0244 | 0.88854 | 0.46506 | L4 |
| three-field-brusselator-64-bdf2 | 20 | 0.23683 | 1 | 0.92902 | 0.84693 | 0.7301 | 0.42359 | M |
| three-field-brusselator-128-cn | Krylov | 0.36158 | 1 | 1.0972 | 1.1918 | 1.3238 | 1.626 | — |
| three-field-brusselator-128-cn | 5 | 0.24144 | 1 | 1.0494 | 1.1471 | 1.1806 | 1.1364 | L6 |
| three-field-brusselator-128-cn | 10 | 0.24007 | 1 | 1.0847 | 1.1309 | 1.2033 | 1.0866 | L6 |
| three-field-brusselator-128-cn | 20 | 0.24235 | 1 | 1.0648 | 1.1098 | 1.1363 | 0.99936 | L6 |
| gray-scott-64-cn | Krylov | 0.99355 | 1 | 1 | 1 | 1 | 1 | — |
| gray-scott-64-cn | 5 | 0.97803 | 1 | 0.97221 | 0.9607 | 0.92282 | 0.73459 | M |
| gray-scott-64-cn | 10 | 0.98341 | 1 | 0.93065 | 0.95624 | 0.87235 | 0.70699 | M |
| gray-scott-64-cn | 20 | 0.96684 | 1 | 0.95729 | 0.96969 | 0.91661 | 0.70232 | M |
| hopf-64-cn | Krylov | 0.99185 | 1 | 1 | 1 | 1 | 1 | — |
| hopf-64-cn | 5 | 0.99434 | 1 | 0.97863 | 0.96029 | 0.94347 | 0.81699 | M |
| hopf-64-cn | 10 | 0.991 | 1 | 0.97961 | 0.95775 | 0.94337 | 0.80624 | M |
| hopf-64-cn | 20 | 1.0092 | 1 | 0.97737 | 0.96822 | 0.97034 | 0.84069 | F |
| turing-64-cn | Krylov | 0.52797 | 1 | 1.0067 | 1.0134 | 1.0151 | 1.0203 | — |
| turing-64-cn | 5 | 0.51517 | 1 | 0.93691 | 0.85291 | 0.75828 | 0.48084 | M |
| turing-64-cn | 10 | 0.48367 | 1 | 0.90784 | 0.82063 | 0.71041 | 0.46491 | M |
| turing-64-cn | 20 | 0.5308 | 1 | 0.97545 | 0.8882 | 0.78249 | 0.5242 | M |

### Block size and preparation

| Grid | Fastest size among the blocks, cells | Overall winner, cells |
| --- | --- | --- |
| 128² | L5: 2, L8: 2 | L5: 2, L8: 1, M: 1 |
| 64² | L4: 9, L5: 3, L6: 3 | L4: 3, L5: 3, L6: 3, M: 6 |

Each block entry shows builds / sampled solves / median prepare milliseconds. The prepare time includes assembling the coefficient and dense inverse.

| Cell | L4 | L5 | L6 | L8 |
| --- | ---: | ---: | ---: | ---: |
| fitzhugh-nagumo-64-cn | 4 / 60 / 1.0526 | 4 / 60 / 2.4276 | 4 / 60 / 5.5841 | 4 / 60 / 18.503 |
| fitzhugh-nagumo-64-bdf2 | 4 / 60 / 1.1943 | 4 / 60 / 2.7699 | 4 / 60 / 6.2518 | 4 / 60 / 19.599 |
| gierer-meinhardt-64-cn | 27 / 64 / 1.0949 | 27 / 64 / 2.4752 | 27 / 64 / 5.4808 | 27 / 64 / 18.242 |
| gierer-meinhardt-64-bdf2 | 28 / 60 / 1.0456 | 28 / 60 / 2.4355 | 28 / 60 / 5.2923 | 28 / 60 / 16.549 |
| gierer-meinhardt-128-cn | 27 / 62 / 1.8467 | 27 / 62 / 3.643 | 27 / 62 / 6.7024 | 27 / 62 / 17.938 |
| lengyel-epstein-64-cn | 12 / 60 / 0.67817 | 12 / 60 / 1.4037 | 12 / 60 / 3.0199 | 12 / 60 / 9.9839 |
| lengyel-epstein-64-bdf2 | 9 / 60 / 1.0798 | 9 / 60 / 2.476 | 9 / 60 / 5.2337 | 9 / 60 / 18.178 |
| rescaled-brusselator-64-cn | 26 / 62 / 1.0608 | 26 / 62 / 2.3086 | 26 / 62 / 5.219 | 26 / 62 / 17.586 |
| rescaled-brusselator-64-bdf2 | 27 / 62 / 1.7365 | 27 / 62 / 4.1938 | 27 / 62 / 9.429 | 27 / 62 / 28.262 |
| rescaled-brusselator-128-cn | 32 / 64 / 1.6384 | 32 / 64 / 2.5666 | 32 / 64 / 5.2685 | 32 / 64 / 18.016 |
| schnakenberg-64-cn | 27 / 64 / 1.0616 | 27 / 64 / 3.0917 | 27 / 64 / 5.0777 | 27 / 64 / 17.724 |
| schnakenberg-64-bdf2 | 29 / 64 / 0.66981 | 29 / 64 / 1.7009 | 29 / 64 / 3.0088 | 29 / 64 / 9.9315 |
| schnakenberg-128-cn | 27 / 60 / 1.5799 | 27 / 60 / 2.6119 | 27 / 60 / 5.5156 | 27 / 60 / 18.243 |
| three-field-brusselator-64-cn | 29 / 60 / 3.7768 | 29 / 60 / 7.6023 | 29 / 60 / 14.353 | 29 / 60 / 49.345 |
| three-field-brusselator-64-bdf2 | 31 / 60 / 3.6853 | 31 / 60 / 8.7181 | 31 / 60 / 17.248 | 31 / 60 / 54.668 |
| three-field-brusselator-128-cn | 28 / 62 / 6.5096 | 28 / 62 / 10.355 | 28 / 62 / 16.355 | 28 / 62 / 51.074 |
| gray-scott-64-cn | 0 / 152 / — | 0 / 152 / — | 0 / 152 / — | 0 / 152 / — |
| hopf-64-cn | 0 / 60 / — | 0 / 60 / — | 0 / 60 / — | 0 / 60 / — |
| turing-64-cn | 5 / 60 / 1.0487 | 5 / 60 / 2.3569 | 5 / 60 / 5.3953 | 5 / 60 / 16.555 |

### Recording and replay costs

The median across cells was 1.93 times one full M run for recording and 6.27 times for the main replay. These costs include setup, including compilation. The timed scan passes and warmed full runs in the compile gate exclude setup.

| Cell | M full (s) | Record (s) | Record / M | Main replay (s) | Replay / M | Subsets (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fitzhugh-nagumo-64-cn | 9.9102 | 21.405 | 2.1599 | 56.247 | 5.6757 | 151.28 |
| fitzhugh-nagumo-64-bdf2 | 8.23 | 18.14 | 2.2041 | 53.943 | 6.5544 | 149.15 |
| gierer-meinhardt-64-cn | 12.143 | 22.35 | 1.8406 | 76.09 | 6.2662 | 181.31 |
| gierer-meinhardt-64-bdf2 | 8.4008 | 18.694 | 2.2252 | 65.38 | 7.7825 | 155.08 |
| gierer-meinhardt-128-cn | 53.944 | 68.694 | 1.2734 | 152.98 | 2.8359 | 244.24 |
| lengyel-epstein-64-cn | 72.1 | 36.565 | 0.50713 | 80.938 | 1.1226 | 136.38 |
| lengyel-epstein-64-bdf2 | 104.69 | 21.154 | 0.20206 | 63.758 | 0.60903 | 167.53 |
| rescaled-brusselator-64-cn | 10.273 | 18.975 | 1.847 | 73.114 | 7.1168 | 174.08 |
| rescaled-brusselator-64-bdf2 | 17.746 | 25.829 | 1.4555 | 96.644 | 5.446 | 219.95 |
| rescaled-brusselator-128-cn | 28.099 | 44.111 | 1.5699 | 161.69 | 5.7543 | 286.91 |
| schnakenberg-64-cn | 10.685 | 25.296 | 2.3673 | 85.364 | 7.9888 | 210.26 |
| schnakenberg-64-bdf2 | 4.4285 | 12.736 | 2.8759 | 45.067 | 10.177 | 114.94 |
| schnakenberg-128-cn | 27.828 | 45.727 | 1.6432 | 129.47 | 4.6523 | 259.38 |
| three-field-brusselator-64-cn | 20.833 | 40.108 | 1.9252 | 137.37 | 6.5939 | 245.55 |
| three-field-brusselator-64-bdf2 | 16.569 | 39.279 | 2.3707 | 134.33 | 8.1074 | 254.1 |
| three-field-brusselator-128-cn | 78.393 | 91.502 | 1.1672 | 290.51 | 3.7059 | 397.67 |
| gray-scott-64-cn | 0.14884 | 15.04 | 101.05 | 69.229 | 465.11 | 195.84 |
| hopf-64-cn | 24.17 | 50.074 | 2.0717 | 68.984 | 2.8541 | 196.41 |
| turing-64-cn | 1.4431 | 11.091 | 7.6857 | 49.63 | 34.391 | 140.71 |

Backend compile events: 0 across 330 timed full calls and 0 across 2280 timed replay passes. The literal timings, frozen forecasts and per-solve flags are in [pc_d2.json](pc_d2.json).
