Post hoc and descriptive. Not registered, and not evidence for any rule.

## Definitions

| Item | Definition |
| --- | --- |
| Sawtooth length | Number of consecutive qualifying S-episode pairs |
| Inside interval | From first to last S-anchor time in a sawtooth run |
| X4 bins | Left-closed and right-open, with the final right edge included |
| IQR | 25th and 75th percentiles |

## X1 · Recorded solve outcomes

| Case | Class | Role | Solves | Newton 0 | Newton 1–3 | Newton 4–9 | Newton 10 | Newton other | First Krylov = 60 | Exhausted corrections, median | Krylov budget exhausted | Non-finite | Line search trials, median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | S_aux | auxiliary | 7248 | 0 | 3474 | 2768 | 1006 | 0 | 100.000% | 4 | 100.000% | 0.000% | 10 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | S_both | primary | 381 | 0 | 111 | 238 | 32 | 0 | 100.000% | 4 | 100.000% | 0.000% | 11 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | S_both | auxiliary | 381 | 0 | 159 | 171 | 51 | 0 | 100.000% | 4 | 100.000% | 0.000% | 11 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | A | primary | 7655 | 5957 | 1689 | 9 | 0 | 0 | 12.423% | 0 | 13.155% | 0.000% | 0 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | A | auxiliary | 7655 | 0 | 6607 | 988 | 60 | 0 | 84.781% | 1 | 84.206% | 0.000% | 2 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | S_aux | auxiliary | 7479 | 0 | 3811 | 2715 | 953 | 0 | 100.000% | 3 | 100.000% | 0.000% | 10 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | S_both | primary | 286 | 0 | 111 | 159 | 16 | 0 | 100.000% | 4 | 100.000% | 0.000% | 11 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | S_both | auxiliary | 286 | 0 | 148 | 114 | 24 | 0 | 100.000% | 3 | 100.000% | 0.000% | 10 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | A | primary | 13032 | 6189 | 6843 | 0 | 0 | 0 | 6.745% | 0 | 6.845% | 0.000% | 1 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | A | auxiliary | 13032 | 0 | 12091 | 895 | 46 | 0 | 49.547% | 0 | 49.048% | 0.000% | 1 |
| schnakenberg_64_periodic_cn_0.0001_D1 | S_aux | auxiliary | 2636 | 0 | 1682 | 757 | 197 | 0 | 100.000% | 3 | 100.000% | 0.000% | 10 |
| schnakenberg_64_periodic_cn_0.0001_D1 | S_both | primary | 3531 | 0 | 2345 | 967 | 219 | 0 | 100.000% | 3 | 100.000% | 0.000% | 10 |
| schnakenberg_64_periodic_cn_0.0001_D1 | S_both | auxiliary | 3531 | 0 | 2604 | 838 | 89 | 0 | 100.000% | 3 | 100.000% | 0.000% | 10 |
| schnakenberg_64_periodic_cn_0.0001_D1 | A | primary | 6293 | 0 | 6287 | 6 | 0 | 0 | 31.098% | 0 | 32.703% | 0.000% | 1 |
| schnakenberg_64_periodic_cn_0.0001_D1 | A | auxiliary | 6293 | 0 | 4975 | 1283 | 35 | 0 | 72.747% | 2 | 73.447% | 0.000% | 2 |
| schnakenberg_64_periodic_cn_1e-06_D1 | S_aux | auxiliary | 2276 | 0 | 778 | 1228 | 270 | 0 | 100.000% | 4 | 100.000% | 0.000% | 11 |
| schnakenberg_64_periodic_cn_1e-06_D1 | S_both | primary | 3035 | 0 | 1270 | 1482 | 283 | 0 | 100.000% | 4 | 100.000% | 0.000% | 11 |
| schnakenberg_64_periodic_cn_1e-06_D1 | S_both | auxiliary | 3035 | 0 | 1623 | 1344 | 68 | 0 | 100.000% | 3 | 100.000% | 0.000% | 10 |
| schnakenberg_64_periodic_cn_1e-06_D1 | A | primary | 10776 | 0 | 10743 | 33 | 0 | 0 | 22.262% | 0 | 21.585% | 0.000% | 1 |
| schnakenberg_64_periodic_cn_1e-06_D1 | A | auxiliary | 10776 | 0 | 9361 | 1387 | 28 | 0 | 42.725% | 0 | 42.010% | 0.000% | 1 |

## X2 · Episodes and sawtooth runs

| Case | Episodes | Length 1 | Length 2 | Length ≥3 | Runs | Pairs | Pairs per run, median [IQR] | Maximum pairs | Max/min anchor, median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 6813 | 6036 | 734 | 43 | 746 | 5754 | 9 [4, 11] | 21 | 2.88651 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 6942 | 6154 | 751 | 37 | 756 | 5872 | 9 [4, 11] | 19 | 2.88651 |
| schnakenberg_64_periodic_cn_0.0001_D1 | 5698 | 5228 | 469 | 1 | 457 | 5153 | 12 [11, 12] | 17 | 4.10989 |
| schnakenberg_64_periodic_cn_1e-06_D1 | 4902 | 4464 | 436 | 2 | 405 | 4399 | 11 [11, 12] | 18 | 3.65324 |

## X2 · Coverage and step sizes

| Case | Accepted inside / outside | Time inside / outside | Accepted h, median [IQR] | S-anchor h, median [IQR] |
| --- | --- | --- | --- | --- |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 75.167% / 24.833% | 73.229% / 26.771% | 0.0100533 [0.0062688, 0.0155038] | 0.0529583 [0.0343953, 0.0796309] |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 45.058% / 54.942% | 72.052% / 27.948% | 0.00512147 [4.14541e-05, 0.0112569] | 0.0514232 [0.0334764, 0.0774459] |
| schnakenberg_64_periodic_cn_0.0001_D1 | 81.885% / 18.115% | 92.561% / 7.439% | 0.0145519 [0.0096396, 0.0219156] | 0.0777869 [0.0534144, 0.113278] |
| schnakenberg_64_periodic_cn_1e-06_D1 | 40.822% / 59.178% | 89.813% / 10.187% | 0.00133714 [3.15584e-05, 0.0165485] | 0.0882844 [0.0604684, 0.130667] |

## X3 · JVPs per attempt

| Case | Class | Attempts | Total mean / median | Primary mean / median | Auxiliary mean / median |
| --- | --- | --- | --- | --- | --- |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | A | 7655 | 142.309 / 64 | 13.6656 / 0 | 128.643 / 64 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | S_aux | 7248 | 367.47 / 320 | 65.3333 / 64 | 302.137 / 256 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | S_both | 381 | 631.601 / 576 | 324.703 / 256 | 306.898 / 256 |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | S_pri | 2 | 736 / 736 | 256 / 256 | 480 / 480 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | A | 13032 | 87.7391 / 64 | 10.5523 / 5 | 77.1868 / 64 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | S_aux | 7479 | 352.406 / 256 | 60.637 / 64 | 291.769 / 192 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | S_both | 286 | 556.308 / 512 | 290.685 / 256 | 265.622 / 192 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | S_pri | 0 | — / — | — / — | — / — |
| schnakenberg_64_periodic_cn_0.0001_D1 | A | 6293 | 231.587 / 182 | 71.0003 / 55 | 160.587 / 128 |
| schnakenberg_64_periodic_cn_0.0001_D1 | S_aux | 2636 | 499.909 / 448 | 262.653 / 256 | 237.256 / 192 |
| schnakenberg_64_periodic_cn_0.0001_D1 | S_both | 3531 | 433.3 / 384 | 228.015 / 192 | 205.286 / 192 |
| schnakenberg_64_periodic_cn_0.0001_D1 | S_pri | 0 | — / — | — / — | — / — |
| schnakenberg_64_periodic_cn_1e-06_D1 | A | 10776 | 141.035 / 63 | 46.8748 / 27 | 94.1603 / 40.5 |
| schnakenberg_64_periodic_cn_1e-06_D1 | S_aux | 2276 | 602.039 / 576 | 278.074 / 256 | 323.965 / 256 |
| schnakenberg_64_periodic_cn_1e-06_D1 | S_both | 3035 | 546.393 / 512 | 299.44 / 256 | 246.954 / 192 |
| schnakenberg_64_periodic_cn_1e-06_D1 | S_pri | 29 | 761.379 / 768 | 381.793 / 320 | 379.586 / 384 |

## X3 · Accepted step sizes and horizon

| Case | Mean accepted h | final_time |
| --- | --- | --- |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 0.0130634 | 100.0 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 0.00767342 | 100.0 |
| schnakenberg_64_periodic_cn_0.0001_D1 | 0.0158907 | 100.0 |
| schnakenberg_64_periodic_cn_1e-06_D1 | 0.00927988 | 100.0 |

## X4 · Matched step size

| Case | Bin | h low | h high | h/h_prev | Attempts | S | S rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 1 | 0.01 | 0.0153229 | <2 | 1927 | 33 | 1.713% |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 2 | 0.0153229 | 0.0234792 | ≥2 | 484 | 477 | 98.554% |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 2 | 0.0153229 | 0.0234792 | <2 | 1464 | 309 | 21.107% |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 3 | 0.0234792 | 0.035977 | ≥2 | 1430 | 1387 | 96.993% |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 3 | 0.0234792 | 0.035977 | <2 | 592 | 170 | 28.716% |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 4 | 0.035977 | 0.0551272 | ≥2 | 1788 | 1698 | 94.966% |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 4 | 0.035977 | 0.0551272 | <2 | 242 | 151 | 62.397% |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 5 | 0.0551272 | 0.084471 | ≥2 | 1816 | 1725 | 94.989% |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 5 | 0.0551272 | 0.084471 | <2 | 103 | 93 | 90.291% |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 6 | 0.084471 | 0.129434 | ≥2 | 925 | 888 | 96.000% |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 6 | 0.084471 | 0.129434 | <2 | 70 | 66 | 94.286% |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 7 | 0.129434 | 0.198331 | ≥2 | 360 | 358 | 99.444% |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 8 | 0.198331 | 0.303901 | ≥2 | 137 | 137 | 100.000% |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 9 | 0.303901 | 0.465665 | ≥2 | 107 | 107 | 100.000% |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 1 | 0.01 | 0.0150727 | <2 | 1878 | 29 | 1.544% |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 2 | 0.0150727 | 0.0227187 | ≥2 | 448 | 445 | 99.330% |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 2 | 0.0150727 | 0.0227187 | <2 | 1472 | 308 | 20.924% |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 3 | 0.0227187 | 0.0342433 | ≥2 | 1400 | 1370 | 97.857% |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 3 | 0.0227187 | 0.0342433 | <2 | 578 | 176 | 30.450% |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 4 | 0.0342433 | 0.0516141 | ≥2 | 1751 | 1662 | 94.917% |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 4 | 0.0342433 | 0.0516141 | <2 | 241 | 132 | 54.772% |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 5 | 0.0516141 | 0.0777965 | ≥2 | 1812 | 1730 | 95.475% |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 5 | 0.0516141 | 0.0777965 | <2 | 123 | 113 | 91.870% |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 6 | 0.0777965 | 0.117261 | ≥2 | 1068 | 1007 | 94.288% |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 6 | 0.0777965 | 0.117261 | <2 | 70 | 69 | 98.571% |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 7 | 0.117261 | 0.176744 | ≥2 | 395 | 394 | 99.747% |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 8 | 0.176744 | 0.266401 | ≥2 | 177 | 177 | 100.000% |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 9 | 0.266401 | 0.40154 | ≥2 | 96 | 96 | 100.000% |
| schnakenberg_64_periodic_cn_0.0001_D1 | 1 | 0.01 | 0.0145059 | <2 | 1423 | 2 | 0.141% |
| schnakenberg_64_periodic_cn_0.0001_D1 | 2 | 0.0145059 | 0.0210421 | <2 | 1430 | 2 | 0.140% |
| schnakenberg_64_periodic_cn_0.0001_D1 | 3 | 0.0210421 | 0.0305234 | <2 | 1419 | 15 | 1.057% |
| schnakenberg_64_periodic_cn_0.0001_D1 | 4 | 0.0305234 | 0.044277 | ≥2 | 732 | 718 | 98.087% |
| schnakenberg_64_periodic_cn_0.0001_D1 | 4 | 0.0305234 | 0.044277 | <2 | 705 | 422 | 59.858% |
| schnakenberg_64_periodic_cn_0.0001_D1 | 5 | 0.044277 | 0.0642277 | ≥2 | 1390 | 1381 | 99.353% |
| schnakenberg_64_periodic_cn_0.0001_D1 | 6 | 0.0642277 | 0.0931681 | ≥2 | 1413 | 1412 | 99.929% |
| schnakenberg_64_periodic_cn_0.0001_D1 | 7 | 0.0931681 | 0.135149 | ≥2 | 1407 | 1407 | 100.000% |
| schnakenberg_64_periodic_cn_0.0001_D1 | 8 | 0.135149 | 0.196045 | ≥2 | 712 | 712 | 100.000% |
| schnakenberg_64_periodic_cn_1e-06_D1 | 1 | 0.01 | 0.0142329 | <2 | 1158 | 5 | 0.432% |
| schnakenberg_64_periodic_cn_1e-06_D1 | 2 | 0.0142329 | 0.0202575 | <2 | 1155 | 16 | 1.385% |
| schnakenberg_64_periodic_cn_1e-06_D1 | 3 | 0.0202575 | 0.0288323 | ≥2 | 69 | 63 | 91.304% |
| schnakenberg_64_periodic_cn_1e-06_D1 | 3 | 0.0202575 | 0.0288323 | <2 | 1113 | 9 | 0.809% |
| schnakenberg_64_periodic_cn_1e-06_D1 | 4 | 0.0288323 | 0.0410367 | ≥2 | 139 | 115 | 82.734% |
| schnakenberg_64_periodic_cn_1e-06_D1 | 4 | 0.0288323 | 0.0410367 | <2 | 1033 | 210 | 20.329% |
| schnakenberg_64_periodic_cn_1e-06_D1 | 5 | 0.0410367 | 0.0584071 | ≥2 | 926 | 901 | 97.300% |
| schnakenberg_64_periodic_cn_1e-06_D1 | 5 | 0.0410367 | 0.0584071 | <2 | 257 | 198 | 77.043% |
| schnakenberg_64_periodic_cn_1e-06_D1 | 6 | 0.0584071 | 0.0831302 | ≥2 | 1148 | 1146 | 99.826% |
| schnakenberg_64_periodic_cn_1e-06_D1 | 7 | 0.0831302 | 0.118318 | ≥2 | 1109 | 1109 | 100.000% |
| schnakenberg_64_periodic_cn_1e-06_D1 | 8 | 0.118318 | 0.168401 | ≥2 | 1081 | 1081 | 100.000% |
| schnakenberg_64_periodic_cn_1e-06_D1 | 9 | 0.168401 | 0.239683 | ≥2 | 434 | 434 | 100.000% |
