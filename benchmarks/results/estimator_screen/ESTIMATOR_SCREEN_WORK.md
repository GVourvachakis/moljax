Post hoc and descriptive, specified after reading the screen and its addendum. Pooled counts include repeated realizations of the same configuration. Not evidence for any rule.

BDF2 excludes start-up. CN starts after the first acceptance. S_aux is an attempt with cause S and a converged primary solve whose auxiliary solve is unconverged or non-finite. Pooling counts the logged attempts from every stream, including repeats.

s = bdf2_pred * omega / (1 + omega), with omega = h / h_prev. ab2_vs = ab2 / (3 * (1 + h_prev / h)).

JVPs sum primary.jvps and auxiliary.jvps. An absent auxiliary record contributes zero JVPs. Work shares use all logged attempts. The other tables use the scoped populations above.

Times are recorded attempt start times. Unspecified resolutions and seeds are pooled.

Auxiliary records are present in 499,424 of 499,424 logged attempts and absent in 0.

## Solver-failure rejections

| Method | Cause S | S_aux | Primary unconverged |
| --- | --- | --- | --- |
| BDF2 | 104834 | 99083 | 5751 |
| CN | 89270 | 37747 | 51523 |

## Work shares

| Method | rtol | NK | JVPs | Auxiliary JVPs | S_aux JVPs | Auxiliary share | S_aux share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BDF2 | 1e-4 | K0 | 26498443 | 21696377 | 17547251 | 0.818779 | 0.662199 |
| BDF2 | 1e-4 | K1 | 1439940 | 1207622 | 642934 | 0.838661 | 0.446501 |
| BDF2 | 1e-6 | K0 | 26303599 | 21658288 | 17235966 | 0.823396 | 0.65527 |
| BDF2 | 1e-6 | K1 | 1938352 | 1550865 | 790993 | 0.800095 | 0.408075 |
| CN | 1e-4 | K0 | 33311772 | 18174436 | 9908479 | 0.545586 | 0.297447 |
| CN | 1e-4 | K1 | 3194401 | 1708868 | 784365 | 0.534957 | 0.245544 |
| CN | 1e-6 | K0 | 29555322 | 16270359 | 8543421 | 0.550505 | 0.289065 |
| CN | 1e-6 | K1 | 3958414 | 2135472 | 968916 | 0.539477 | 0.244774 |

## Accepted attempts with candidate above 1

| Candidate | Count | t range | Raw error ratio range | Candidate / raw error ratio range |
| --- | --- | --- | --- | --- |
| s | 165 | 0.152765–0.928951 | 0.339404–0.919452 | 1.27144–6.59573 |
| ee_raw | 177 | 0.150851–0.920816 | 0.325384–0.926153 | 1.2657–6.97115 |

| N | Seed | Method | rtol | NK | Candidate | Count | t range | Raw error ratio range | Candidate / raw error ratio range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 42 | BDF2 | 1e-4 | K0 | s | 40 | 0.19562–0.234 | 0.680969–0.760546 | 1.33038–1.52841 |
| 64 | 42 | BDF2 | 1e-4 | K1 | s | 20 | 0.19562–0.234 | 0.680969–0.760546 | 1.33038–1.52841 |
| 64 | 42 | BDF2 | 1e-6 | K0 | s | 0 | — | — | — |
| 64 | 42 | BDF2 | 1e-6 | K1 | s | 0 | — | — | — |
| 64 | 42 | CN | 1e-4 | K0 | ee_raw | 50 | 0.19276–0.23097 | 0.677316–0.760185 | 1.3224–1.51597 |
| 64 | 42 | CN | 1e-4 | K1 | ee_raw | 20 | 0.19276–0.23097 | 0.677316–0.760185 | 1.3224–1.51597 |
| 64 | 42 | CN | 1e-6 | K0 | ee_raw | 0 | — | — | — |
| 64 | 42 | CN | 1e-6 | K1 | ee_raw | 0 | — | — | — |
| 64 | 43 | BDF2 | 1e-4 | K0 | s | 11 | 0.681692–0.928951 | 0.339404–0.919452 | 1.27144–6.59573 |
| 64 | 43 | BDF2 | 1e-6 | K0 | s | 79 | 0.704158–0.833688 | 0.730381–0.75036 | 1.3394–1.65432 |
| 64 | 43 | CN | 1e-4 | K0 | ee_raw | 14 | 0.674383–0.920816 | 0.325384–0.926153 | 1.2657–6.97115 |
| 64 | 43 | CN | 1e-6 | K0 | ee_raw | 79 | 0.703799–0.833316 | 0.730358–0.750332 | 1.33697–1.65421 |
| 64 | 44 | BDF2 | 1e-4 | K0 | s | 15 | 0.152765–0.212195 | 0.661296–0.766134 | 1.31988–1.67521 |
| 64 | 44 | BDF2 | 1e-6 | K0 | s | 0 | — | — | — |
| 64 | 44 | CN | 1e-4 | K0 | ee_raw | 14 | 0.150851–0.205873 | 0.660945–0.765455 | 1.33075–1.65731 |
| 64 | 44 | CN | 1e-6 | K0 | ee_raw | 0 | — | — | — |
| 128 | 42 | BDF2 | 1e-4 | K0 | s | 0 | — | — | — |
| 128 | 42 | BDF2 | 1e-4 | K1 | s | 0 | — | — | — |
| 128 | 42 | BDF2 | 1e-6 | K0 | s | 0 | — | — | — |
| 128 | 42 | BDF2 | 1e-6 | K1 | s | 0 | — | — | — |
| 128 | 42 | CN | 1e-4 | K0 | ee_raw | 0 | — | — | — |
| 128 | 42 | CN | 1e-4 | K1 | ee_raw | 0 | — | — | — |
| 128 | 42 | CN | 1e-6 | K0 | ee_raw | 0 | — | — | — |
| 128 | 42 | CN | 1e-6 | K1 | ee_raw | 0 | — | — | — |

## Early window, t < 1

| Method | Accepted | Raw error ratio > 0.1 |
| --- | --- | --- |
| BDF2 | 59577 | 59574 |
| CN | 60032 | 60027 |

## Zero estimates

| Candidate | Accepted zeros | Maximum raw error ratio | Raw error ratio > 1e-3 | Primary Newton zero |
| --- | --- | --- | --- | --- |
| BDF2 bdf2_pred | 81441 | 3.36942e-05 | 0 | — |
| CN ee_raw | 2 | — | — | 2 |

## Settled phase, t ≥ 1

| Method | rtol | Accepted | Raw error ratio > 0.1 | Share | Median raw error ratio |
| --- | --- | --- | --- | --- | --- |
| BDF2 | 1e-4 | 49565 | 205 | 0.00413598 | 2.83725e-08 |
| BDF2 | 1e-6 | 50417 | 2390 | 0.0474046 | 2.97642e-06 |
| CN | 1e-4 | 44223 | 214 | 0.00483911 | 1.10302e-08 |
| CN | 1e-6 | 41227 | 2348 | 0.056953 | 8.06546e-07 |
