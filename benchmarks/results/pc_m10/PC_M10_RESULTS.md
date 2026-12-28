# PC-M10 three-field Brusselator results

**Outcome** The gain carries over to three fields.

F uses FFT and M uses mean-field. Both restart at 50.

| Condition | Outcome |
| --- | --- |
| 1 | Pass |
| 2 | Pass |
| 3 | Pass |

Aligned end-state differences give u / v / w.

| Cell | F failures / attempts | F JVPs | M failures / attempts | M JVPs | F/M JVPs | Aligned distance | 1 | 2 | 3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 43-cn-1e-4 | 3164 / 6581 | 4169369 | 1 / 577 | 50427 | 82.681282 | 8.3595512e-11 / 1.5755476e-11 / 9.8875998e-12 | Pass | Pass | Pass |
| 43-bdf2-1e-4 | 2310 / 4940 | 2073914 | 1 / 582 | 45110 | 45.974595 | 5.329959e-10 / 8.9462568e-11 / 4.1750435e-11 | Pass | Pass | Pass |
| 44-cn-1e-4 | 5671 / 11460 | 5799014 | 1 / 634 | 52959 | 109.50007 | 7.2941102e-09 / 4.2877068e-09 / 1.9523788e-09 | Pass | Pass | Pass |
| 44-bdf2-1e-4 | 7162 / 14338 | 4227542 | 1 / 640 | 37306 | 113.3207 | 6.0362471e-12 / 3.4005392e-12 / 6.1758429e-12 | Pass | Pass | Pass |

## Descriptive results

Endpoint RHS infinity norms give u / v / w.

| Cell | F seconds | M seconds | F RHS at T | M RHS at T |
| --- | --- | --- | --- | --- |
| 43-cn-1e-4 | 1577.9133 (1577.9133–1577.9133) | 19.369681 (19.340478–19.385879) | 7.6947521e-06 / 1.5722935e-06 / 3.7745717e-06 | 7.6906027e-06 / 1.3665694e-06 / 3.7774822e-06 |
| 43-bdf2-1e-4 | 730.83529 (730.83529–730.83529) | 16.982898 (16.663286–17.19387) | 8.091848e-06 / 1.4447933e-06 / 4.0140687e-06 | 8.0914065e-06 / 1.4444677e-06 / 4.0137464e-06 |
| 44-cn-1e-4 | — | — | 4.0592249e-07 / 7.3622109e-06 / 4.7685944e-08 | 0.00022809955 / 0.00013393294 / 3.898898e-05 |
| 44-bdf2-1e-4 | — | — | 1.6649665e-08 / 3.6967322e-08 / 1.1399379e-08 | 4.888534e-11 / 1.0095391e-10 / 2.8705927e-11 |

## Linear check

The zero-mode largest real part is -400. The fastest growing wavenumber is 14.049629 with eigenvalue 209.64775. The growing squared mode indices are 2, 4, 5, 8, 9, 10, 13.
