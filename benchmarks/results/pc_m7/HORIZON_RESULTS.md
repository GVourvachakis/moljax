# Schnakenberg horizon check

This unregistered check uses one seed, 43, on the 64² grid at rtol 1e-4. Both preconditioners use restart 50, Newton tolerance 1e-8 and first step 0.01.

The horizon run used JAX 0.11.2. The T = 100 rows come from published PC-M7.

[Hosted run](https://github.com/GVourvachakis/moljax/actions/runs/52273787245)

| T | Method | FFT JVPs | Mean-field JVPs | FFT / mean-field | FFT solver failures / attempts | Mean-field solver failures / attempts |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | CN | 39,197 | 23,310 | 1.68155 | 1 / 537 | 1 / 537 |
| 2 | BDF2 | 40,528 | 24,018 | 1.6874 | 1 / 541 | 1 / 541 |
| 10 | CN | 121,852 | 25,648 | 4.75094 | 61 / 664 | 1 / 555 |
| 10 | BDF2 | 58,086 | 25,752 | 2.25559 | 24 / 600 | 1 / 559 |
| 30 | CN | 308,220 | 29,096 | 10.5932 | 208 / 951 | 1 / 575 |
| 30 | BDF2 | 120,798 | 28,006 | 4.31329 | 121 / 794 | 1 / 579 |
| 100 | CN | 1,144,377 | 41,188 | 27.7842 | 825 / 2,145 | 1 / 645 |
| 100 | BDF2 | 427,200 | 35,661 | 11.9795 | 621 / 1,779 | 1 / 649 |
