# PC-M12 A1 timing results

The run used 4.4903 runner-hours against 4.8861 planned.
[GitHub Actions run 52467850301](https://github.com/GVourvachakis/moljax/actions/runs/52467850301)

The plan SHA-256 is `399a90c2372062eef413117c0389c882c9a28a446a1c790728553b799d1989d0`.

The hosted compile test saw 10 backend events on its cold call and zero on both warm timed calls. The integer horizon raised TypeError. All durations in this report come from A1. The original measurements are available in [PC-M12](PC_M12_RESULTS.md).

| Verdict | Passing | Required | Holds |
| --- | ---: | ---: | --- |
| V3 | 22 of 22 | 20 | Yes |
| V4 | 6 of 6 | 6 | Yes |

The closest cell for best plain time ratio is `a-64-43-bdf2-1e-6` at 0.4023577 against 0.7.

The closest cell for staged time ratio is `a-64-43-bdf2-1e-6` at 0.6050808 against 0.7.

The closest cell for F150s over D0 time is `d-turing-42-bdf2` at 0.8708746 against 1.05.

The closest cell for F150s over D0 jvps is `d-hopf-42-bdf2` at 1 against 1.01.

## All times

Each arm shows median seconds [minimum to maximum]. The literal trials, compile counts, attempts and acceptances are in [pc_m12_a1.json](pc_m12_a1.json).

| Cell | Processor | Gate | D0 | F150 | M50 | M150 | F150s | M150s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| a-64-43-cn-1e-4 | AMD EPYC 9V74 80-Core Processor | pass | — | 37.14 [37.02–37.2] | 12 [11.94–12.07] | 21.04 [20.99–21.1] | 17.78 [17.7–17.82] | 7.827 [7.816–7.892] |
| a-64-43-cn-1e-6 | Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz | pass | — | 207.7 [202.8–212.6] | 69.24 [68.44–70.05] | 136.7 [133.7–139.7] | 66.43 [65.79–67.07] | 33.46 [33.44–33.49] |
| a-64-43-bdf2-1e-4 | AMD EPYC 7763 64-Core Processor | pass | — | 39.7 [39.67–39.79] | 12.77 [12.63–12.94] | 22.72 [22.51–22.97] | 18.17 [18.13–18.18] | 8.263 [8.25–8.354] |
| a-64-43-bdf2-1e-6 | AMD EPYC 9V74 80-Core Processor | pass | — | 82.25 [82–82.51] | 33.1 [32.95–33.24] | 59.6 [58.92–60.27] | 30.35 [30.15–30.55] | 18.36 [18.11–18.62] |
| a-64-44-cn-1e-4 | Intel(R) Xeon(R) 6975P-C | pass | — | 76.82 [76.66–77.03] | 22.62 [22.32–22.76] | 44.39 [43.86–44.72] | 28.53 [28.13–28.85] | 10.88 [10.6–10.96] |
| a-64-44-cn-1e-6 | AMD EPYC 9V45 96-Core Processor | pass | — | 59.17 [58.34–60] | 23.12 [22.96–23.28] | 40.04 [40.01–40.07] | 22.73 [22.6–22.86] | 12.71 [12.36–13.06] |
| a-64-44-bdf2-1e-4 | AMD EPYC 7763 64-Core Processor | pass | — | 34.97 [34.97–35] | 11.82 [11.76–11.89] | 20.9 [20.87–20.92] | 15.3 [15.27–15.43] | 7.803 [7.771–7.885] |
| a-64-44-bdf2-1e-6 | AMD EPYC 7763 64-Core Processor | pass | — | 103.4 [100.7–106] | 37.92 [37.72–38.13] | 80.3 [79.56–81.04] | 37.62 [37.15–38.09] | 21.98 [21.8–22.16] |
| a-128-43-cn-1e-4 | AMD EPYC 7763 64-Core Processor | pass | — | 173.9 [172.9–178.6] | 36.8 [36.66–37.29] | 102 [101.3–103.6] | 66.6 [66.39–67.07] | 28.92 [28.68–28.97] |
| a-128-43-bdf2-1e-4 | AMD EPYC 9V45 96-Core Processor | pass | — | 129.3 [126.2–130.6] | 24.81 [24.51–26.08] | 79.69 [75.45–81.85] | 42.66 [42.1–43.87] | 17.32 [17.27–17.88] |
| b-64-43-cn-1e-4 | AMD EPYC 9V74 80-Core Processor | pass | — | 42.1 [41.87–42.34] | 11.45 [11.44–11.45] | 22.83 [22.8–22.87] | 24.86 [24.86–24.86] | 9.522 [9.473–9.57] |
| b-64-43-cn-1e-6 | Intel(R) Xeon(R) 6973P-C | pass | — | 165.2 [165.1–165.3] | 55.9 [55.88–55.92] | 104.3 [104.2–104.4] | 52.45 [52.44–52.45] | 21.48 [20.97–22] |
| b-64-43-bdf2-1e-4 | INTEL(R) XEON(R) PLATINUM 8573C | pass | — | 76.6 [76.4–76.8] | 17.51 [17.41–17.61] | 34.49 [34.47–34.51] | 32.26 [32.15–32.36] | 7.719 [7.664–7.774] |
| b-64-43-bdf2-1e-6 | AMD EPYC 7763 64-Core Processor | pass | — | 93.23 [93.22–93.23] | 32.31 [32.25–32.38] | 57.36 [57.36–57.36] | 39.86 [39.78–39.94] | 18.73 [18.68–18.78] |
| b-64-44-cn-1e-4 | Intel(R) Xeon(R) 6975P-C | pass | — | 102.5 [102.4–102.6] | 26.06 [26.02–26.09] | 53.51 [53.51–53.51] | 48.03 [47.97–48.08] | 13.74 [13.66–13.82] |
| b-64-44-cn-1e-6 | AMD EPYC 7763 64-Core Processor | pass | — | 117.6 [117.6–117.6] | 44.74 [44.46–45.01] | 79.81 [78.83–80.79] | 51.43 [51.12–51.75] | 27.09 [27.03–27.14] |
| b-64-44-bdf2-1e-4 | Intel(R) Xeon(R) 6973P-C | pass | — | 75.7 [75.69–75.7] | 21.71 [21.66–21.76] | 42.59 [42.5–42.69] | 26.69 [26.64–26.74] | 8.737 [8.586–8.887] |
| b-64-44-bdf2-1e-6 | AMD EPYC 9V74 80-Core Processor | pass | — | 83.48 [82.18–84.78] | 33.08 [32.93–33.23] | 59.91 [58.79–61.04] | 33.15 [32.88–33.43] | 18.29 [18.16–18.42] |
| c-64-43-cn-1e-4 | AMD EPYC 9V74 80-Core Processor | pass | — | 71.39 [71.33–71.45] | 19.02 [18.97–19.07] | 32.39 [32.29–32.49] | 49.26 [49.21–49.31] | 15.87 [15.86–15.89] |
| c-64-43-bdf2-1e-4 | AMD EPYC 7763 64-Core Processor | pass | — | 86.29 [86.03–86.54] | 21.72 [21.55–21.89] | 40.72 [40.38–41.06] | 57.29 [57.18–57.39] | 20.08 [20.02–20.15] |
| c-64-44-cn-1e-4 | INTEL(R) XEON(R) PLATINUM 8573C | pass | — | 232.5 [232.2–232.7] | 39.96 [39.77–40.14] | 83.77 [83.35–84.2] | 150.7 [150.6–150.8] | 31.19 [31.16–31.23] |
| c-64-44-bdf2-1e-4 | Intel(R) Xeon(R) 6975P-C | pass | — | 143.2 [143.1–143.3] | 26.38 [25.71–27.05] | 52.84 [52.74–52.94] | 87.3 [87.17–87.44] | 17.33 [17.3–17.35] |
| d-gray-scott-42-cn | INTEL(R) XEON(R) PLATINUM 8573C | pass | 0.2182 [0.2174–0.2189] | — | — | — | 0.179 [0.1781–0.1799] | 0.1584 [0.1552–0.1617] |
| d-hopf-42-cn | AMD EPYC 9V74 80-Core Processor | pass | 31.86 [31.86–31.87] | — | — | — | 25.1 [24.78–25.42] | 23.63 [23.6–23.67] |
| d-turing-42-cn | Intel(R) Xeon(R) 6973P-C | pass | 3.402 [3.399–3.405] | — | — | — | 2.852 [2.806–2.899] | 1.388 [1.329–1.447] |
| d-gray-scott-42-bdf2 | AMD EPYC 7763 64-Core Processor | pass | 0.1955 [0.1932–0.1977] | — | — | — | 0.1603 [0.1591–0.1616] | 0.1526 [0.1501–0.1551] |
| d-hopf-42-bdf2 | AMD EPYC 7763 64-Core Processor | pass | 39.57 [39.54–39.6] | — | — | — | 32.37 [32.04–32.7] | 28.48 [28.37–28.58] |
| d-turing-42-bdf2 | AMD EPYC 7763 64-Core Processor | pass | 3.563 [3.537–3.589] | — | — | — | 3.103 [3.091–3.115] | 1.629 [1.622–1.637] |
| e-64-47-cn-1e-4 | Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz | pass | — | 105.3 [104.6–106] | 38.48 [38.3–38.65] | 53.04 [52.57–53.5] | 57.8 [57.67–57.93] | 20.24 [20.2–20.27] |

## Additional cell

In e-64-47-cn-1e-4, M150 used 0.7525492 times M50's JVPs.

| Arm | Attempts | Accepted | Solver failures | JVPs | Median s |
| --- | ---: | ---: | ---: | ---: | ---: |
| F150 | 488 | 483 | 1 | 81696 | 105.29 |
| F150s | 488 | 483 | 1 | 81696 | 57.8 |
| M150 | 488 | 483 | 1 | 43249 | 53.036 |
| M150s | 488 | 483 | 1 | 43248 | 20.237 |
| M50 | 488 | 483 | 1 | 57470 | 38.477 |

Timed calls with backend compile events: 0 of 296. Cells missing a gate: none.
