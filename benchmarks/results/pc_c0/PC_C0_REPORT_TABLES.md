# PC-C0 report tables

## Stream hashes

| Case | SHA-256 | Attempts | S | G0 |
| --- | --- | --- | --- | --- |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | fb5e8db3759d958bbff41c6b9db6d958b35cc3aafefd02c355a03da422dc4a39 | 15290 | 7631 | True |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | dca6a89032ea18ca0666f6e62f1cef071089f3c98a80af63b931d19d52f5c818 | 20802 | 7765 | True |
| schnakenberg_64_periodic_cn_0.0001_D1 | 9f9bcda0e150106ceb74ae6972f195725621c0f20431e6d19ddee161aa2aa8fe | 12464 | 6167 | True |
| schnakenberg_64_periodic_cn_1e-06_D1 | e4f98dfddb50574d86e9f4604ed33c1242dc21c395048c38cf9388c534d4a8c7 | 16121 | 5340 | True |
| schnakenberg_128_periodic_bdf2_0.0001_D1 | 978c36ddb6e99601c5a16423395e9a14a35510e741f0613838588b0f5c71ffc7 | 9660 | 4722 | True |
| schnakenberg_128_periodic_bdf2_1e-06_D1 | 8456b26efb69555c0c2c778441e253e4516f68c8b580ad3e0b925f200376cd5b | 16267 | 5597 | True |
| schnakenberg_128_periodic_cn_0.0001_D1 | 0c9ef8eba3e1988e3826cb3953ab09db4e4015e8b2b8c8c065acf8dfa3f948cb | 14235 | 7101 | True |
| schnakenberg_128_periodic_cn_1e-06_D1 | 3613b133b666fa53ea4baf0b7fa90d86f95bd202a9a3c1157f23bfef9fa1e9c9 | 17479 | 6231 | True |

## Predictions

| Prediction | Threshold | Measured | Passed |
| --- | --- | --- | --- |
| P1 | S_aux/S in [0.52, 0.80], S_pri/S <= 0.05, CN share larger at each rtol | {"aux_share": 0.7299929375906032, "primary_share": 0.00115228784893878, "cn_greater": {"0.0001": false, "1e-06": false}} | False |
| P2 | g=1 share >= 0.80 and median r in [1.0, 1.25] at 1e-4; g=1 less common at 1e-6 | {"g_one_share": 0.9763370373331202, "median_r": 1.125, "lowered_at_1e_6": {"cn": true, "bdf2": false}} | False |
| P3 | AUC(sigma) <= AUC(h) + 0.005 and max(h50)/min(h50) <= 2 | {"AUC_h": 0.975264864176331, "AUC_sigma": 0.9752648661458215, "h50_factor": 1.633570162930772, "h50": {"schnakenberg_64_periodic_bdf2_0.0001_D1": 0.023153216673742733, "schnakenberg_64_periodic_bdf2_1e-06_D1": 0.022566924693841812, "schnakenberg_64_periodic_cn_0.0001_D1": 0.032911594581208264, "schnakenberg_64_periodic_cn_1e-06_D1": 0.03686465484896563}, "attempts": 64651} | True |
| P4 | M2 relative LOTO improvement over M1 < 0.02 | {"relative_improvement": 0.2665136347656982} | False |
| P5 | S JVP share >= 0.50 and S_aux auxiliary JVP share >= 0.15 | {"S_jvps": 11598656, "S_aux_auxiliary_jvps": 5734784, "total_jvps": 16809123, "S_share": 0.6900214841666635, "S_aux_auxiliary_share": 0.3411709224806077} | True |
| P6 | Default M below H1 in every case; C_fixed(400) best fixed cap; at least one passing arm | null | None |
| P7 | Every 128/64 h50 ratio in [1/1.5, 1.5] | {"schnakenberg_128_periodic_bdf2_0.0001_D1": {"h50_64": 0.023153216673742733, "h50_128": 0.038109525391166514, "ratio": 1.6459710945643773, "passes": false}, "schnakenberg_128_periodic_bdf2_1e-06_D1": {"h50_64": 0.022566924693841812, "h50_128": 0.03310812580693501, "ratio": 1.4671084454839225, "passes": true}, "schnakenberg_128_periodic_cn_0.0001_D1": {"h50_64": 0.032911594581208264, "h50_128": 0.028721653849743838, "ratio": 0.8726910444546864, "passes": true}, "schnakenberg_128_periodic_cn_1e-06_D1": {"h50_64": 0.03686465484896563, "h50_128": 0.03198661007682885, "ratio": 0.8676769173040649, "passes": true}} | False |

## S causes

| Case | S_aux count / share | S_pri count / share | S_both count / share |
| --- | --- | --- | --- |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 7248 / 0.94981 | 2 / 0.000262089 | 381 / 0.0499279 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 7479 / 0.963168 | 0 / 0 | 286 / 0.0368319 |
| schnakenberg_64_periodic_cn_0.0001_D1 | 2636 / 0.427436 | 0 / 0 | 3531 / 0.572564 |
| schnakenberg_64_periodic_cn_1e-06_D1 | 2276 / 0.426217 | 29 / 0.00543071 | 3035 / 0.568352 |

## Episodes

| Case | g=1 | g=2 | g=3 | g≥4 | Median r | IQR r | E episodes between |
| --- | --- | --- | --- | --- | --- | --- | --- |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 6544 | 261 | 5 | 2 | 1.125 | [1.125, 1.125] | 0 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 6675 | 262 | 2 | 2 | 1.125 | [1.125, 1.125] | 0 |
| schnakenberg_64_periodic_cn_0.0001_D1 | 5669 | 23 | 3 | 2 | 1.125 | [1.125, 1.125] | 0 |
| schnakenberg_64_periodic_cn_1e-06_D1 | 4844 | 53 | 2 | 2 | 1.125 | [1.125, 1.125] | 0 |

## Controller replay

| Case | Matches | Checked | Match rate | Mismatch classes |
| --- | --- | --- | --- | --- |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 15285 | 15288 | 0.9998037676609105 | [{"stage": "bdf2", "cause": "A", "mismatches": 3, "first_id": 15280}] |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 20799 | 20800 | 0.999951923076923 | [{"stage": "bdf2", "cause": "A", "mismatches": 1, "first_id": 20798}] |
| schnakenberg_64_periodic_cn_0.0001_D1 | 12457 | 12462 | 0.9995987802920879 | [{"stage": "cn", "cause": "A", "mismatches": 5, "first_id": 12452}] |
| schnakenberg_64_periodic_cn_1e-06_D1 | 16115 | 16119 | 0.999751845647993 | [{"stage": "cn", "cause": "A", "mismatches": 4, "first_id": 16111}] |

## Error model

| Case | Median log change | Flagged |
| --- | --- | --- |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 0.16344810681322475 | False |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 0.0672683044018374 | False |
| schnakenberg_64_periodic_cn_0.0001_D1 | 0.23522654906340978 | False |
| schnakenberg_64_periodic_cn_1e-06_D1 | 0.01816969472228358 | False |

## Outcome models

| Model | Pooled LOTO log-loss | Coefficients | Selected |
| --- | --- | --- | --- |
| M0 | 0.1836410657343737 | {"features": ["log_h", "bdf2"], "centre": [-4.806754288414751, 0.5580578800018561], "scale": [2.886754539709676, 0.49661784358758965], "intercept": -5.839850657617869, "coefficients": [13.892538422623089, 0.9925552267045517]} | False |
| M1 | 0.18364105316181448 | {"features": ["log_h", "bdf2", "log_rho_last"], "centre": [-4.806754288414751, 0.5580578800018561, 7.281256937708198], "scale": [2.886754539709676, 0.49661784358758965, 0.07631607084106816], "intercept": -5.84746182439006, "coefficients": [13.892539638740207, 0.992555377103266, 0.030761315310805934]} | False |
| M2 | 0.13469820859145848 | {"features": ["log_h", "bdf2", "log_rho_last", "K_prev", "exhausted_prev", "log_h_over_h_prev"], "centre": [-4.806754288414751, 0.5580578800018561, 7.281256937708198, 0.8172021056647898, 0.7062381092326492, 0.6089280172165636], "scale": [2.886754539709676, 0.49661784358758965, 0.07631607084106816, 0.3523397002979513, 0.4554841844673966, 0.8458807561999131], "intercept": -3.5894579088606458, "coefficients": [9.726145398336929, 0.5734319414849584, 0.06686090406346108, -0.8039768370780318, -0.632499321104195, 1.445231622443583]} | True |

## G1

| Held out | AUC | Calibration max | Pass |
| --- | --- | --- | --- |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 0.9713099070856482 | 0.19698789475572948 | False |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 0.983420692881885 | 0.16052958805833767 | False |
| schnakenberg_64_periodic_cn_0.0001_D1 | 0.9970988341414136 | 0.5170867272815789 | False |
| schnakenberg_64_periodic_cn_1e-06_D1 | 0.9966818260238868 | 0.27714447893145033 | False |

## G2

| Case | Logged | Simulated | Pass |
| --- | --- | --- | --- |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | {"S_share": 0.4990843688685415, "attempts_per_time": 152.9, "JVPs_per_time": 39950.33} | {"S_share": 0.4996380454199117, "attempts_per_time": 157.7546, "JVPs_per_time": 41382.0178} | True |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | {"S_share": 0.3732814152485338, "attempts_per_time": 208.02, "JVPs_per_time": 39382.96} | {"S_share": 0.3744804587688457, "attempts_per_time": 209.8486, "JVPs_per_time": 40278.8829} | True |
| schnakenberg_64_periodic_cn_0.0001_D1 | {"S_share": 0.4947849807445443, "attempts_per_time": 124.64, "JVPs_per_time": 43052.48} | {"S_share": 0.49266328552008265, "attempts_per_time": 117.7707, "JVPs_per_time": 41374.4336} | True |
| schnakenberg_64_periodic_cn_1e-06_D1 | {"S_share": 0.3312449599900751, "attempts_per_time": 161.21, "JVPs_per_time": 45705.46} | {"S_share": 0.3370042917116843, "attempts_per_time": 166.7866, "JVPs_per_time": 47159.6851} | True |

## Arms

| Arm | Case W | Pooled W | 5–95% | S | E | Attempts | Flags | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | {"schnakenberg_64_periodic_bdf2_0.0001_D1": 1.0, "schnakenberg_64_periodic_bdf2_1e-06_D1": 1.0, "schnakenberg_64_periodic_cn_0.0001_D1": 1.0, "schnakenberg_64_periodic_cn_1e-06_D1": 1.0} | 1.0 | [1.0, 1.0] | 2716335 | 1800 | 6521605 |  | None |

## Shortlist

| Decision | Arms |
| --- | --- |
| replay not valid |  |

## Phase times

| Phase | Seconds |
| --- | --- |
| G0 | 1.634730124998896 |
| G0b | 0.4426402820026851 |
| descriptive | 0.10830778099625604 |
| models_and_G1 | 0.5956297520024236 |
| runtime_estimate | 3.10925300999952 |
| G2 | 11.058100733003812 |
| arms | 0.00024170800315914676 |
