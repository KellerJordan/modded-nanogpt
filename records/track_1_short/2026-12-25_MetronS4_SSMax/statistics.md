# Official 8×H100 Certification Statistics: METRON-S4 + SSMax (G=40, 1182 st) vs HEAD (4ea6b93, G=52)

| Arm | n | Steps | Wall Time (`train_time`) | Final `val_loss` | Range | Runs `> 3.28` | One-Sided `t` (`< 3.28`) | One-Sided `p (< 3.28)` |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **HEAD (4ea6b93, G=52)** | 6 | 1194 | `40.374 ± 0.026 s` | `3.27618 ± 0.00104` | `3.2749 – 3.2779` | 0 / 6 | `-8.956` | `1.447e-04` |
| **METRON-S4 + SSMax (G=40, 1182 st)** | 6 | 1182 | `39.754 ± 0.013 s` | `3.27797 ± 0.00105` | `3.2763 – 3.2790` | 0 / 6 | `-4.743` | `2.568e-03` |

## Paired & Welch Comparison
- **Paired Δtime (`cand - base`, n=6):** `-0.620 ± 0.027 s` (`-1.54%`), one-sided paired `t = -55.522`, **`p = 1.792e-08`**
- **Welch two-sample Δtime:** `t = -51.297`, `df = 7.4`, two-sided `p = 1.145e-10`
- **Mean Δval_loss (`cand - base`):** `+0.00178`

## Per-Run Logs

| Pair | Base Time (s) | Base Val | Base Log | Cand Time (s) | Cand Val | Cand Log | Δtime (s) |
|---:|---:|---:|---|---:|---:|---|---:|
| 1 | 40.387 | 3.2768 | `f3d3cd55-9e3a-478a-bfe1-d75c8b746844.txt` | 39.771 | 3.2783 | `62d200e2-37c4-4607-9fc8-4f73f721a6d6.txt` | -0.616 |
| 2 | 40.381 | 3.2757 | `e82fd037-524b-43c9-9145-19a76c8f6dd2.txt` | 39.742 | 3.2788 | `9f8710f7-f221-4f62-b803-e29a849aad0e.txt` | -0.639 |
| 3 | 40.402 | 3.2757 | `a7901dfb-2bde-4d9f-be59-ee9897bd3e41.txt` | 39.758 | 3.2783 | `f4cf582e-6db5-48c9-91ab-0e9c7ed5a2b2.txt` | -0.644 |
| 4 | 40.375 | 3.2749 | `73915c80-293a-4c87-add6-28222e066915.txt` | 39.736 | 3.2771 | `777680ab-21f5-427b-9e8b-284f1ac88ec6.txt` | -0.639 |
| 5 | 40.373 | 3.2761 | `30201822-27ae-4085-89d2-31bb03f49dfa.txt` | 39.764 | 3.2790 | `64715f6c-7625-4daa-a860-61e1421c559e.txt` | -0.609 |
| 6 | 40.324 | 3.2779 | `30e9db1b-62c9-4d70-98f3-5e1d003f2619.txt` | 39.752 | 3.2763 | `5e8032f2-dba5-4396-a723-0fd3e0d77a4b.txt` | -0.572 |
