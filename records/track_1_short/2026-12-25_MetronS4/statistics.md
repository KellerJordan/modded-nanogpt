# Official 8×H100 Certification Statistics: METRON-S4 (G=52, 1194 st) vs HEAD (4ea6b93, G=52)

| Arm | n | Steps | Wall Time (`train_time`) | Final `val_loss` | Range | Runs `> 3.28` | One-Sided `t` (`< 3.28`) | One-Sided `p (< 3.28)` |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **HEAD (4ea6b93, G=52)** | 6 | 1194 | `40.374 ± 0.026 s` | `3.27618 ± 0.00104` | `3.2749 – 3.2779` | 0 / 6 | `-8.956` | `1.447e-04` |
| **METRON-S4 (G=52, 1194 st)** | 6 | 1194 | `40.231 ± 0.019 s` | `3.27575 ± 0.00143` | `3.2741 – 3.2783` | 0 / 6 | `-7.283` | `3.817e-04` |

## Paired & Welch Comparison
- **Paired Δtime (`cand - base`, n=6):** `-0.143 ± 0.023 s` (`-0.35%`), one-sided paired `t = -15.169`, **`p = 1.128e-05`**
- **Welch two-sample Δtime:** `t = -10.762`, `df = 9.1`, two-sided `p = 1.840e-06`
- **Mean Δval_loss (`cand - base`):** `-0.00043`

## Per-Run Logs

| Pair | Base Time (s) | Base Val | Base Log | Cand Time (s) | Cand Val | Cand Log | Δtime (s) |
|---:|---:|---:|---|---:|---:|---|---:|
| 1 | 40.387 | 3.2768 | `f3d3cd55-9e3a-478a-bfe1-d75c8b746844.txt` | 40.243 | 3.2758 | `3ccc4986-0a8a-465d-9fed-9e9421c16d4b.txt` | -0.144 |
| 2 | 40.381 | 3.2757 | `e82fd037-524b-43c9-9145-19a76c8f6dd2.txt` | 40.244 | 3.2750 | `18b079b2-7188-4220-87ab-06366e570c65.txt` | -0.137 |
| 3 | 40.402 | 3.2757 | `a7901dfb-2bde-4d9f-be59-ee9897bd3e41.txt` | 40.215 | 3.2761 | `67d83d59-8cd5-49c6-a378-3907e8e11c35.txt` | -0.187 |
| 4 | 40.375 | 3.2749 | `73915c80-293a-4c87-add6-28222e066915.txt` | 40.249 | 3.2783 | `1ccb1b1a-ea91-48b1-9707-31190ed55266.txt` | -0.126 |
| 5 | 40.373 | 3.2761 | `30201822-27ae-4085-89d2-31bb03f49dfa.txt` | 40.232 | 3.2752 | `277592fc-7a92-493f-a05d-59905ddd19dd.txt` | -0.141 |
| 6 | 40.324 | 3.2779 | `30e9db1b-62c9-4d70-98f3-5e1d003f2619.txt` | 40.201 | 3.2741 | `a739f6c0-24e3-452e-8f20-9fe5ae03e7e9.txt` | -0.123 |
