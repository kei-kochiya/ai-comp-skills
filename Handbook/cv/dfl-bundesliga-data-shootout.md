# DFL — Bundesliga Data Shootout: Fine-Grained Video Action Spotting Post-Mortem

> **Competition**: [DFL — Bundesliga Data Shootout](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout) *(Kaggle Featured 2-Stage Live Forecasting; Jul 30 – Oct 13, 2022; live forecasting ended Dec 21, 2022)*  
> **Platform**: Kaggle *(Code Competition, `≤ 9 h` offline runtime)*  
> **Participation & Prize**: **`530` teams** (`6,271` entrants, `610` participants, `846` submissions) · **`$25,000`** (`$12k / $8k / $5k`)  
> **Track**: Long-Form Video Action Spotting (`~50`-min match halves), 2.5D/3D & `TSM` EfficientNets, Sub-Second Temporal Localization (`0.15–0.35 s`!), Fast Threaded Video Decoding & External Ball/Action Pretraining  
> **Dataset**: Only **`8` training matches** (`4` full + `4` single half = `12` halves) + `10` unlabeled clips. Private LB ran live on unseen fall 2022 `~50`-min match halves *(single final LB; no Public/Private rank-change column)*.  
> **Evaluation Metric**: **Event Detection mAP** ↑ averaged over `3` classes and `5` **ultra-tight timestamp tolerance windows**:
> - `Challenge`: `[0.30, 0.40, 0.50, 0.60, 0.70] s`
> - `Play`: `[0.15, 0.20, 0.25, 0.30, 0.35] s`
> - `Throw-In`: `[0.15, 0.20, 0.25, 0.30, 0.35] s`

---

## 1. Official Final Top-5 Leaderboard

| Rank | Team | Final mAP ↑ | Core Paradigm | Primary Source |
| :---: | :--- | :---: | :--- | :--- |
| 🥇 **1st** | **`Team Hydrogen Scores!`** | **`0.905563`** | Single-stage **2.5D+3D `EffNetV2-B0/B1`** (`1024×1024` **grayscale**!) + late 3D convs + SoccerNet pretrain + **alternating-frame dual-model infer** | [Writeup](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout/writeups/team-hydrogen-scores-team-hydrogen-1st-place-solut) |
| 🥈 **2nd** | **`K_mat`** | `0.848871` | 4-stage geometric: **`RAFT` flow → 9-ch `CenterNet` ball detector → Dijkstra ball path → 1D CNN** | [Writeup](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout/writeups/k-mat-2nd-place-solution) |
| 🥉 **3rd** | **`Camaro`** (`bamps53`) | `0.837569` | `6×` **2.5D `EffNet-B2/B3/B4` + `TSM` (`n_div=8`) + 1D U-Net (`LayerNorm`)** + SoccerNet ball-heatmap pretrain | [Writeup](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout/writeups/camaro-public-3rd-place-solution) |
| **4th** | `ohkawa3` | `0.814228` | — | — |
| **5th** | `kzykmyzw` | `0.809664` | — | — |

*(Staggering **`+0.0567` mAP blowout** by `Team Hydrogen Scores!` — `0.9056` vs. `0.8489`!)*

---

## 2. Core Winning Breakthroughs

### 2.1 High-Res Grayscale 2.5D+3D with Cached Feature Reuse (`Team Hydrogen`, #1, `0.9056`)
- **Drop RGB color → `1024 × 1024` grayscale!** On broadcast soccer, jersey colors, turf lighting, and stadiums are massive spurious confounders across only `8` training matches (and `3×` cheaper to decode/run!). Stacking **`3` consecutive grayscale frames `{t−1, t, t+1}`** as the 3 input channels lets a standard pretrained `EffNetV2-B0/B1` encode instantaneous motion directly into RGB filters — **plus `+128 px` extra resolution at inference** further lifted CV/LB!
- **Late-only 3D aggregation with feature caching**: Passed `5` strided 2.5D triplets (`step=3`, spanning `15` frames) through the `EffNetV2` trunk — **caching each frame's 2.5D features** so sliding across a `50`-min video avoids redundant backbone passes — and placed **3D convolutions *only* in the last block & final conv** before pooling.
- **SoccerNet pretraining (`~+0.020` mAP)** + BCE on tight hard-label windows + Mixup; fixed `4`-video holdout CV hit **`0.857`** before full-data retraining.
- **Alternating-frame `2`-model ensemble trick**: Because predicting every frame with `2` models took `2×` runtime, `#1` **predicted every 2nd frame per model, alternating between the `2` models** (`~25 min`/video, `~2.5 h`/model, `~5 h` total inside `9 h`)!

### 2.2 Explicit Optical-Flow Ball Tracking vs. `TSM` + 1D U-Net (`#2`, `#3`)
- **`K_mat` (#2, `0.8489`)**: 4-stage pipeline: self-supervised low-res `RAFT` global camera flow → `9`-ch `CenterNet` ball detector (`RGB` + flow-warped prev/next frame diffs, iteratively self-annotated) → **Dijkstra min-cost ball trajectory smoothing** → `2`-stage 1D CNN (`1 s` ball crop + path → `4 s` sequence) + max-pool peak detection + Gaussian smoothing on `challenge`.
- **`Camaro` (#3, `0.8376`)**: `2.5D` `EffNet-B2/B3/B4` with **`TSM` (`TemporalShift`, `n_div=8`) after every block** + **1D U-Net (`LayerNorm`, *not* `BatchNorm`!)** (some + LSTM/GRU). Pretrained a `1/32`-scale `CenterNet` 2D Gaussian ball heatmap on `20k` SoccerNet frames to stabilize `TSM`.
  - **2-stage clip-length curriculum**: Trained `32`-frame clips → **froze 2D backbone** and fine-tuned `128`-frame sequences with **1D Gaussian soft labels (`offset=5, sigma=3`)**, `50/50` pos/neg sampling, class-balanced alpha Focal Loss (`β=0.9999`), manifold Mixup, and EMA.
  - **Fast decoding & overlap-crop NMS**: Replaced slow `cv2.VideoCapture` + PyTorch DataLoader with a **threaded video reader**, **decoded `(540, 960)` *once* and resized to `(480, 800)` / `(360, 640)` on GPU**, predicted `64`-frame windows keeping the **center `48` frames** (discarding boundary artifacts), and applied class-specific NMS `[12, 6, 6]` frames for `[challenge, play, throwin]`. *(Single best `0.768` → `6`-model ensemble `0.827` → final `0.8376`.)*

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Full RGB color** (#1) | Worse generalization & slower runtime than grayscale `{t−1, t, t+1}` | Unseen jersey kits, grass tones, and stadium lighting vary sharply across `8` train matches vs. unseen fall matches. |
| **Pseudo-labeling unlabeled clips/regions** (#1, #3) | Failed for **both** teams | `0.15 s` (`~3–4` frame) tolerance windows make noisy pseudo-timestamps actively degrade localization precision. |
| **Larger 2D backbones & Transformer heads (`ActionFormer`, `VideoMAE`)** (#1, #3) | Overfit (`N=8` matches!) / failed | High resolution (`1024px`) on lean `EffNetV2-B0/B1` crushed giant backbones at small `N` + tight `9 h` cap. |
| **`BatchNorm` inside 1D temporal U-Net** (#3) | Failed → replaced with **`LayerNorm`** | Small batch size of long `128`-frame video clips corrupts BN running stats. |
| **Cropping around ball or feeding predicted ball heatmap as extra input** (#3) | Failed | Loses surrounding player/pitch context needed to distinguish `play` vs. `challenge` vs. `throwin` (and noisy heatmaps confuse the CNN). |

---

## 4. Verified Primary Sources
- **Competition**: [Kaggle — DFL Bundesliga Data Shootout](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout)
- **1st (`Team Hydrogen Scores!`)**: [Writeup](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout/writeups/team-hydrogen-scores-team-hydrogen-1st-place-solut)
- **2nd (`K_mat`)**: [Writeup](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout/writeups/k-mat-2nd-place-solution)
- **3rd (`Camaro`)**: [Writeup](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout/writeups/camaro-public-3rd-place-solution)
