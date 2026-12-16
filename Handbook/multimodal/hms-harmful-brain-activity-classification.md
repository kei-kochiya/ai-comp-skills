# HMS — Harmful Brain Activity Classification: Noisy-Vote EEG KL-Divergence Post-Mortem

> **Competition**: [HMS — Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification) *(Kaggle Research; Jan 9 – Apr 9, 2024)*  
> **Platform**: Kaggle  
> **Participation & Prize**: **`2,767` teams** (`17,133` entrants, `3,507` participants, `62,509` submissions) · **`$50,000`** (`$20k / $12k / $7k / $6k / $5k`)  
> **Track**: Multi-Channel Biomedical EEG (`50 s`), Noisy Multi-Rater Vote Distribution (`KL` Divergence), 2-Stage Low→High Vote Curricula, Superlet/CWT/MelSpec 2D/3D CNNs + Raw 1D EEG & `entmax` Post-Processing  
> **Targets & Metric**: `6`-class expert vote distribution (`seizure`, `lpd`, `gpd`, `lrda`, `grda`, `other`). Metric: **Kullback-Leibler (KL) Divergence** ↓ (`~35%` Public / `~65%` Private).

---

## 1. Official Final Top-5 Leaderboard

| Rank | Team | Public KL | Private KL ↓ | Shakeup | Core Paradigm | Primary Source |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| 🥇 **1st** | **`team Sony`** | **`0.216156`** *(#1)* | **`0.272332`** | `0` | **Superlet** (`swinv2_t` CV `0.2229`) + **CWT** (`MaxViT-B`) + multi-scale raw 2D + **pre-norm `+0.02` smoothing** + **`entmax (α≈1.03)`** | [Writeup](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/writeups/team-sony-1st-place-solution-team-sony) |
| 🥈 **2nd** | **`holiday`** (`coolz`) | `0.224280` *(#3)* | `0.273765` | `+1` | **`x3d_l` 3D-CNN** on 16-ch STFT + **raw EEG reshaped `16×10k → 3×160×1000` `EffNet-B5`/`HGNet-B5`** + double-head | [Writeup](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/writeups/holiday-2nd-place-solution) |
| 🥉 **3rd** | **`nvidia/DD`** | `0.225483` *(#4)* | `0.274112` | `+1` | `18×` `MixNet-L/XL` (**paired L/R MelSpec + 10s zoom**) + `5×` **1D-CNN + Squeezeformer** + **no BN/SN (`clip/32`)** | [Writeup](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/writeups/nvidia-dd-3rd-place-solution) · [GitHub](https://github.com/darraghdog/kaggle-hms-3rd-place-solution) |
| **4th** | **`Aillis & GO & bilzard`** | `0.218580` *(#2)* | `0.276039` | `−2` | `8×` 1D+2D (`swinv2_large` 4-model CV `0.2135`, L/R sym 1D CNN + Channel Quality Factor) + `nn.Linear(48,6)` | [Writeup](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/writeups/aillis-go-bilzard-4th-place-solution) · [GitHub](https://github.com/bilzard/hms-4th-place-solution) |
| **5th** | `KTMUD` | `0.225870` *(#5)* | `0.276157` | `0` | — | — |

---

## 2. Critical Forensics: Multi-Rater Vote Count & Duplicate Shift

1. **Train-vs.-Test Vote-Count Shift**: The `106,800` training rows mixed noisy **low-vote rows (`1–9` raters)** with **shift-augmented duplicates** of the exact same `eeg_id` sharing identical labels. In contrast, **test data contained strictly high-vote segments (`>= 10` / `> 9` raters)**!
2. **Deduplicated Patient-Grouped High-Vote CV**:
   - **#3 (`nvidia/DD`)**: Deduplicated **`106,800 → 6,350`** anchor rows (`> 9` votes) inside `4`-fold **`GroupKFold(patient_id)`**.
   - **#4**: Isolated **`5,939`** unique `eeg_id` rows (`vote_sum >= 10`, or `6,366` splitting label transitions).
   - **#1 (`team Sony`)**: `5`-fold `GroupKFold(patient_id)`, middle `50 s` (`10,000` frames), validated strictly on `vote >= 10`.
3. **2-Stage Low→High Vote Training & Vote-Aware Smoothing**:
   - **#1**: Stage 1 (`> 1` vote, `lr=1e-3`) → Stage 2 (`> 9` votes, `lr=1e-4`), **AND** added **`+0.02` to each raw vote count *before* normalizing** (automatically smooths noisy `2–3`-vote rows much harder than clean `15`-vote rows!).
   - **#2**: Stage 1 (`15` ep, loss weight `voters_num / 20`, random offset) → Stage 2 (`5` ep, `voters_num >= 6`).
   - **#3**: Decayed loss weights inside 1D models (`3–8` votes `0.8 → 0.2`, `1–2` votes `0.5 → 0`) while keeping **`>= 8` votes only** for 2D CNNs. *(Note: #4 also probed slightly higher `Seizure`/`LRDA`/`GRDA` prevalence in test than clean train.)*

---

## 3. Core Winning Breakthroughs

### 3.1 Preserving Physical EEG Amplitude & Hemisphere Topology (`#1`, `#2`, `#3`)
- **Drop per-sample/BatchNorm on raw EEG (`−0.020` KL, `nvidia/DD` #3!)**: Standard z-scoring erases **absolute microvolt amplitude** (which separates flat background from seizures!). Fixed clipping **`clip(-1024, 1024) / 32`** (used by both #1 and #3!) gained **`−0.020` KL**!
- **Anatomically paired L/R double-banana ordering (`−0.020` KL, #3!)**: Placing corresponding Left and Right hemisphere bipolar channels adjacent (`LL/RL`, `LP/RP`) plus **L/R hemisphere mirror augmentation** (#2, #4) let 2D/3D CNN kernels directly detect **lateralized asymmetry** (`LPD` vs `GPD`, `LRDA` vs `GRDA`)!
- **Richer Time-Frequency & 3D/Raw-2D Representations**:
  - **Superlet scalograms (`0.5–20 Hz`, #1)**: `Muku`'s `swinv2_tiny_window16` hit **`0.2229` CV** (beating STFT!).
  - **18-ch CWT (`0.5–40 Hz`, `40` scales → `512×512`, #1)** → `MaxViT_base` (CV `0.2399`).
  - **Raw EEG reshaped into 2D (`#2`)**: Reshaping `16 × 10,000 → 3 × 160 × 1,000` fed into `EffNet-B5`/`HGNet-B5` hit **`0.230978` Pub / `0.282873` Priv solo** — **crushing** concatenated STFT `EffNet-B5` (`0.2625 / 0.3049`)!
  - **`x3d_l` 3D-CNN (`#2`)**: Treated the 16-ch STFT as a 3D `(channel, freq, time)` volume (`0.25` Pub / `0.29` Priv solo).
  - **Paired L/R MelSpec + zoomed `10 s` center (`#3`)**: Adding the zoomed `10 s` scored center window alongside full `50 s` gave **`−0.006` KL** (while `10`-min provided Kaggle spectrograms failed!).

### 3.2 `nvidia/DD` (#3) Verified Ablation Table & `entmax` Post-Processing (`#1`)
- **`nvidia/DD` (#3) cumulative/component KL deltas** (final `23`-model blend: **CV `0.207` / Pub `0.225` / Priv `0.274112`**):
  - Augmentations: **`−0.030+`**
  - Paired L/R node ordering: **`−0.020`**
  - Dropping sample/batch norm → `clip(-1024, 1024) / 32`: **`−0.020`**
  - Low-vote inclusion in 1D models (`Squeezeformer` best single `0.257` CV): **`−0.010`**
  - `10 s` center-window magnification: **`−0.006`**
  - Learned `nn.Linear(23, 1)` blend: **`−0.003`**
  - Class-logit bias PP: **`−0.001`** *(Public #9 → #4)*
- **Sparse `entmax` (`α ≈ 1.03`) replacing softmax (`team Sony`, #1)**: Improved **both Public AND Private LB by `~−0.004` KL**! Because `KL(p || q)` penalizes leaking probability mass onto impossible classes when true expert votes are `0`, `entmax` (with `α` slightly above `1.0`) sharpens and cleans noisy tiny tails without risking `log(0)` explosions on active classes! *(Combined with per-class non-negative linear regression blending.)*

---

## 4. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Per-sample / batch normalization on EEG** (#3) | **`+0.020` worse KL** | Destroys absolute microvolt voltage scale critical for distinguishing seizures/artifacts from normal activity. |
| **Using `vote = 1` or `< 8` votes directly in 2D CNNs** (#1, #3) | Hurt CV/LB | Single-rater labels are extremely noisy one-hot spikes that corrupt `KL` calibration on `>= 10`-voter test distributions. |
| **Pseudo-labeling** (#3) | Failed | Amplified noisy/uncertain rater distributions rather than converging toward true multi-rater consensus. |
| **Provided `10`-min Kaggle spectrograms** (#3) & **`10 s / 25 s` crops alone** (#1) | Failed / worse than raw `50 s` EEG | Raw `50 s` EEG (`200 Hz`) preserves fine spike-wave morphology and central `10 s` alignment lost in coarse `10`-min STFTs. |
| **Standard STFT vs. Superlets** (#1 `Muku`) & **`0.5–20 Hz` vs. `0.5–40 Hz` CWT** (#1) | Worse | Superlets preserve simultaneous high time + frequency resolution; higher frequencies (`20–40 Hz`) carry fast seizure spikes. |
| **Vanilla ViT on stacked spectrograms** (#2) | Underperformed CNNs/`x3d`/SwinV2 | Non-overlapping patches ignore cross-channel bipolar montage alignment. |

---

## 5. Verified Primary Sources
- **Competition**: [Kaggle — HMS Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification)
- **1st (`team Sony`)**: [Writeup](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/writeups/team-sony-1st-place-solution-team-sony) · [Train NB](https://www.kaggle.com/code/sugupoko/1st-place-all-train-code/notebook) · [Infer NB](https://www.kaggle.com/code/sugupoko/1st-place-hms-inference-code)
- **2nd (`holiday` / `coolz`)**: [Writeup](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/writeups/holiday-2nd-place-solution)
- **3rd (`nvidia/DD`)**: [Writeup](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/writeups/nvidia-dd-3rd-place-solution) · [GitHub](https://github.com/darraghdog/kaggle-hms-3rd-place-solution)
- **4th (`Aillis & GO & bilzard`)**: [Writeup](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/writeups/aillis-go-bilzard-4th-place-solution) · [GitHub](https://github.com/bilzard/hms-4th-place-solution)
