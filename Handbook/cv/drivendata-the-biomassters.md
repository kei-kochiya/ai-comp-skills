# DrivenData — The BioMassters: Multi-Temporal SAR + Optical Biomass Regression Post-Mortem

> **Competition**: [The BioMassters](https://www.drivendata.org/competitions/99/biomass-estimation/) *(DrivenData; completed Jan 2023)*  
> **Platform**: DrivenData  
> **Participation & Prize**: **`976` joined** · `1,000+` submissions · **`$10,000`** (`$8k` main + `$2k` MATLAB bonus)  
> **Track**: Geospatial Earth Observation (EO), Multi-Sensor (`Sentinel-1 SAR + Sentinel-2 Optical`), Multi-Temporal Pixel-Wise Regression & Missing-Month Attention Pooling  
> **Dataset**: `2,560 × 2,560 m` (`256 × 256` px) Finnish forest chips with **`12` monthly** acquisitions (`00–11`) combining **Sentinel-1 SAR** + **Sentinel-2 optical** (**`15` bands/month**; target = LiDAR-derived pixel-level aboveground biomass AGBM; **`2,773`** test chips). Heavy cloud cover, missing months, `NaN`s, and extreme AGBM label outliers (`>= 400`).  
> **Evaluation Metric**: **Average RMSE** ↓ *(per-pixel RMSE computed per `256 × 256` chip, then averaged across all `2,773` test chips)*.

---

## 1. Official Final Leaderboard (`drivendataorg/the-biomassters`)

| LB Rank | Prize | Team / Winner | Public RMSE | Private RMSE ↓ | Temporal Fusion Paradigm |
| :---: | :---: | :--- | :---: | :---: | :--- |
| **1** | 🥇 **1st** | **`kbrodt`** | *not stated* | **`27.6280`** | **Shared 2D `EffNetV2-L` UNet + masked bottleneck temporal `AttentionPooling`** + month dropout |
| **2** | 🥈 **2nd** | **`Just4Fun`** (`qqggg`, `HongweiFan`) | **`27.3891`** | `27.6779` | **3D `Swin UNETR` (SwinV2)** over `[B, 15, 12, 256, 256]` + weighted **MAE + SSIM** |
| **3** | *(unshared)* | `Team TrueFit` (`_NQ_`) | *not stated* | `27.8294` | *Did not share solution* |
| **4** | 🥉 **3rd Prize** | **`yurithefury`** | `27.7930` | `28.0438` | `15×` **2D `UNet++`** on stacked **cloud-free median composites** (`2S–6S`) + Huber + encoder-freeze FT |
| — | 🏅 *MATLAB* | `D_R_K_A` | *not stated* | `31.08` | 1D CNN pixel regression → appended as `16th` band → 3D U-Net |

---

## 2. Three Contrasting Multi-Temporal Fusion Paradigms

### 2.1 Shared 2D Encoder + Masked Bottleneck Temporal Attention (`kbrodt`, #1, `27.6280`)
- **Why it won**: Rather than forcing a 3D CNN to learn from scratch or losing temporal ordering via channel stacking, `kbrodt` leveraged an **ImageNet-21k pretrained 2D `tf_efficientnetv2_l_in21k` encoder** shared independently across all `12` months (`[B·T, 15, 256, 256]`, min-max normalized).
- **Per-pixel temporal `AttentionPooling` (at the encoder bottleneck!)**:
  $$\alpha_t = \operatorname{softmax}_t\!\big(W_2\,\operatorname{GELU}(\operatorname{LN}(W_1 h_t)) + m_t\big), \quad m_t = \begin{cases} 0 & \text{valid month} \\ -\infty & \text{missing month} \end{cases}$$
  Setting missing-month logits to **`-inf`** cleanly handles arbitrary missing/cloudy tiles with zero ad-hoc imputation artifacts before passing the aggregated feature map to a **heavy 2D decoder** → `[B, 1, 256, 256]`.
- **Month ("word") dropout augmentation**: With `p=0.5`, randomly drops each month with `p=0.3` (zeroing image & setting mask, guaranteeing `>= 1` surviving month) + VFlip & rotations. Forces robustness to cloudy/missing test months!
- **Outlier-masked exact metric loss (`NoNaNRMSE`)**: Computes exact per-chip spatial RMSE while **masking out extreme label outliers (`target >= 400`)** during training (no target log/sqrt transform).
- **Long schedule & TTA**: `AdamW` (`lr=1e-3, wd=1e-2`), cosine LR, `bs=8/GPU` (`2× A100 40GB`, `8` days): **`900` epochs** on 1 fold + **`200` epochs** fine-tuning on full data; HFlip + VFlip TTA.

### 2.2 3D Spatiotemporal Transformer + Structural Loss (`Just4Fun`, #2, `27.6779`)
- Stacked S1+S2 into a 3D tensor `[B, 15, 12, 256, 256]` and adapted MONAI **`Swin UNETR` with SwinV2 attention**, projecting the head to 2D `[B, 1, 256, 256]`.
- Clipped per-feature and label outliers to manually inspected min/max bounds (`plain` normalization).
- **Surrogate loss**: Weighted **MAE (`L_rec`) + SSIM (`L_ssim` via `piqa`)** — adding SSIM preserved fine spatial canopy structure under noisy LiDAR labels.
- **5-fold CV ensemble** (simple average; D4-subset 3D flip/rot90 aug; no TTA in default script): Fold 0–4 val = `27.9676 / 27.4368 / 27.5011 / 27.8954 / 28.0946` (mean **`27.7781`**) → Public **`27.3891`** → Private **`27.6779`**.

### 2.3 Cloud-Free Median Composites + 2-Stage Encoder Freeze (`yurithefury`, 3rd Prize, `28.0438`)
- Collapsed `12` noisy months into `k` **cloud-free median composites** (`2S=28ch`, `3S=42ch`, `4S=56ch`, `6S=84ch`) fed into **`15` 2D `UNet++` models** (`timm-efficientnet-b7/b8`, `se_resnext50/101`, `senet154`, `xception`), trained with **Huber loss** (`AdamW lr=1e-3`, `bs=32`, FP16, `200` ep).
- **Composite granularity ablation (`UNet++ se_resnext50`, `10%` val = `869` chips)**: `2S` `29.3894` → `3S` `29.0204` → **`4S` `28.7029`** (`6S` `28.7986`). Best single: `6S` + `timm-efficientnet-b7` (**`28.5587`**) / `b8` (**`28.5591`**).
- **Freeze-encoder + no-aug fine-tune (`100` extra ep)**: Freezing encoder weights and disabling spatial augmentations after epoch `200` improved every model by **`~0.1` RMSE** on average!
- Averaged top-`2` checkpoints per model, then blended `15` models via `scipy.optimize.curve_fit` (`28.5587` best single → **`27.8108`** val → **`28.0438`** Priv). *(Note: `6S` occasionally produced validation `NaN`s, guarded with `torch.nan_to_num`.)*

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Adding handcrafted S2 vegetation indices & S1 `VV/VH` ratio** (#3) | **Hurt** val RMSE (`4SI`/`2SI` worse than raw `4S`/`2S`; `2SI` vs `2S` slight noise) | Deep pretrained multi-band CNNs already learn richer nonlinear ratios across all `14–15` raw bands; redundant indices added collinearity/channel noise. |
| **Log- or sqrt-scaled target MSE, `TweedieLoss`, `RMSLELoss`** (#3) | Worse than **Huber** / direct outlier-masked **RMSE** | Average RMSE strongly penalizes uncalibrated back-transformation bias in high-biomass stands; outlier masking (`<400`) or Huber outperformed target warping. |
| **3D CNNs, `SegFormer`, `GroupNorm`, `VT-Unet`, `UNet`/`MANet`** (#1, #2, #3) | All failed to enter final ensembles | Weak spatial inductive bias or lack of strong ImageNet-21k 2D pretraining vs. shared 2D `EffNetV2-L` + temporal attention (`#1`) or `SwinV2 UNETR` (`#2`). |
| **Early (pre-encoder) or late (post-decoder) temporal aggregation** (#1) | Worse than **bottleneck** (post-encoder) attention pooling | Early fusion blurs cloud/missing states across raw pixels; late fusion loses cross-month spatial context before decoding. |
| **Focal Frequency Loss** (#2) & **LightGBM / CNN stacking** (#3) | No improvement over MAE+SSIM / `curve_fit` linear blend | Pixel-level non-linear meta-learners overfit; simple non-negative/weighted averaging of diverse encoders generalized best. |

---

## 4. Verified Primary Sources
- **Official Challenge, Blog & Winners Repo**: [DrivenData #99](https://www.drivendata.org/competitions/99/biomass-estimation/) · [Winner Blog](https://drivendata.co/blog/biomass-winners) · [GitHub (`drivendataorg/the-biomassters`)](https://github.com/drivendataorg/the-biomassters)
