# DrivenData — Kelp Wanted: Landsat Multi-Spectral Segmentation Post-Mortem

> **Competition**: [Kelp Wanted: Segmenting Kelp Forests](https://www.drivendata.org/competitions/255/kelp-forest-segmentation/) *(DrivenData; completed Feb 2024)*  
> **Platform**: DrivenData  
> **Participation & Prize**: **`671` joined** · **`$15,000`** prize pool  
> **Track**: Geospatial Semantic Segmentation, Stripped-CRS AOI Deduplication CV, Nodata Sentinel Forensics & Spectral-Index Feature Engineering  
> **Dataset**: `350 × 350` Landsat **7-band** GeoTIFF tiles around the Falkland Islands: `[SWIR1, NIR, RED, GREEN, BLUE, Cloud/QA, Elevation/DEM]`. Labels from *Floating Forests* citizen scientists (extreme sparsity: **`~0.67%`** positive kelp pixels; `>2,000` training tiles have `0` kelp pixels; `3,313` unique AOI groups).  
> **Evaluation Metric**: **Dice coefficient** ↑.

---

## 1. Official Final Leaderboard (`drivendataorg/kelp-wanted`)

| Rank | Team / Winner | Public Dice | Private Dice ↑ | Core Pipeline |
| :---: | :--- | :---: | :---: | :--- |
| 🥇 **1st** | **`Team Epoch IV`** | `0.7237` | **`0.7332`** | Raw-logit weighted avg (`3`-model beat `12`-model on Priv!): `VGG-UNet` + `SwinUNetR` + `ConvNeXt` + `8×` TTA |
| 🥈 **2nd** | **`xultaeculcis`** | `0.7210` | `0.7318` | `10`-fold `UNet + tu-efficientnet_b5` (`352×352` pad), **DEM-cosine AOI CV**, `17` indices, weighted sampler, **no TTA** |
| 🥉 **3rd** | **`ouranos`** | **`0.7247`** | `0.7296` | `9×` multi-scale (`512–1024px`) `UNet (MiT-B1..B4)` + `UperNet (ConvNeXt-T/B)` on **3 bands `[SWIR, NIR, G]`** + DEM sea mask |
| *(MATLAB)* | `Team KELPAZKA` | `0.7044` | `0.7176` | Top MATLAB bonus prize |

---

## 2. Critical Geospatial Forensics

1. **Recovering Spatial Group CV when CRS Metadata is Stripped (`+0.0079` LB, #2!)**: Organizers stripped CRS/lat-lon metadata, yet the dataset contained **repeated orbital passes of the exact same coastal Areas of Interest (AOIs)**. `xultaeculcis` zero-filled missing water pixels in the **static DEM (elevation) layer**, embedded DEMs with a pretrained ResNet, and clustered tiles with **cosine similarity `> 0.97`** into **`3,313` unique AOI groups** → **10-fold Stratified Group CV** stratified on `(qa_ok, has_kelp, dem_has_nans, high_corrupted_pixels_pct)`. Fixing that leakage immediately jumped Public LB **`0.6569 → 0.6648` (`+0.0079`)**!
2. **Nodata Sentinel `-32768` Must Become `NaN` *Before* Spectral Indices (`+0.0021` LB, #2)**: Landsat encodes missing pixels as **`-32768`**. Replacing `-32768` with **`torch.nan`** instead of `0.0` *before* computing ratios like NDVI/NDWI (then mapping post-index `nan/-inf → channel_min`, `+inf → channel_max`) avoided corrupted `-1/+1` ratio spikes and lifted Public LB **`0.7062 → 0.7083`**.
3. **Band Reordering & Global vs. Per-Sample Normalization (#2)**:
   - Reordering channels to **`[R, G, B, SWIR, NIR, QA, DEM]`** aligned the first 3 input channels with ImageNet RGB weights (`val/dice` **`0.760 → 0.762`**).
   - **Global `q01/q99` quantile min-max** (`0.83413`) and global `z-score` (`0.83417`) **crushed per-sample quantile (`0.80623`) and per-sample min-max (`0.80189`)** by **`~0.028` Dice** — because per-tile normalization amplifies blank open-ocean noise to look like kelp!
4. **Citizen-Scientist Label Noise & DEM-Spectral Misalignment**: Waves were sometimes mislabeled as kelp, some masks were spatially offset, and DEM exhibited subtle misalignment with spectral bands.
5. **Physical Land-Sea Mask (#3)**: Kelp only grows in water — multiplying predictions by `(ALTIMETRY < 0.5)` cleanly pruned false positives on land (also used by #2 to mask spectral indices on land via `DEMWM`).

---

## 3. Cleanest Verified Ablation Ladder (`xultaeculcis`, #2)

*(From `2nd-place/docs/technical-report.md`; `350×350` zero-padded to `352×352`, `AdamW lr=3e-4, wd=1e-4, OneCycleLR, bs=32`)*

| Cumulative Step | Public Dice | $\Delta$ LB |
| :--- | :---: | :---: |
| Baseline `UNet + ResNet-50` (10-fold stratified, CE loss, z-score, `10` ep) | `0.6569` | — |
| `+ DEM-ResNet AOI grouping (cosine > 0.97)` | `0.6648` | **`+0.0079`** |
| **`+ Dice loss` instead of Cross-Entropy** | `0.6824` | **`+0.0176`** |
| **`+ Weighted sampler`** (`has_kelp=3.0, qa_corrupted=-1.0, dem_zero=-1.0`) | `0.6940` | **`+0.0116`** |
| **`+ 17 spectral indices + DEM water mask`** (`-32768 → NaN` first) | `0.7083` | **`+0.0143`** |
| `+ EfficientNet-B5` replacing `ResNet-50` | `0.7101` | `+0.0018` |
| `+ Threshold opt (0.45–0.48) + bf16-mixed inference` | `0.7132` | `+0.0031` |
| `+ 10-fold ensemble` | `0.7169` | `+0.0037` |
| **`+ 50 epochs + weighted avg + soft labels`** *(Priv **`0.7318`**)* | **`0.7210`** | **`+0.0041`** |

- **Best single-fold encoders (split 6 `val/dice`, #2)**: `tu-efficientnet_b5` (`0.85854`), `tu-seresnext101_32x4d` (`0.85807`), `tu-resnest50d_4s2x40d` (`0.85787`), `tu-rexnetr_300` (`0.85749`). Note: both `10`-fold Dice (thr `0.48`) and `10`-fold Jaccard (thr `0.45`) submissions hit **`0.7318`** Private; single best Fold #7 hit **`0.7264`** Private!
- **#1 (`Team Epoch IV`) nuance**: Blended **raw logits** across `VGG-UNet + SwinUNetR + ConvNeXt` with `FocalDiceBoundary` (`~1.8×` slower than Dice for minor gain), `RandomMosaic (p=0.2)` / `RandomCutMixV2 (p=0.2)`, `8×` D4 TTA, and post-blend thresholding. Crucially, their **smaller `3`-model ensemble (`0.7332`) beat their `12`-model Public-LB-best ensemble on Private LB!**
- **#3 (`ouranos`) nuance**: Proved a lean **3-channel false-color subset `[SWIR, NIR, Green]`** (matching pretrained 3-channel backbones cleanly!) across multi-scale `512–1024px` `MiT` + `ConvNeXt` + `ALTIMETRY < 0.5` mask can match `24`-channel ensembles (`0.7296` vs. `0.7318`).

---

## 4. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Pixel-level XGBoost classifier & GBDT features fed into CNN** (#1, #2) | Solo XGBoost: **`0.5125`** Pub LB (#2). **Removing** XGBoost input channel *improved* #1's models: `~0.7126 → ~0.7143` and `~0.7060 → ~0.7133`! | Pixel-wise trees lack spatial context to distinguish kelp from waves/shoreline and inject overfit/noisy channels into CNNs. |
| **Per-sample normalization** (#2) | **`0.8019–0.8062`** vs. **`0.8341`** global `q01/q99` | Breaks absolute physical reflectance scale across empty-ocean vs. kelp/land tiles. |
| **SAHI tiled slicing (`128×128 → 320×320`)** (#2) | **`0.6848`** Pub LB *(vs. `0.7083`)* | `350×350` tiles are already small; slicing strips coastal/open-water context. |
| **SWA (Stochastic Weight Averaging)** (#2) | `0.7285` Priv vs. **`0.7318`** best-checkpoint ensemble | Blurs sharp sparse-kelp decision boundaries under Dice loss. |
| **TTA (mixed!)** (#2 vs. #1/#3) | **Hurt #2 Pub LB** (`0.7083 → 0.7073` mean) despite helping local val (`0.8534 → 0.8549`); helped #1/#3 | Subtle directional/DEM misalignment or threshold sensitivity; always validate TTA with recalibrated threshold. |
| **`maxvit` & `hrnet` encoders** (#3) | Improved local val, **failed on Pub & Priv LB** | Overfit local AOIs/label noise compared to `MiT` and `ConvNeXt`. |
| **CE / Tversky / Focal / Lovász / Hausdorff** (#2) & **scratch training** | Underperformed Dice/Jaccard; scratch `0.736` vs. `0.760` pretrained | Direct Dice/Jaccard aligns with the exact sparse-pixel Dice metric; ImageNet priors transfer strongly even to multispectral bands. |
| **Grad accum (`bs=8 × 4` vs. `32`), `scse`, `ResUnet++`, `FCN`** (#2) | Worse LB / `NaN` / collapse | `BatchNorm` statistics and sharp optimization degraded at tiny micro-batch `8`. |

---

## 5. Verified Primary Sources
- **Official Challenge & Winners Repo**: [DrivenData #255](https://www.drivendata.org/competitions/255/kelp-forest-segmentation/) · [GitHub (`drivendataorg/kelp-wanted`)](https://github.com/drivendataorg/kelp-wanted) *(1st–3rd place code, winner docs, and 2nd place `docs/technical-report.md`)*
