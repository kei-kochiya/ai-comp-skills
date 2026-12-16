# Geospatial Earth Observation, Video Copy Detection & 6-DoF Relative Pose

Strictly universal, cross-competition engineering patterns for satellite/aerial imagery, video retrieval/segment alignment, and few-category 6-DoF relative pose estimation. Competition-specific datasets and constants stay strictly in `Handbook/cv/`.

---

## 1. Geospatial & Earth Observation (EO) Playbook

### 1.1 Validation & Sensor Forensics (First 30 Minutes)
1. **Recover Spatial Group CV When CRS Metadata Is Stripped**:
   - Even when lat/lon and CRS headers are removed, satellite benchmarks often contain **repeated orbital passes of the exact same Area of Interest (AOI)** across train/val.
   - Zero-fill water/missing values in any **static topographic channel (e.g., DEM/elevation)**, embed tiles with a frozen pretrained image encoder (e.g., ResNet), cluster tiles with **cosine similarity `> 0.97`** into AOI groups, and run **`StratifiedGroupKFold`** stratified by `(QA_valid, has_target, dem_nan_frac, corrupted_frac)`.
2. **Nodata Sentinel Hygiene Before Band Ratios**:
   - Replace integer nodata sentinels (e.g., `-32768`) with **`NaN` — never `0.0` — *before* computing spectral ratios** (NDVI, NDWI, etc.); mapping sentinel values to `0` injects spurious `-1 / +1` edge spikes. After ratio computation, map `NaN / -inf → channel_min` and `+inf → channel_max` (or clip to physical sensor bounds first).
3. **Global Quantile Normalization Beats Per-Sample Normalization**:
   - Remote-sensing reflectance is physically calibrated. **Per-tile min-max/quantile normalization** amplifies blank open-water or barren-soil noise until it mimics foreground targets (often costing `~0.02–0.03` Dice). Prefer **global `q01/q99` min-max** or **global z-score** computed over valid pixels.
4. **Channel Alignment with Pretrained RGB Backbones (3 Proven Options)**:
   - *Reorder*: Place `[R, G, B]` into indices `0, 1, 2` before auxiliary IR/SAR/QA/DEM bands so modified 1st-layer stems preserve ImageNet priors.
   - *Lean 3-band false-color subset*: When fine-tuning giant/multi-scale RGB backbones, a domain-optimal 3-band triplet (e.g., `[SWIR, NIR, Green]`) can rival 20+ channel inputs at lower memory cost.
   - *Learnable `C → 3` adapter*: Prepend `2–3` lightweight `1×1` / `1D-CNN` layers projecting `C` multispectral bands into `3` channels when keeping an unmodified pretrained detector stem (e.g., Panoptic FPN).
5. **Audit Whether Handcrafted Spectral Indices Help Deep Multi-Band Models**:
   - On sparse binary tasks with weak/noisy bands (e.g., coastal canopy with `~0.7%` positive pixels), **QA/water-masked spectral indices + positive-weighted sampling** can yield strong gains (`+0.01+` Dice).
   - On dense `12–15`-band regression/parcel tasks, pretrained multi-band CNNs/Transformers frequently outperform redundant NDVI/EVI/SAR-ratio channels — always ablate raw bands vs. `raw + indices`.
   - Enforce **hard physical domain masks** in post-processing (e.g., zero aquatic predictions on `elevation >= 0.5`). Avoid feeding pixel-level GBDT predictions as extra channels into spatial CNNs (they lack neighborhood context and often hurt).

### 1.2 Multi-Temporal & Multi-Sensor Fusion (SAR + Optical Stacks)
When each chip spans `T` cloudy/partially missing acquisitions (`[B, T, C, H, W]`):
- **Shared Pretrained 2D Encoder + Masked Bottleneck Temporal Attention (Default #1)**:
  - Encode each timestep independently via a shared ImageNet-21k 2D encoder (`[B*T, C, H, W]`), aggregate at the **encoder bottleneck** (beats early pre-encoder and late post-decoder fusion!) with per-pixel attention pooling masking missing timestamps to **`-inf`**, then decode with a strong 2D decoder.
  - Apply **timestep ("month") dropout** during training (e.g., `p=0.5` per chip, dropping each timestep with `p=0.3` while guaranteeing `>= 1` valid step) to force resilience against clouds.
- **Orthogonal Ensembling Partners**:
  1. **3D Spatiotemporal Transformer (`Swin UNETR` / SwinV2)** over `[B, C, T, H, W]` projecting to 2D `[B, 1, H, W]`, paired with **weighted `MAE + SSIM`** loss to preserve canopy/parcel structure.
  2. **Cloud-Free Median Composites (`2S–6S`) → 2D `UNet++`** with **Huber loss** and **2-stage freeze-encoder + no-aug fine-tuning** for final calibration.
- **Skewed Biomass/Continuous RMSE Loss**: Prefer **outlier-masked exact RMSE** (masking extreme target outliers during training) or **Huber loss** over `log`/`sqrt` target MSE or `TweedieLoss` when evaluated on raw RMSE (back-transformation bias hurts tail stands).

```python
import torch
import torch.nn as nn


class MaskedTemporalAttentionPool(nn.Module):
    """Per-pixel temporal attention pooling at the 2D encoder bottleneck.

    Args:
        channels: Bottleneck feature dimension C.
    """

    def __init__(self, channels: int, hidden: int = 128) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor:
        """Pool [B, T, C, H, W] -> [B, C, H, W]; missing_mask is bool [B, T] (True = drop)."""
        b, t, c, h, w = x.shape
        tokens = x.permute(0, 3, 4, 1, 2)  # [B, H, W, T, C]
        logits = self.score(tokens).squeeze(-1)  # [B, H, W, T]
        logits = logits.masked_fill(missing_mask[:, None, None, :], float("-inf"))
        weights = torch.softmax(logits, dim=-1).unsqueeze(-1)
        pooled = (tokens * weights).sum(dim=-2)  # [B, H, W, C]
        return pooled.permute(0, 3, 1, 2).contiguous()
```

### 1.3 Dense Touching Polygons vs. Multi-GSD Instance Segmentation
1. **3-Class `(interior, edge, contact)` Watershed (Requires `2×–3×` Upsampling!)**:
   - Running watershed on a bare 1-class `interior` mask **drops accuracy** sharply. Predict `3` channels (`interior`, `edge`, `contact`) and extract seeds from **`interior * (1 - edge) * (1 - contact)`**.
   - **Critical resolution caveat**: At `1×` native resolution on coarse imagery, subtracting both `edge` and `contact` erodes away tiny polygon seeds; **upsample `2×–3×` first** so `contact` becomes net-positive. Checkpoint on fast mean soft Dice rather than slow exact Panoptic Quality.
2. **Match Stage-2 False-Positive Filtering Strictly to the Metric**:
   - Under **Panoptic Quality (PQ) / `F1` / exact-count metrics**: Extra false positives are directly penalized → a **Stage-2 GBDT FP polygon classifier** on morphological + multi-band + mask statistics **consistently adds `+0.004–0.01+`**.
   - Under **mAP (e.g., `mAP@0.75`)**: Predictions are continuously ranked and dropping a true positive destroys AP → **hard GBDT FP pruning hurts mAP!** Keep ultra-low confidence thresholds (`0.001–0.05`) + `soft_nms` / WBF + mask averaging.
3. **High-IoU & Multi-GSD Instance Tricks**:
   - **Mirror metric weights in the data sampler** (e.g., oversample `3×` coarse GSD and `2×` high-weight scene classes).
   - **Multi-target-setup training**: Train joint `K`-class + per-class binary specialist models and fuse with WBF + pixel mask averaging.
   - **Decoupled box-first refinement**: Fuse multi-scale detector boxes via WBF → feed into a **high-res `Mask R-CNN` RPN bypass** (`roi_output_size=28, mask_size=56`; put `DCNv2` in backbone stages `2–4` only, **not** inside the mask head) or a **fine-tuned promptable segmenter** (retry with slightly scaled box if confidence falls below threshold; avoid zero-shot on ambiguous class definitions).
   - **Scale-matched multi-window inference / SAHI**: Use **SAHI** overlapping tiles on large, dense high-res images (never on tiny `< 400 px` tiles where slicing destroys context). For multi-window inference, **drop boundary-touching partial polygons**, route each window size strictly to its matched polygon-area band before NMS, and apply **stricter confidence thresholds to tiny polygons**.

---

## 2. Video Copy Detection & Similarity-Matrix Alignment

1. **Dual-Level Frame Splitting & Edit Detection (Under Global $\mu$AP)**:
   - **Multi-frame averaged border/stack splitting**: Single-frame edge detection is too noisy to separate stacked 2-scene or 4-scene layouts. **Average Canny edge maps and pixel standard deviation across `1 fps` frames** to isolate persistent static seams and erase borders before embedding.
   - **Edit detector + *negative-bias* score normalization**: When most queries are unedited distractors, assigning a small-norm random vector alone leaves scores near **`0.0`**, **colliding with hard positive pairs**! Combine edit-probability filtering with an **explicit negative bias** in background score normalization so unedited queries rank strictly negative.
2. **Feature-Compatible Progressive Learning (FCPL) Under Fixed Embedding Dim**:
   - When an embedding-dimension cap blocks concatenating heterogeneous backbones (and PCA degrades recall), train one frozen anchor backbone with CosFace/metric loss, then train `M` diverse backbones (CNN + ViT + Swin) with $L_{\text{mtr}} + \lambda_r \| \hat{f}(x) - \hat{f}_{\text{anchor}}(x) \|_2^2$ on original samples. All `M` backbones now share one aligned hypersphere and can be **averaged directly at zero extra dimension cost**.
3. **Consistency Weighting & Temporal Concat**:
   - Divide a query's frame-descriptor matrix $X \in \mathbb{R}^{n \times d}$ by its **mean pairwise self-similarity** $\frac{1}{n^2}\sum_{i,j}(XX^\top)_{ij}$ (boosts videos containing inserted/copied clips while suppressing monotonous non-copy distractors).
   - Apply sliding-window weighted concatenation (e.g., `[0.1, 0.2, 0.4, 0.2, 0.1]`) + PCA to sharpen diagonal match trajectories.
4. **2D CNN Heatmap Regression Over `T × T` Similarity Matrix Crushes Graph/TN Search**:
   - Rather than hand-crafted Temporal Networks (TN) or raw-embedding matchers locked to one backbone, treat the `T × T` frame-to-frame cosine similarity matrix as a **model-agnostic 2D grayscale image** (training across similarity matrices from `4+` descriptor models as free augmentation!):
     1. Run a tiny **`MobileNet-v3` binary pre-filter** on the `T × T` matrix to discard `~95%` of false recalls instantly.
     2. Run a **stride-preserving 2D CNN (`HRNet` with initial conv strides set to `(1, 1)`)** to regress a clean diagonal-segment heatmap.
     3. Threshold $t$ → connected components → **RANSAC linear fit** (slope `c`) → penalize variance and abnormal playback speed: $s = \operatorname{mean}(\text{score}) - \alpha \cdot \operatorname{std}(\text{score}) - (\max(c, 1/c) - 1)/10$; ensemble across `2–3` `(t, α)` pairs.

---

## 3. Few-Category 6-DoF Relative Pose & Extreme-Scale CPU Detection

1. **Classical Keypoints → Sequence Transformer Beats End-to-End CNNs When Object Diversity Is Tiny**:
   - When only `~10–20` distinct rigid object instances/categories exist, end-to-end CNN pose regressors memorize textures and fail on unseen instances.
   - Instead, extract **lean classical keypoints (`ORB` + `AKAZE` or `SIFT`) → `BFMatcher` → `RANSAC` / `USAC-ACCURATE`** relative frame-to-frame rotations (zeroing frame `0` as origin + identity quaternion), and feed the resulting low-dimensional rotation + range sequence into a **causal sequence Transformer** (`use_cache=True`, zero future leak). Group CV strictly by **object/instance ID**.
   - **Physics-consistent translation + quaternion-delta augmentation**: Parameterize translation via rotating the initial range vector by the predicted unit quaternion plus a small residual offset. Augment sequences by decomposing into unit directions + frame-to-frame delta quaternions and shuffling step order (or reversing & cropping the first `0–50%` frames and re-zeroing the new start frame).
   - **Aggressive shrinkage of weakly-identifiable axes**: If local CV improves when predicting all `(x, y, z, q)` while unseen-object LB degrades, test zeroing/shrinking high-variance axes toward the neutral prior.
2. **CPU-Capped & Extreme-Scale Single-Object Detection**:
   - Export detectors to **OpenVINO (`~3×` faster than PyTorch on CPU)** and deploy a **confidence-gated `int8` `nano → small → medium` cascade** feeding a full-precision **expanded-crop refiner + flip TTA** (fused by `conf / (conf_1 + conf_2)`).
   - **Frame-filling object padding fix**: Single-stage detectors degrade when a close-up object fills the frame. Whenever `max(box_w / W, box_h / H) > 0.7`, **pad the image border (e.g., `~150 px`) and re-run detection**.


---

## 4. Long-Form Fine-Grained Video Action Spotting (Sub-Second Tolerances)

When spotting sparse instantaneous events inside long (`~30–60` min) videos under sub-second mAP tolerances (`0.15–0.35 s` = `~3–8` frames) with few training videos (`~8–15`):
1. **High-Res Grayscale 2.5D `{t−1, t, t+1}` + Late-Only 3D Convs with Feature Caching**:
   - **Drop RGB color** when camera lighting, turf, or team kits vary across only a handful of matches: stacking `3` consecutive **grayscale** frames `{t−1, t, t+1}` into the 3 RGB channels cancels appearance confounders, runs `3×` cheaper, and encodes instantaneous motion directly in pretrained 2D filters.
   - Maximize spatial resolution (`~1024 px`, plus `+128 px` at inference!) with **lean backbones** (`EffNetV2-B0/B1`) — larger backbones and Transformer heads (`ActionFormer`, `VideoMAE`) overfit tiny match counts and blow offline runtime caps.
   - Aggregate strided 2.5D frames (`step=3`) with **3D convolutions only in the final block/conv**, **caching per-frame 2.5D trunk features** across the sliding window.
2. **Orthogonal Partner — `TSM` + 1D U-Net (`LayerNorm`, NOT `BatchNorm`)**:
   - Insert `TemporalShift` (`n_div=8`) after each 2D block feeding a **1D U-Net with `LayerNorm`** (replacing `BatchNorm`, which collapses at small batch sizes on long `128`-frame clips!).
   - Use a **2-stage clip-length curriculum** (`32`-frame end-to-end → freeze 2D backbone → `128`-frame long-sequence fine-tuning) with **1D Gaussian soft labels**, `50/50` pos/neg sampling, and class-balanced Focal Loss. Pretrain on external sports/action/ball-heatmap datasets (`~+0.02` mAP) rather than **pseudo-labeling unlabeled clips** (which hurts at `0.15 s` tolerance!).
3. **Decoding & Inference-Budget Tricks**:
   - Replace naive `cv2.VideoCapture` + PyTorch DataLoader with a **threaded multi-core video reader**; **decode once at a single medium resolution and resize on GPU** for multi-scale models.
   - Predict overlapping `64`-frame windows keeping only the **center `48` frames** (drops edge artifacts), followed by **class-specific temporal NMS** scaled to each class's tolerance window.
   - **Alternating-frame `2`-model ensemble**: Under tight runtime caps, run Model A on even frames and Model B on odd frames to double diversity at `1×` wall-clock cost.
