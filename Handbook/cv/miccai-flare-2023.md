# MICCAI FLARE 2023: Fast & Low-Resource Partial-Label 3D CT Pan-Cancer Segmentation Post-Mortem

> **Competition**: [FLARE 2023 — Fast, Low-resource, and Accurate oRgan and Pan-cancer sEgmentation in Abdomen CT](https://codalab.lisn.upsaclay.fr/competitions/12239) *(CodaLab; MICCAI 2023; launched Apr 1, 2023; final Docker deadline Aug 25, 2023; results announced Oct 8, 2023)*  
> **Platform**: CodaLab / MICCAI Workshop  
> **Participation**: `292` participants · `47` teams · `37` successful test Docker submissions (`4` failed, `6` did not submit)  
> **Track**: 3D Volumetric Medical Segmentation, Partially-Labeled & Semi-Supervised Learning, Strict Runtime/VRAM-Capped Docker Serving  
> **Targets**: `13` abdominal organs *(large solid: liver, kidneys, spleen, pancreas, stomach; small: gallbladder, adrenal glands; tubular: esophagus, aorta, IVC, duodenum)* + `1` unified **pan-cancer lesion** class across `>40` (`50` in intro) multi-center CT cohorts (GE, Philips, Siemens, Toshiba; plain/artery/portal/delay phases; NIfTI `RAS`, raw HU preserved).  
> **Dataset**: `4,000` training CT scans (**`2,200` partially labeled + `1,800` unlabeled**), `100` fully labeled tuning scans (public LB), and `400` fully labeled hidden test scans *(from unseen Asian medical centers, shifting from predominantly North American/European training/tuning centers; paper cites `4,650` scans total with the remaining `150` detailed in Supplementary Tables outside the arXiv main text)*.  
> **Evaluation Metric & Hardware Contract**: Evaluated on **1× NVIDIA Quadro RTX 5000 (`16 GB`)**, Intel Xeon W-2133 (`12` cores, `3.60 GHz`), `32 GB` RAM, `500 GB` HDD (single final Docker container). **Rank-then-aggregate** over **`6` per-case metrics × `400` test cases = `2,400` rankings** (final rank = mean rank):
> 1. Organ mean **DSC** (`13` organs) & Organ mean **NSD**
> 2. Lesion **DSC** & Lesion **NSD**
> 3. **Runtime** (tolerance: **`15 s/case`**)
> 4. **AUC GPU** (GPU memory-time area sampled every `0.1 s`; tolerance: **`4 GB`**)

---

## 1. Official Final Top-5 Summary (`arXiv:2408.12534`, $N = 400$ Unseen-Continent Test Set)

*(Exact per-rank values for every cell reside in Supplementary Table 6 outside the arXiv main text; only figures explicitly printed in the main paper are tabulated below.)*

| Rank | Team | Organ DSC | Lesion DSC | Lesion NSD | Runtime (`s/case`) | GPU Memory | Core Architecture / Paradigm |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 🥇 **1st** | **`aladdin5` (T1)** | **`92.31% ± 3.3%`** | **`64.9% ± 27.4%`** *(med `75.9%`, IQR `49.8–86.2%`)* | med `<60%` | **`8.58 ± 1.92 s`** | **`3,561.6 MB`** *(perfect GPU metric)* | 2-stage cascaded `nnU-Net` (ROI → decoupled organ & tumor `nnU-Net`s at distinct spacings) |
| 🥈 **2nd** | **`citi` (T2)** | Highest of Top 5 *(exact in supp.)* | med `>70%` | med `<60%` | *not stated* | `<4 GB` *(perfect GPU metric)* | Partially-supervised `nnU-Net` (`max-pool` unlabeled channels → background) + Context-aware CutMix |
| 🥉 **3rd** | **`blackbean` (T3)** | *not stated* | med `>70%` | med `<60%` | *not stated* | *not stated* | Large-to-small `STU-Net-L → STU-Net-B` multi-stage pseudo-label distillation |
| **4th** | **`hmi306` (T4)** | *not stated* | med sens. `20.0%` | med `<60%` | Fastest of Top 5 *(exact in supp.)* | *not stated* | Stage-1 `PHTrans` ROI → Stage-2 `PHTrans` (organs) + Mean Teacher lightweight `ResU-Net` (tumors) |
| **5th** | **`hanglok` (T5)** | *not stated* | *not stated* | med `<60%` | *not stated* | *not stated* | Stage-1 CNN+SegFormer ROI → Stage-2 `MetaFormer + UNETR` (multi-scale DW/group convs) |

**Per-organ Top-5 range** *(DSC, unless noted)*: Large solid organs (liver, kidneys, spleen) exceeded **`>95%`** DSC & NSD for all Top 5; stomach **`93.4%–94.9%`**; aorta/IVC **`90.6%–98.0%`**; pancreas **`88.9%–91.3%`**; esophagus **`87.8%–91.6%`**; duodenum **`86.1%–90.8%`**; gallbladder **`83.5%–86.9%`**; adrenal glands **`79.0%–89.5%`**. Bootstrap stability (`b = 1,000`) confirmed Kendall's $\tau$ clustered tightly near `1.0`.

---

## 2. Dataset & Efficiency Forensics

1. **Extreme partial-label + unlabeled ratio (`55%` partial / `45%` unlabeled)**: Only a small subset of training scans carried complete annotations *(T3's workflow cites `250` complete-organ and `1,497` tumor-annotated cases inside the `2,200` partially labeled pool)*, while `1,800` scans had **zero** labels. Treating unlabeled classes as background during standard CE/Dice severely corrupts gradients.
2. **Cross-continent domain shift**: Training/tuning came largely from North America and Europe, whereas the `400` hidden test cases came from **unseen Asian medical centers** across `4` CT contrast phases and `4` scanner vendors.
3. **Joint accuracy × efficiency ranking kills unilateral specialists**: Because `2` of the `6` ranked per-case metrics measure speed (`<= 15 s`) and VRAM-time AUC (`<= 4 GB`), heavy sliding-window ensembles collapse on rank-aggregation, while tiny `<1.5 GB` networks lose `4/6` accuracy ranks.
4. **Cross-team consensus across all `37` valid submissions**:
   - **`100%`** used 3D networks; **`60%`** used U-Net as the primary backbone.
   - **`87%`** trained with **Dice + Cross-Entropy** compound loss *(paper also recommends Dice + weighted Focal for small organs/tumors)*.
   - **Optimizer split**: SGD dominated CNN/U-Net models; Adam/AdamW dominated Transformer hybrids.

---

## 3. Core Winning Breakthroughs

### 3.1 Decoupled Coarse-to-Fine Cascades (`T1`, `T4`, `T5`)
- **`T1` (`aladdin5`, #1)**: Generated initial organ pseudo-labels on unlabeled scans using the FLARE 2022 best-accuracy model, trained a lightweight low-res 3D `nnU-Net` for **binary abdominal ROI cropping**, then trained **two separate high-res `nnU-Net`s with distinct target voxel spacings** for **organs** vs. **tumors** (fine-tuned on organ-centered and tumor-centered patches). Decoupling prevents small, noisy pan-cancer gradients from distorting organ features and lets each head use its optimal isotropic/anisotropic spacing.
- **`T4` (`hmi306`, #4, fastest in Top 5)**: Used `PHTrans` (CNN + Swin hybrid) for Stage-1 ROI and Stage-2 organs, paired with a **Mean Teacher** (EMA teacher → student) lightweight **whole-volume `ResU-Net`** for tumors, eliminating costly sliding-window overlap on the lesion branch.

### 3.2 Exact Partial-Label Loss & Homogeneous Batching (`T2`)
- **`T2` (`citi`, #2, highest organ DSC in Top 5)**: Instead of naively zero-masking or discarding incomplete scans, `citi` **grouped training scans by their annotated class set** and sampled homogeneous batches proportionally. During loss calculation, all **unlabeled foreground output logits/channels** were merged into the **background channel via max-pooling**, so the model was never penalized for correctly predicting an unannotated organ!
- **Uncertainty-filtered PL + Context-Aware CutMix**: Filtered pseudo-labels by uncertainty and removed tiny isolated connected components. To fight tumor sparsity on organ-only scans, pasted tumor regions **together with their surrounding anatomical context** into tumor-unlabeled scans.

### 3.3 Large-to-Small Multi-Stage Self-Training Distillation (`T3`)
- **`T3` (`blackbean`, #3)**: Trained heavy **`STU-Net-L`** on `250` complete-organ scans → pseudo-labeled organs onto `1,497` tumor-annotated scans → trained a second **`STU-Net-L`** on those `1,497` fully merged organ+tumor scans → pseudo-labeled both organs and tumors across all remaining scans → **distilled into a compact `STU-Net-B`** trained on the full pool. To hit the speed/VRAM envelope, `T3` used a **larger target spacing and skipped Stage-1 cropping** entirely.

### 3.4 Systems-Level Docker Inference Acceleration (`T1`, `T3`)
- Standard `nnU-Net` CPU resampling (`scipy.ndimage` / SimpleITK) often dominates wall-clock time on 3D CT. Both **`T1`** (`8.58 s/case`, `3.56 GB`) and **`T3`** achieved sub-10s inference via:
  1. **GPU-based prediction interpolation / resampling** (mapping low-res logit/probability tensors back to native CT grid directly on GPU instead of CPU).
  2. **Multithreaded I/O & preprocessing overlap** (`T1`): simultaneously loading model checkpoints / preprocessing subsequent scans while the GPU runs inference.
  3. **Largest-connected-component (LCC) retention** for single-instance abdominal organs and multi-scale depthwise/group-wise convolution replacements for self-attention (`T5`).

---

## 4. Empirical Negative Results & Failure Modes

| Tested Hypothesis / Pattern | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Iterative pseudo-labeling for lesions (vs. organs)** | Organ PL consistently boosted DSC; **lesion PL was inaccurate and caused negative effects** during iterative self-training | Heterogeneous pan-cancer appearance yields high-variance noisy lesion masks; self-training amplifies false positives/negatives instead of fixing them. |
| **Optimizing a single metric axis in rank-aggregation** | `T25` & `T30` hit `~1,500 MB` VRAM with poor accuracy; `T24` got competitive DSC but took **`99 s/case`** (vs. `15 s` tolerance) | Rank-then-aggregation gives equal weight to speed and VRAM; leaving `10×` runtime overhead on the table cannot be recovered by tiny DSC gains. |
| **Small & heterogeneous pan-cancer lesions** | DSC dispersed from `~0%` to `~80%+` for small volumes (`< ~100`); `T1` completely missed some small pancreas/colorectal lesions; median lesion NSD **`<60%`** across all Top 5 | Strong class imbalance and conservative precision-biased predictions (`T4` median sensitivity **`20.0%`**, IQR `0–50.0%`; `T1` best median instance F1 **`40.0%`**); small lesions are systematically underestimated in volume. |

---

## 5. Verified Primary Sources
- **Overview Paper**: Ma et al., *Automatic Organ and Pan-cancer Segmentation in Abdomen CT: the FLARE 2023 Challenge* ([arXiv:2408.12534](https://arxiv.org/abs/2408.12534))
- **Official Challenge Page**: [CodaLab #12239](https://codalab.lisn.upsaclay.fr/competitions/12239)
