# IceCube — Neutrinos in Deep Ice: 3D+T Point-Cloud & Angular Reconstruction Post-Mortem

> **Competition**: [IceCube — Neutrinos in Deep Ice](https://www.kaggle.com/competitions/icecube-neutrinos-in-deep-ice) *(Kaggle Research; Jan 19 – Apr 19, 2023)*  
> **Platform**: Kaggle *(isolated 9 h code inference cap)*  
> **Participation & Prize**: **`812` teams** (`901` submitters, `6,460` registered, `11,206` submissions) · **`$50,000`** prize pool (`$18k / $12k / $10k` + `$5k` early sharing + `5 × $1k` write-ups)  
> **Track**: Sparse 3D+Time Point Clouds, Graph-Transformer Hybrids, High-Frequency Fourier & Minkowski Attention Biases, Directional (`vMF` / Opening-Angle) Losses & Confidence-Weighted Spherical Ensembling  
> **Detector & Dataset**: South Pole IceCube array (`5,160` DOMs across `86` strings, `1450–2450 m` depth, dust layer at `~2000 m`). **`138M`** simulated neutrino events (`100 GeV – 100 PeV`): **`137M` train** *(grouped into `660` batches of `200,000` events)* + **`1M` scoring test** *(split roughly evenly between Public & Private LB → `≥ 31 Hz` min throughput inside `9 h`)*. Each event is a variable-length pulse sequence `[n_pulses, 6]`: `(x, y, z, t, charge, auxiliary)` where `auxiliary=0` is high-local-coincidence (**HLC**) and `1` is likely noise. Median `62` pulses, mean `163.4` (`<2%` exceed `800`).  
> **Evaluation Metric**: **Mean Angular Error** ↓ *(mean opening angle $\Psi$ in radians between predicted and true 3D unit vectors; random guess $\approx \pi/2 \approx 1.571$)*.

---

## 1. Official Top-3 Leaderboard & Baseline (`arXiv:2307.15289` & `2310.15674`)

| Rank | Members *(Team)* | Public MAE | Private MAE ↓ | Max Train / Infer Len | Core Paradigm | Primary Code |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| 🥇 **1st** | **Takuya Ito** | *~2nd Pub* | **`0.960`** | `200–500` / `6,000` | `6×` serial **`EdgeConv + Transformer`** (`≤6M` params, static 3D/4D `k`NN) + **`-θ + vMF`** loss + 3-layer MLP stacker | *not stated in paper* |
| 🥈 **2nd** | **Habib Bukhari & Maxim V. Shugaev** | **`0.9594`** | `0.9602` | `192` / `768` | Pure/hybrid **Transformer (`7.6M–116.5M`) + `×4096` Fourier + Minkowski $ds^2$ bias** + `vMF → θ+0.05·vMF` + `κ`-weighted 3D avg | [GitHub (`DrHB`)](https://github.com/DrHB/icecube-2nd-place) |
| 🥉 **3rd** | **Dipam Chakraborty** | *not stated* | *on par w/ #1–#2* | `256→3,072` / `3,072` | **`minGPT` (`15L/18L`, `72M`)** + `128×128` Gaussian-smoothed bin cls → frozen-backbone `vMF` reg → **HGBC selector** | [GitHub (`dipamc`)](https://github.com/dipamc/kaggle-icecube-neutrinos) · [Kaggle](https://www.kaggle.com/code/dipamc77/3rd-place-attention-xgboost-ensembler) |
| — | `DynEdge` / `GraphNeT` *(baseline)* | — | `~0.985` *(`~1.018` on `7.8%`)* | full | Dynamic latent `k`NN `EdgeConv` (`1.4M`) + 3D `vMF` loss | — |

*(Note: 1st and 2nd swapped between Public and Private by `~0.0002` rad! Independent `~1M`-event physics benchmarks showed **#3 achieved `<5°` cascade mode** at `>10 TeV`, best overall, while **#2 achieved `~0.4°` track mode** above `5 TeV`.)*

---

## 2. Core Winning Breakthroughs

### 2.1 High-Frequency Fourier Encoding & Minkowski Space-Time Bias (`#2`, `0.9602` Priv)
- **Why standard Transformers fail on raw coordinates**: Multiplying normalized inputs by **`4096`** for `(x, y, z, t)` *(achieving `1.2 ns` time resolution)* and **`1024`** for charge before sinusoidal Fourier encoding (`auxiliary` → learnable embedding) produced a massive **`−0.0196` CV512 drop** on `T d32` (**`0.9900 → 0.9704`**, Private `0.9871 → 0.9698`)!
- **Relativistic Minkowski Relative Attention Bias**: Computed pairwise causal line element $ds^2 = c^2 dt^2 - dx^2 - dy^2 - dz^2$, signed-root $ds = \operatorname{sign}(ds^2)\sqrt{|ds^2|}$ clipped to `(-4, 4)`, divided by `1024`, Fourier-encoded, and injected as relative attention bias in the **first `4` of `16` Transformer blocks** (`cls` token inserted after block 4; optional 4-block `DynEdge` with `ReLU → GELU` concatenated at input).
- **Clean scaling ablation (`arXiv:2310.15674` Table 4, `CV512 / Public / Private`)**:

| Model Variant | Params | CV512 | Public | Private ↓ |
| :--- | :---: | :---: | :---: | :---: |
| `T d32` *(no Fourier encoding)* | `7.57M` | `0.9900` | `0.9883` | `0.9871` |
| `T d32` *(with Fourier + Minkowski)* | `7.57M` | `0.9704` | `0.9693` | `0.9698` |
| `S d32` | `29.3M` | `0.9671` | — | — |
| `B d32` | `115.6M` | `0.9642` | `0.9623` | `0.9632` |
| `*B+DynEdge d32` *(larger batch, `2× A6000`)* | `116.5M` | `0.9633` | `0.9609` | `0.9621` |
| **5-Model Confidence-Weighted Ensemble** | — | **`0.9610`** | **`0.9594`** | **`0.9602`** |

### 2.2 Static Input-Space `EdgeConv + Transformer` & `x_j` Injection (`#1`, `0.960` Priv)
- With **only `≤ 6M` parameters** (`19×` smaller than #2!), Takuya Ito beat `116M` Transformers by stacking `3–4` serial **`(EdgeConv + Transformer)`** blocks (`d=256, 8` heads), followed by MLP + global max pooling + global `node homophily ratio` of `(x, y, z, t)`.
- **Two surgical `EdgeConv` upgrades**:
  1. **Static `k=6` input-feature edges** in `(x, y, z)` or `(x, y, z, t)` computed *once* instead of non-differentiable per-layer dynamic latent `k`NN.
  2. **Explicit neighbor state $x_j$**: $x'_i = \sum_{j \in \mathcal{N}(i)} h(x_i, x_j - x_i, x_j)$ because **absolute** charge and `auxiliary` flag values carry physical meaning lost by relative differences alone.
- **Hidden-state MLP stacking**: Stacked `6` variants (`M1–M6`, best single Priv `0.963`) via a **3-layer MLP (`d=512`)** consuming `(x, y, z, κ)` from both heads **plus the 256-d penultimate hidden vector** (`264 × 6` features) → **`0.963 → 0.960` Priv (`−0.003`)**.

### 2.3 Directional Loss Alignment & Confidence-Preserving Ensembling (`#1`, `#2`)
- **Pure 3D von Mises-Fisher (`vMF`)** loss ($-\kappa \cos\Delta\theta + \ln C_3(\kappa)$) converges smoothly and calibrates uncertainty $\kappa$, **but is misaligned with unweighted opening-angle MAE ($\theta$)**!
  - **#1 joint loss**: Minimizing $\theta$ directly alongside `vMF` ($\theta - \kappa\cos\theta + \ln C_3(\kappa)$) improved opening angle by **`−0.005`** over `vMF` alone! *(Paper writes sign convention $-\theta - \kappa\cos\theta + \ln C_3(\kappa)$ with dual heads.)*
  - **#2 two-stage loss**: Train `2–3` epochs on pure `vMF`, then fine-tune on **`opening_angle + 0.05 · vMF`** — retaining the tiny `0.05` `vMF` term **purely to preserve predicted vector norm $\|\hat{v}\| = \kappa$**! At inference, simple **weighted averaging of unnormalized 3D predicted vectors** $\sum_m w_m \hat{v}_m$ automatically weights each model by its calibrated per-event confidence (no separate stacker needed!).

### 2.4 Gaussian-Smoothed Spherical Binning + Dual-Head GBDT Selector (`#3`)
- To avoid direct `vMF` instability on a `72M` `minGPT` backbone (`FlashAttention v1`), #3 trained **Stage 1** on **128 uniform azimuth bins** (wrap-around) + **128 cosine-uniform zenith bins** (`+14` padding) with **1D Gaussian-smoothed CE (`len=15, σ=3`)** at seq len `256` (`4` ep) → fine-tuned `1` ep on `20` batches at **seq len `3,072`**.
- **Stage 2**: Froze the `minGPT` backbone and trained a `vMF` regression head on cached hidden states + classification logits (`782` dims).
- **Stage 3**: Trained **`HistGradientBoostingClassifier` (HGBC)** selectors — first to pick classification vs. regression per event, second to pick among `3` model copies. SHAP showed only `κ`, first-pulse absolute time, and inter-model disagreement mattered.

### 2.5 Unanimous Scale Engineering (`137M` Variable-Length Events)
- **HLC-first tiered pulse sub-selection (`#2`, `#3`)**: Always retain `auxiliary=0` (HLC) pulses first; backfill `auxiliary=1` noise pulses only if `n_HLC < max_len`.
- **Train short, infer long**: `#1` trained at `200–500` and inferred at **`6,000`**; `#2` trained at `192` and inferred at **`768`**; `#3` trained `256 → 3,072`.
- **Sequence bucketing + FP16**: `#1` split batches at 8:2 length threshold (**`~1/3` VRAM, `>3×` faster**); `#2` bucketed to multiples of `16` + chunk caching + **SWA** from epoch 2 (`bs=4,096`).

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Removing high-frequency Fourier encoding** (#2) | **`0.9704 → 0.9900` CV512 (`+0.0196` worse!)** | Standard MLPs/Transformers suffer spectral bias and cannot resolve `1.2 ns` Cherenkov photon-arrival timing from raw floats. |
| **Per-layer dynamic `k`NN edge recomputation** (#1) | Replaced by static input-space `k`NN | Non-differentiable graph topology updates and heavy compute overhead vs. static physical 3D/4D neighbors. |
| **Direct full-backbone `vMF` training on `minGPT`** (#3) | Unstable training | Required either `vMF` warmup + SWA + `BatchNorm`/Fourier scaling (#2) or smoothed-bin classification → frozen-backbone `vMF` (#3). |
| **Adding ice optical properties (scattering/absorption) & PMT QE** (#2, #3) | No noticeable improvement (#2) / tiny benefit (#3) | Deep networks already infer depth-dependent dust-layer scattering implicitly from `(x, y, z, t)` distributions. |
| **2nd-level NN stacking over `κ`-weighted vector avg** (#2) | No improvement over weighted 3D vector sum | Retaining `0.05 · vMF` already calibrated per-event vector lengths cleanly across the 5 models. |
| **Pulse sub-sampling by charge/time instead of HLC-first** (#2) | Worse than HLC-first | Non-HLC (`auxiliary=1`) pulses are dominated by random dark noise; dropping HLC kills causal track geometry. |
| **Scaling beyond `115.6M` (`B` model)** (#2) | Onset of overfitting | Even with `137M` events, `B` models with `192`-pulse views began fitting simulation specifics. |

---

## 4. Verified Primary Sources
- **Overview Paper**: Eller (IceCube Collaboration), *Public Kaggle Competition "IceCube -- Neutrinos in Deep Ice"* ([arXiv:2307.15289](https://arxiv.org/abs/2307.15289))
- **Top-3 Solutions Paper**: Bukhari et al., *IceCube -- Neutrinos in Deep Ice: The Top 3 Solutions from the Public Kaggle Competition* ([arXiv:2310.15674](https://arxiv.org/abs/2310.15674))
- **2nd Place Code**: [GitHub (`DrHB/icecube-2nd-place`)](https://github.com/DrHB/icecube-2nd-place)
- **3rd Place Code**: [GitHub (`dipamc/kaggle-icecube-neutrinos`)](https://github.com/dipamc/kaggle-icecube-neutrinos) · [Kaggle Ensembler](https://www.kaggle.com/code/dipamc77/3rd-place-attention-xgboost-ensembler)
