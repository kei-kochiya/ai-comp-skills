# LEAP — Atmospheric Physics using AI (ClimSim): 1D Vertical-Column Emulation & Online Stability Post-Mortem

> **Competition**: [LEAP — Atmospheric Physics using AI (ClimSim)](https://www.kaggle.com/competitions/leap-atmospheric-physics-ai-climsim) *(Kaggle Research; Apr 19 – Jul 16, 2024; final deadline Jul 15, 2024 UTC)*  
> **Platform**: Kaggle  
> **Participation & Prize**: **`693` teams** (`5,177` entrants, `877` participants, `11,059` submissions) · **`$50,000`** prize pool  
> **Track**: Scientific 1D Vertical-Column Sequence Emulation (`60` atmospheric levels), Hybrid `Squeezeformer`/RNN/CNN-1D, Confidence & Vertical-Difference Losses, Multi-Resolution Mixing & Offline-vs.-Online Coupled Simulation Stability  
> **Simulator & Dataset**: E3SM-MMF (`ne4pg2` cubed-sphere grid, `384` columns, **`60` vertical levels** up to `65 km`, `20`-min = `1,200 s` timestep; embedded 2D CRMs with `64` columns at `2 km` spacing). Predict vertical heating/moisture/momentum tendencies (`dT/dt`, `dqv/dt`, `dqn/dt`, `du/dt`, `dv/dt`) + `8` scalar radiative/precipitation fluxes from `60`-level atmospheric profiles + `17` surface/orbital scalars.  
> - *Low-res 10-yr ClimSim split*: `69.78M` train (`235.2 GB`), `1.56M` val, `1.68M` offline test.  
> - *High-res scale (1st place)*: `44` notebooks × `10.8M` columns = **`~475.2M` samples (`~2.6 TB`)** downloaded from Hugging Face.  
> **Evaluation Metric**: **Averaged $R^2$** ↑ across all scored target variables and vertical levels *(top `15` stratospheric levels of `dqv/dt, dqn/dt, du/dt, dv/dt` pruned/zeroed in the unified follow-up study)*.

---

## 1. Top-5 Winning Architectures (`arXiv:2511.20963v4` & 1st-Place Repo)

*(The peer-reviewed JAMES overview paper isolates the Top-5 architectures and reports full 90-model controlled offline/online stability benchmarks; Private LB top-3 scores are verified directly from Kaggle's finalized leaderboard, and #1 Public LB comes from `shlomoron/LEAP-solution`.)*

| Rank | Winner *(Paper Architecture)* | Public $R^2$ | Private $R^2$ ↑ | Core 1D Vertical-Column Architecture |
| :---: | :--- | :---: | :---: | :--- |
| 🥇 **1st** | **`greySnow (no leaky)`** *(Shlomo Ron / `shlomoron`, `+2`)* | **`0.79410`** | **`0.79123`** | **13× `12`-layer `Squeezeformer`** (no dropout, wide Swish→SwiGLU head, MAE + **Confidence Loss**, `0.35` LR + `0.65` LR+HR) |
| 🥈 **2nd** | **`Z Lab`** *(`+2`; Pure ResLSTM in paper)* | *not stated* | **`0.78856`** | `10` residual **BiLSTM** blocks + LayerNorm + GELU on weighted sum of current/previous layer |
| 🥉 **3rd** | **`Capaomat (w/o leak)`** *(`+5`; Pao Model in paper)* | *not stated* | **`0.78792`** | `160`-d vertical + pos-emb concat w/ scalar MLP → residual `ConvTransformerStack` → **2-layer BiLSTM** → split MLPs |
| **4th** | *1D ConvNeXt* | *not stated* | *not stated* | `4` alternating `ConvNorm` + large-kernel depthwise 1D `ConvNeXt` stages (**`BatchNorm`**, not `LayerNorm`!) |
| **5th** | *Encoder-Decoder LSTM* | *not stated* | *not stated* | Encoder-decoder MLP mixes vars×levels appended as extra inputs → **BiLSTM → smaller BiGRU** → MLP |

*(Every single Top-5 solution treated the `60` altitude levels as a **1D sequence** using CNN/RNN/Transformer hybrids rather than flat tabular MLPs or GBDTs!)*

---

## 2. Core Winning Breakthroughs

### 2.1 `Squeezeformer` + Confidence Loss + Multi-Resolution Mixing (`shlomoron`, #1, `0.79123` Priv)
- **Architecture**: **`12`-layer `Squeezeformer`** (`Conv1DBlockSqueezeformer` with GLUs, depthwise convs, efficient channel attention + multi-head self-attention), **zero dropout**, hidden dims `256 / 384 / 512`, and a **wide prediction head (`1024 / 2048`)** combining `Swish → SwiGLU`. Trained `12–48 h` on TPU with `AdamW` (half-cosine decay, max `lr=1e-3`, `wd = 4 · lr`); inferred on P100.
- **Confidence Loss (predicting own per-target error!)**:
  $$L_{\text{conf}} = L_{\text{pred}}(\hat{y}, y) + L_{\text{loss}}\!\big(\hat{L}_{\text{pred}},\, \operatorname{sg}(L_{\text{pred}})\big)$$
  A parallel confidence head mirrors the final layer and predicts the model's own per-target loss (MAE in #1; Huber 50/50 in the controlled paper).
  - *Single-model ablation (`shlomoron` LR+HR, `5` ep, no spacetime)*: With confidence head = **`0.79159` Pub / `0.78869` Priv** → **without confidence head = `0.78945` Pub / `0.78631` Priv (`−0.00238` Priv!)**.
- **2nd-place Vertical-Difference Loss**: $L_{\text{total}} = \operatorname{Huber}(\hat{y}, y) + \operatorname{Huber}(\Delta_z \hat{y}, \Delta_z y)$ directly penalizes vertical gradient mismatches between adjacent atmospheric layers.
- **High-res + Low-res joint mixing (`2:1` LR:HR ratio) & soft clipping**: Combining `~2.6 TB` high-res ClimSim columns with **soft clipping** (bounding extreme features/HR targets smoothly) jumped single-model Private LB from **`0.78599`** (best LR-only) to **`0.78869`** (best LR+HR, **`+0.00270`**). Averaging `5` LR-only + `8` LR+HR models at **`0.35 : 0.65`** reached **`0.79410` Pub / `0.79123` Priv**. *(Note: cleaned post-comp 1-model 384-d LR+HR recipe alone scores **`0.79081` Pub / `0.78811` Priv**!)*
- **Physical post-processing**: Kaggle competitors independently converged on setting unpredictable stratospheric liquid cloud tendencies to **$-q_l / 1200$** (exact 1-timestep removal over $\Delta t = 1200\text{ s}$).

### 2.2 Multi-Representation Normalization & Controlled 90-Model Online Benchmark (`arXiv:2511.20963v4`)
- **Multirepresentation (`3` parallel views per vertical profile)**: (1) level-wise z-score, (2) column-wise z-score across all `60` levels, and (3) level-wise log-symmetric transform `log(x − α + 1)`.
- **Why offline $R^2$ ≠ coupled online stability (`8,320` GPU-hours across `6` archs × `5` configs × `3` seeds in E3SM-MMF via `FTorch`)**:

| Config *(coupled 5-yr / 4-yr E3SM-MMF)* | Offline $R^2$ Effect | Online Coupled Simulation Stability |
| :--- | :--- | :--- |
| **Standard** *(unified Hu et al. + microphysics)* | Baseline (gaps mostly vanished except `Squeezeformer` up, `Pao` down) | **All stable EXCEPT `ConvNeXt`** (catastrophic temperature drift) |
| **`+ Confidence Loss`** | Strong regularizer | **`ConvNeXt` 3/3 completely stable!** `U-Net + Conf` was the **only 1/90** run beating Hu et al. online moisture RMSE (`−8%`). `1/3` `Pao` crashed yr 4. |
| **`+ Difference Loss`** | Smooth vertical profiles | **`ConvNeXt` 3/3 stable!** `1/3` `ResLSTM` crashed yr 5. |
| **`+ Multirepresentation`** | Improved offline cloud $R^2$ (`>200/400 hPa`) | **100% crash/drift for `U-Net`, `ConvNeXt`, `Pao`!** `1/3` `Squeezeformer` crashed `<100` days. **Only pure RNNs (`ResLSTM`, `Enc-Dec LSTM`) 3/3 stable!** |
| **`+ Expanded Variable List`** *(t−1, t−2 forcings)* | **Universally improved** offline $R^2$ | **`Squeezeformer` crashed in `<10` days!** `2/3` `Pao` crashed. Yet **`ConvNeXt` flipped to best-in-class online temp RMSE!** |

- **Best single-variable online 5-yr RMSE gains vs. Hu et al. (2025) U-Net** *(no single model was Pareto-dominant)*: Temperature **`−11.1%`**, Moisture **`−8%`**, Liquid cloud **`−20.2%`** (`5/7` winners were `Enc-Dec LSTM`), Ice cloud **`−17.6%`**, Zonal wind **`−12.9%`**, Meridional wind **`−20.3%`**.
- **Throughput (SYPD) is *not* monotonic in parameter count**: `ConvNeXt` (2nd largest params, **fastest SYPD**) > `Encoder-Decoder LSTM` (best accuracy-efficiency trade-off) > `Pao Model` > `Pure ResLSTM` ≈ `U-Net`.

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Optimizing offline 1-step $R^2$ via multirep / lagged forcings** (90-model study) | Higher offline $R^2$, yet **100% crash/drift** (multirep on CNN/U-Net/Pao) or **`<10`-day crash** (expanded vars on `Squeezeformer`) online | Autoregressive feedback loops amplify tiny OOD distribution shifts in high-capacity attention/multirep features; always couple-test physics emulators online. |
| **Spacetime auxiliary loss (`lat/lon, day/yr`)** (#1) | **Dropping it produced #1's best single model** (`0.78869` Priv vs. `0.78717–0.78855`) | Auxiliary geo/calendar supervision slightly distracted shared capacity from local column physics. |
| **Training `6–9` epochs vs. `3` on repeated low-res data** (#1) | `0.78599` (`3` ep) → `0.78388` (`6` ep) / `0.78426` (`9` ep) Priv | Repeated passes over `7`-yr low-res simulation overfit historical trajectories; adding diverse high-res columns beat extra epochs. |
| **Over-tuning `0.35 : 0.65` blend weight on Public LB** (#1) | Slightly overfit Public LB vs. optimal Private weights | Single-split Public LB variance on temporally correlated climate timesteps. |
| **GBDTs / flat tabular MLPs** | Absent from Top 5 | Cannot exploit contiguous `60`-level vertical-column translation/radiative coupling as cleanly as `Squeezeformer`/BiLSTM/1D-ConvNeXt. |

---

## 4. Verified Primary Sources
- **Overview & 90-Model Online Study**: *Crowdsourcing the Frontier: Advancing Hybrid Physics-ML Climate Simulation via a \$50,000 Kaggle Competition* ([arXiv:2511.20963v4](https://arxiv.org/abs/2511.20963), Mar 2026)
- **1st Place (`shlomoron`)**: [GitHub (`shlomoron/LEAP-solution`)](https://github.com/shlomoron/LEAP-solution) · [Kaggle Write-Up #523063](https://www.kaggle.com/competitions/leap-atmospheric-physics-ai-climsim/discussion/523063)
