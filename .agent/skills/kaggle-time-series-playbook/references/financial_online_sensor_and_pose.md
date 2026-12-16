# Streaming Financial Online Learning, Wearable Sensors & Multi-Agent Pose — Universal Recipes

Transferable temporal modeling patterns distilled from gold-medal solutions across streaming financial forecasting (`Zero-Mean R²`, `Penalized Sharpe`, `Cross-Sectional Spearman Sharpe`), multimodal wearable IMU/ToF gesture recognition, and heterogeneous multi-agent pose action segmentation.

---

## 1. Streaming Financial Forecasting & Online Adaptation

1. **Cross-Sectional + Temporal Neural Factorizations**:
   - Row-wise GBDTs/MLPs hit a hard plateau on multi-asset panel series. First add **cross-sectional `(date, time)` market means & z-scores**, then upgrade to **Cross-Asset Self-Attention + Per-Symbol Temporal GRU (`TransformerLayer2d`)** with **strictly causal masking** across time (never allow bidirectional temporal attention — leaks rolling features into fake `R² ~ 0.30` CV that collapses live!).
   - **Multi-Horizon Auxiliary Targets**: Jointly predicting correlated return horizons (e.g., short/medium/long forward SMAs) or recursively forecasting underlying asset states before computing algebraic spreads consistently stabilizes noisy single-horizon targets.
2. **Daily Online Learning Protocol (When API Reveals Lagged Ground Truth)**:
   - Without online updates, financial models decay severely across multi-month live horizons. Validate decay explicitly using a **200-day-gap holdout fold** alongside expanding/purged CV (`CombinatorialPurgedGroupKFold`).
   - **Online Optimizer Hygiene**: **Never carry offline Adam momentum buffers into online deployment** and avoid stale multi-day replay buffers. Either **reinitialize `AdamW` fresh every day** (`lr ~ 3e-4, grad_clip = 1.0`) OR use a **fresh online-only Adam with short-memory betas (`betas=(0.8, 0.95)`, 2–5 day memory)**.
   - **Always update during unscored warmup replay (`is_scored == False`)** so weights arrive warm at the live scoring window; update online strictly on the primary target if auxiliary targets are noisier.
   - **Online GBDTs**: Native `init_model` warm-starting frequently fails under drift — replace old tree blocks by refitting **rolling subsampled time blocks** (e.g., 5 × 120-day blocks at `40–50%` row subsampling) or sliding `~800`-day windows, and test blending matured API `label_lags` directly.
3. **Low-SNR Financial Risk Engineering & Anti-Overfitting Discipline**:
   - Daily financial return OOS $R^2$ is $\sim 0.001$–$0.013$, and short `90–180`-day live Sharpe metrics carry extreme sampling variance (`36%` of random walks exceed Sharpe `1.0`).
   - **Risk & Allocation Geometry > Point MSE**:
     - Use **inverse-volatility weighting ($w_i \propto \sigma_i^{-1}$)** rather than inverting noisy sample covariance matrices.
     - Anchor position sizing directly to metric volatility cliffs (`clip(s / (cap · σ_hat), 0, max_w)` with realized+implied vol blending) and prefer conservative unlevered `{0, 1}` or smooth `tanh` sizing over aggressive `2×` leverage.
     - Under cross-sectional rank Sharpe (`mean(ρ_t) / std(ρ_t)`), compute the **covariance-shrunk Kelly rank ordering ($\Sigma_{\text{rank}}^{-1} \mu_{\text{rank}}$)** or optimize **composite `0.2·MSE + 0.8·(1 - Spearman)`** losses with short lookback windows (`≤ 4` days).
   - **Strict Financial Leakage Hygiene**: Never use `bfill` imputation (leaks future regimes; strictly causal `ffill` or drop early NaN eras), handle multi-exchange holidays & mid-horizon ticker delistings (`assert` zero `NaN`s in outputs), and prefer fixed-weight small ensembles over meta-stackers on low-SNR folds.

---

## 2. Wearable IMU & Multimodal Sensor Sequence Modeling

1. **Sensor Physics, Chirality & Inverted-Wearing Forensics**:
   - Audit **handedness/chirality** and **180° upside-down device wearing** immediately (Public test can be 100% canonical while Private contains mirrored/inverted subjects!). Canonicalize left→right coordinates (negate lateral axes, swap symmetric sensor pairs, mirror spatial grids) and build a **per-sequence orientation/flip detector** (do not assume an entire subject wears the device consistently!).
   - **Quaternion Continuity & Gravity Removal**: Raw quaternions jump discontinuously across `-q ≡ q`. Replace Euler angles with **6D rotation representation** (or dot-product continuity `dot(q_t, q_{t-1}) >= 0` / symmetric `f(q) + f(-q)`), rotate raw acceleration into world frame to remove gravity (`9.81 m/s²`), and train **dedicated `acc`-only fallback branches** for sequences with missing quaternions.
   - Under time-stretch augmentation, stretch **only linear acceleration by `1 / stretch_factor²`** and recompute gravity from Slerp-stretched quaternions to preserve Newtonian kinematics.
2. **Multi-Branch Sensor Fusion & 2D-Vision Matrix Diversity**:
   - Use **channel-independent / grouped multi-scale 1D-CNN (`k=[3,5,7]`) + SE + BiGRU/BiLSTM/Mamba** (avoid early dense cross-sensor mixing on small sequence counts) + **2D/3D spatial CNNs** for grid sensors + **phase-aware temporal attention pooling**.
   - **BatchNorm-First (No External Scaler)**: Skip per-sequence normalization (which destroys absolute gravity/temperature baselines) and let a leading `BatchNorm1d` normalize raw physical units.
   - **High-Diversity 2D Vision Stream**: Order sensor channels by physical proximity, resize `(T, F)` to 2D images, and train `ConvNeXt` / `EfficientNet` / `MaxViT` — consistently adds orthogonal error diversity over 1D models.
   - **Missing-Modality Routing**: Train separate full-sensor and core-IMU models (or modality-dropout gated networks), **blend IMU-only logits into Full-sensor predictions** for extra robustness, and skip modality hallucination / cross-fold OOF KD (leaks subject IDs!).
3. **Small-Subject CV & Online Group Assignment**:
   - Under `StratifiedGroupKFold(subject)` with `< 100` subjects, per-fold F1 early stopping overfits `±0.01` noise — train **fixed epochs with cosine decay + EMA (`0.99–0.9995`)** across multiple CV seeds, drop subject demographics (high memorization risk), and skip classical Butterworth/SavGol/Wavelet filters & spectrograms on sharp transient gestures.
   - When evaluation streams multiple sequences per subject/group under known cardinality or protocol structure, exploit cross-sequence context via a **Group-Level Transformer** or **Online Hungarian Assignment (`linear_sum_assignment`)**.

---

## 3. Multi-Agent Pose Action Segmentation Across Heterogeneous Sources

1. **Self-Supervised Motion Pretraining on Unlabeled Pose**:
   - When unlabeled pose trajectories vastly outnumber labeled clips (e.g., `90%` unlabeled), **self-supervised pretraining predicting future speed + direction** massively outperforms naive pseudo-labeling or semi-supervised hard thresholding.
2. **Heterogeneous Multi-Source Canonicalization & 3-State Partial Masking**:
   - Resample heterogeneous frame rates to one uniform FPS (passing `fps_scale` as a feature), normalize coordinates by physical scale (`pix_per_cm` or body length), map heterogeneous bodypart sets onto a **canonical 5–8 keypoint master skeleton**, and project into an **egocentric / agent-centric coordinate frame** (zero raw world coordinates!).
   - **Selective Interpolation Only**: Blindly interpolating missing keypoints across all sources creates teleportation spikes during tracker ID-switches; interpolate only sparse-tracking sources with explicit `is_interpolated` flags.
   - **3-State Partial Supervision Mask**: When each video annotates only a known whitelist of actions, strictly mask unlisted actions from loss (`1 / 0 / MASK` or `logits[invalid] = -inf` before softmax) and exclude train-only labs/datasets from validation scoring.
3. **Graph-Temporal Encoders, Cross-Family NN+GBDT Synergy & Fast Decoding**:
   - Use **GNN (`TransformerConv` / `ST-GCN`) + Egocentric Squeezeformer / RoPE Transformer + Pairwise RelationNetwork** (or `MacroSoftF1` annealing) instead of concatenating agents into flat conv channels.
   - **Strong Cross-Family Lift**: Blending temporal neural networks (`TCN`/`Squeezeformer`/`CNN-Transformer`) with per-(domain, action) GBDTs delivers huge additive gains (`+0.02+` F1 over either family alone; note horizontal flip helps 1D NNs but can hurt GBDTs, and reverse-time TTA hurts directed actions!).
   - **Sliding-Window Boundary Cropping & Margin Decoding**: Discard noisy edge frames (`~32` frames each side) during sliding-window overlap averaging, test **offset-rotated strided inference** (`stride=7` + linear interpolation for `7×` speedup + smoothing), and resolve simultaneous multi-action triggers via **per-(domain, action) margin tie-breaking (`argmax(p - thr)`, `p / thr`, z-score, or learned paired `p1 - p2` tournament)**.

---

## 4. Multi-Horizon Retail Demand Forecasting (`MAPE` & Structural Growth)

When forecasting daily/weekly multi-entity demand across a fixed future horizon (`30–90` days) under **MAPE** with calendar effects and non-stationary entity growth:

1. **Horizon-Matched Multi-Window Temporal CV & Simple Anchor**:
   - Never rely on a small random-split Public LB. Validate across **multiple non-overlapping horizon-matched rolling windows** (e.g., `5 × 61-day` blocks) plus **year-prior same-season splits** to align major moving holidays, anchored against a zero-leakage **previous-horizon weekday-average baseline**.
2. **Calendar Forensics & Structural-Shift Trimming**:
   - Audit missing dates (typically closed-entity days / regional Sundays) and patch missing regional holidays across the **merged `train + test` calendar** *before* computing `days_until_next_holiday`, `days_since_last_holiday`, and contiguous closed-day run lengths.
   - Because standard GBDTs cannot extrapolate unbounded trends, **trim stale pre-growth history** when entities undergo structural regime jumps (e.g., new launches or acquisitions) and test **`delta_days_from_start`** + **LLM text embeddings of holiday descriptions** alongside `1.3×` holiday sample weights.
3. **MAPE Objective Hygiene & Direct-Horizon Anti-Patterns**:
   - Ablate **`log(y)` target + `MAE (L1)` loss** (often far more stable against Public→Private shakeup under small-denominator variance) directly against **native `MAPE` loss** on multi-window horizon CV.
   - **Avoid**: Raw short-horizon target lags on long direct forecast horizons without test actuals (consistently degrade GBDTs), predicting train-only operational/weather columns as noisy proxies, and splitting out individual outlier entities into isolated models instead of one shared global calendar GBDT (or test **lags-as-extra-rows** multi-offset augmentation).

---

## 5. Irregular Multi-Band Heteroscedastic Time-Series Classification (Small-N `F1`)

When classifying rare events (`< 5%` positives, tiny positive counts `100–300`) from asynchronously sampled multi-channel curves `(t_i, val_i, err_i, band_i)` under discrete **Binary F1**:

1. **2D Gaussian Process Interpolation & Parametric Template $\chi^2$ Residuals**:
   - Fit a **2D separable GP kernel (`k_time * k_channel`, e.g., Matérn-3/2)** incorporating heteroscedastic measurement errors `err_i²` directly into the noise diagonal to synthesize dense cross-band grids, post-peak colors/ratios, and characteristic timescales.
   - Compute **goodness-of-fit $\chi^2$ residuals against canonical physical/parametric curve templates** (often more robust on faint/noisy events than noisy free-parameter fits) alongside baseline-crossing / negative-signal fraction, SNR duration width, and uncertainty-weighted shape moments.
2. **Covariate-Shift Weighting & External Pretraining for Deep Sequence Models**:
   - When test carries noisier auxiliary metadata than train (e.g., estimated vs. exact measurements), run **Adversarial Validation sample reweighting** to restore CV→LB correlation—and ablate whether keeping observer-frame features + raw noisy covariate beats propagating noisy covariate errors into transformed timescales!
   - From-scratch RNNs/Transformers collapse on tiny irregular positive counts (`~100–200`); unlock neural diversity via **pretraining on larger external multi-band corpora** (testing ReLU and no positional encoding on irregular grids) and blending with GBDTs via **disagreement/conflict-zone rules (`|P_DL - P_GBDT|`)**.
3. **Base-Rate-Aligned Small-N `F1` Thresholding & Anti-Patterns**:
   - Tune thresholds via **global OOF PR-curve or median per-fold OOF threshold**, verifying that the test predicted positive rate stays tightly anchored to the true class base rate.
   - **Avoid on Small-N Imbalanced `F1`**: `SMOTE` / `ADASYN` / synthetic oversampling, aggressive SHAP feature pruning, heavy Optuna HPO, naive test pseudo-labeling, and blind multi-model/multi-seed blending when each fold contains only `~20–30` positives (regularized single GBDTs frequently out-generalize complex stacks!).


---

## 6. Probabilistic Quantile Forecasting, Conformal Calibration & Live Data Delays

When predicting calibrated predictive intervals (e.g., `P10 / P50 / P90` under averaged pinball / quantile loss) for small-`N` seasonal or multi-site panels (`~40–60` historical cycles):
1. **Strict Fold-Isolated LOYO CV + Untouched Design Holdout**:
   - Inside every Leave-One-Year-Out (`LOYO`) fold, **exclude the held-out year *before*** computing sensor-to-target correlations, `month_day` z-score statistics, and parametric distribution fits.
   - Reserve a **separate untouched historical decade** (e.g., the 10 years prior to the scored CV window) for architecture/feature selection to avoid meta-overfitting, and **freeze historical data snapshots** to prevent retrospective gauge/reporting revisions from leaking.
2. **Pool Entities + Substitute Already-Observed Partial-Period Totals**:
   - With few cycles per site, **pooling all entities** (`entity_id` categorical + static geospatial coordinates/attributes + normalized z-score deviations) beats fitting separate per-site models.
   - When forecasting a cumulative seasonal total *mid-season*, eliminate unnecessary variance via one of three equivalent decompositions:
     1. **Sub-period blend**: Train both a full-season model and a monthly/sub-period model, **replace already-observed past sub-periods with actual ground truth** before summing, and blend using quantile-specific weights (giving higher weight to the sub-period model as the season progresses).
     2. **Residual target diff**: Subtract already-observed cumulative volume from the seasonal target during in-season issue dates.
     3. **Direct physics skip connection**: Add the known cumulative-to-date feature directly to a multi-output MLP's `[P10, P50, P90]` outputs trained jointly with pinball loss.
3. **Resilience to Live Operational Data Delays & Small-`N` Augmentation**:
   - Live feeds suffer missing/delayed stations that silently slash live score. Train a **multi-dependency ensemble** (multiple GBDT variants conditioned on distinct subsets of input feeds), scale redundant station feeds `0–max` before averaging top-`K`, and normalize noisy sensors with **per-site RANSAC linear mini-models**.
   - Augment small positive-valued cycles by `4–5×` with multiplicative `Uniform(0.5, 1.5)` scaling on positive flow/stock features and targets (treat signed/negatively correlated covariates like temperature separately).
   - Guard against **late-season depletion bias** by freezing cumulative-stock feature lookups at the end-of-accumulation date once melt/drawdown begins.
4. **Conformal Calibration, Lead-Time Tail Blending & Non-Crossing**:
   - At long lead times, GBDT `P10/P90` severely under-covers rare extremes. Fit per-entity parametric MLE distributions, center them on the model's `P50`, and blend their `P10/P90` with GBDT `P10/P90` using **weights that decay monotonically as lead time shrinks** (e.g., `0.60 → 0.05`).
   - Apply **grouped Conformalized Quantile Regression (CQR)** on OOF residuals to hit exact nominal coverage (e.g., `80%`) per `(entity, issue_date)` — often with zero pinball-loss penalty — followed by `3`-step clipping: (1) historical bounds, (2) **non-crossing** (`P10 = min(P10, P50)`, `P90 = max(P90, P50)`), (3) observed-so-far lower floor.
   - **Avoid**: **Dropout** in small-`N` quantile MLPs (consistently distorts `P10/P90` tails) and noisy global teleconnection indices over tiny `~40–60`-year samples.

```python
import numpy as np


def grouped_cqr_calibrate(
    y_oof: np.ndarray,
    q_lo_oof: np.ndarray,
    q_hi_oof: np.ndarray,
    groups_oof: np.ndarray,
    q_lo_pred: np.ndarray,
    q_md_pred: np.ndarray,
    q_hi_pred: np.ndarray,
    groups_pred: np.ndarray,
    alpha: float = 0.10,
    lower_floor: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-sided split-conformalized quantile calibration with non-crossing enforcement."""
    lo_out = q_lo_pred.copy()
    hi_out = q_hi_pred.copy()
    q_level = 1.0 - alpha
    for g in np.unique(groups_oof):
        m_oof = groups_oof == g
        m_prd = groups_pred == g
        if not np.any(m_prd):
            continue
        adj_lo = np.quantile(q_lo_oof[m_oof] - y_oof[m_oof], q_level)
        adj_hi = np.quantile(y_oof[m_oof] - q_hi_oof[m_oof], q_level)
        lo_out[m_prd] = lo_out[m_prd] - adj_lo
        hi_out[m_prd] = hi_out[m_prd] + adj_hi
    if lower_floor is not None:
        lo_out = np.maximum(lo_out, lower_floor)
        q_md_pred = np.maximum(q_md_pred, lower_floor)
        hi_out = np.maximum(hi_out, lower_floor)
    lo_out = np.minimum(lo_out, q_md_pred)
    hi_out = np.maximum(hi_out, q_md_pred)
    return lo_out, q_md_pred, hi_out
```


---

## 7. Landmark Sequence-to-Sequence Recognition & Edge (`TFLite`) Deployment

When transcribing variable-length 2D/3D pose/hand/face landmark sequences into text/symbols under normalized edit-distance (`(N − D) / N`) and strict edge caps (e.g., **`< 40 MB` TFLite**, CPU latency):
1. **2-Branch Region-Split CNN Frontend + Cached-RoPE `Squeezeformer`**:
   - Prune irrelevant keypoints (keep hands, arms, lips/eyes/nose) and split into a **global all-landmarks branch + per-region branches** (`Conv2D + BN + Linear`) concatenated together.
   - Replace relative PE with **cached RoPE** inside a `Squeezeformer` / `Conformer` encoder (`~2×` faster training, `~3×` faster TFLite inference, `−20%` params). Compare pure **2-layer Transformer decoder** (+ reversed-sequence auxiliary decoder loss) vs. **joint CTC (`0.25`) + Attention (`0.75`)** with **joint prefix-score decoding** (`CTC weight ≈ 0.3`). *(Caution: auxiliary CTC without joint decoding often hurts pure autoregressive decoders; `RNN-T` is harder to optimize under tiny edge caps.)*
2. **Anatomical Dropout & Long Schedules**:
   - Apply **same-subject timewise `CutMix`**, **grouped-part dropout** (zeroing `2–6` fingers or entire face/pose/hand channels over windows), warped temporal resizing, L/R flip, and decoder-input masking / random token replacement.
   - **Never discard strong augmentations at `50–60` epochs** — heavy landmark regularization needs **`300–400` epochs** to converge!
   - When supplemental data contains massive repetition over few unique target phrases (e.g., `50k` rows / `500` phrases), **sample `1` example per unique phrase per epoch** (or downweight `0.1` + train-only FT) to avoid decoder memorization.
3. **Train in PyTorch `fp16` → Port to `TFLite fp16` with KV-Cache & Centroid Fallback**:
   - **Train in native `fp16` mixed precision** before exporting `fp16` TFLite — training in `fp32` and post-converting to `fp16` can drop accuracy by **`~0.010`!** *(Note: `AWP` in `fp16` causes `NaN`s; use `fp32` for `AWP` or drop it.)*
   - Train in PyTorch (`3–4×` faster than TF), manually port weights (or use `nobuco`) with **variable-length per-layer padding masks**, **decoder KV-cache** (`20–30%` CPU speedup), and **early stopping**.
   - **Edit-distance centroid fallback**: Attach a confidence head predicting OOF normalized edit distance; for corrupted or ultra-short (`< 15` frames / no hands) clips, replace noisy predictions with the **empirical minimum-expected-Levenshtein dummy string** (`+0.005–0.006`).
