# Physics Inversion, Cross-Modal Digitization, DAG Stacking & Best-of-K Portfolios

Concrete, reusable code patterns and checklists for scientific ML competitions.

---

## 1. Five Forward-Operator Inverse-Problem Loops

Given an accelerated forward physical simulator `F(y) -> x` (ported via `torch.compile` or custom CUDA) and a trained neural inverse model `M(x) -> y`:

```python
# Pattern A: Iterative Forward-Simulated Pseudo-Labeling (Zero Pseudo-Label Drift)
with torch.no_grad():
    y_hat = M(x_test)              # Predicted physical field on test manifold
    x_sim = F(y_hat)               # Exact forward simulation: (x_sim, y_hat) obeys true physics!
# Next epoch trains M on union of real (x_train, y_train) + exact simulated (x_sim, y_hat)

# Pattern B: Regularized Physics Test-Time Optimization (Warm-Start + Prior p(y))
y = M(x_obs).detach().clone().requires_grad_(True)
opt = torch.optim.LBFGS([y], lr=1.0, max_iter=50)
def closure():
    opt.zero_grad()
    data_loss = ((F(y) - x_obs) * time_weight).pow(2).mean()
    # Explicit structural prior p(y) is MANDATORY (unregularized FWI diverges!)
    prior = tv_p_norm(y, p=0.7)    # Sharp layered media (or truncated GP SVD for smooth media)
    loss = data_loss + lam * prior
    loss.backward()
    return loss
opt.step(closure)

# Pattern C: Gradient-Free Fixed-Point Residual Iteration (Zero Simulator Backprop!)
x_cur = x_obs.clone()
for _ in range(5):
    y_cur = M(x_cur)
    x_cur = x_cur - step_lambda * (F(y_cur) - x_obs)
y_final = M(x_cur)
```

- **2-Stage Residual Net**: Train Stage 2 on `[x_obs, x_obs - F(y_1), y_1]` to predict `delta_y = y_true - y_1`.
- **Non-Aligned Layout Rule**: When input dimensions `(sources, time, receivers)` do not align spatially with output `(depth, width)`, reshape inputs into a single side-by-side 2D canvas `(1, H', W')` for a pure **ViT+RoPE encoder–decoder** instead of pixel-aligned UNet skips.
- **Exact MAE Median Ensembling**: Always compute `torch.quantile(preds_stack, 0.5, dim=0)` (or true weighted quantile — never repeat elements `[a,a,a,b,b,b,c]`, which silently collapses to `median([a,b,c])`).

---

## 2. Cross-Modal Image-to-1D-Signal Digitization Checklist

1. **Single-Step High-Res Remapping**:
   - Predict rotation (`0/90/180/270°`) + indexed grid lines / keypoints on downsampled input, rescale predicted coordinates back to raw image pixel space, and call `F.grid_sample` / `cv2.remap(..., INTER_LANCZOS4)` **exactly once** on the raw high-res image (avoids double-interpolation blur).
2. **Sub-Pixel Extraction & Fourier Resampling**:
   - Prefer **direct 1D regression**, **sparse 2-px fractional masks**, **column-wise JSD / local Gaussian `CoordLoss`**, or **parabolic peak refinement** (`delta = (y_l - y_r) / (2*(y_l - 2*y_c + y_r))`) over integer `argmax`.
   - Resample digitized 1D signals to target `fs` via **Fourier resampling (`scipy.signal.resample`)**, never linear interpolation.
3. **Lag-Aligned Weighted-Median Signal Ensembling**:
   ```python
   # Align model m's waveform s_m to reference s_ref within metric lag tolerance ±max_lag
   lags = np.arange(-max_lag, max_lag + 1)
   best_lag = lags[np.argmax([np.dot(shift(s_m, d), s_ref) for d in lags])]
   s_m_aligned = shift(s_m, best_lag)
   s_m_aligned -= np.mean(s_m_aligned - s_ref)   # Remove vertical DC offset
   # Combine across aligned models via weighted median (rejects outlier spikes!)
   ```
4. **OOD-Gated No-Warp Fallback**: When skipping rectification, train an `ArcFace` image-type embedding gate (`cosine < 0.5`) to mask out ID-overfit specialists on degraded OOD photos.

---

## 3. Hierarchical DAG Stacking & Best-of-K Structural Portfolios

### DAG Multi-Label Stacking
- **Weak Annotations as Features**: Extract binary presence, distinct-evidence-code counts (`1..5+`), and qualifier flags from weak/electronic sources as **Stage-2 input channels** — keep training targets strictly experimental/clean.
- **Ontology-Conditional Training**: If an ontology is evaluated only on items with `≥ 1` positive label in that ontology, train its stacker strictly on items having `≥ 1` positive label to match $P(\text{term} \mid \text{ontology exists})$.
- **Bidirectional DAG Reconciliation**: Combine bottom-up True-Path max propagation with top-down conditional/noisy-OR channels inside a DAG GCN, and polish via `final(t) = mean(raw(t), max(children(t)), min(parents(t)))`.
- **Dampened Metric Loss Weights**: Replace raw uncapped information-accretion weights `w` with `1 + w` or `min(sqrt(w), 0.5)` to stabilize gradients on ultra-rare leaf nodes.

### Best-of-K 3D Conformation Portfolios
- **Slot Allocation**: Never average distinct 3D conformations in coordinate space (only average if Kabsch RMSD `< 2 Å`). Assign slots across distinct generative/template families + **cluster-disjoint templates** (`MMseqs 0.30` clusters) + **cross-pollinated hypotheses** (feed Model A's de novo output as an input template to Model B).
- **Minimal Soft Biophysical Residual**: Inject `[N, N]` secondary-structure / contact probabilities into pretrained Pairformer `z_init` via a single `nn.Linear(1, d_pair, bias=False)` — outperforms complex multi-block embedders or binned one-hots.
- **Long-Sequence Kabsch Chunking**: Deduplicate homomeric copies, chunk long chains (`448–512` tokens, `64–128` overlap), and stitch via **Kabsch SVD** + narrow linear (`±6`) or $C^2$-quintic smoothstep (`6t⁵ - 15t⁴ + 10t³`) overlap blending.
- **Ablation Hygiene**: Disable stochastic attention/MC dropout during local CV ablations so `±0.02–0.03` diffusion variance cannot mask real improvements.

---

## 4. Calibrated Uncertainty Under GLL & Differentiable Metric Surrogates

1. **Gaussian Log-Likelihood (GLL) Uncertainty Hygiene**:
   - **Mandatory `MIN_SIGMA` Floor + Boundary Fallback**: A single collapsed $\sigma \to 0$ on a grazing/partial/OOD sample explodes $(y - \mu)^2 / \sigma^2$ and wipes out global GLL. Always enforce explicit lower clips and geometry/fit-residual inflation fallbacks.
   - **Separate $\mu$ Fitting From Out-of-Fold $\sigma$ Calibration**: Combine epistemic spread (posterior samples / bootstrap / ensemble std), aleatoric noise, and **cross-method disagreement (`|pred_A - pred_B|`)** inside a dedicated per-channel GroupKFold GLL calibrator (never tune $\mu$ correction inside the $\sigma$ head).
   - **FP64 for Coupled Physics+Polynomial Solvers**: Use `float64` whenever jointly optimizing high-degree drift polynomials and nonlinear physical forward models (`iminuit` MIGRAD, Levenberg-Marquardt, sparse-Jacobian `trf`).
   - **Median-Thresholded Ensemble Loss**: Under negative log-likelihood training, weighting per-member gradients via `w = stop_gradient(relu(losses - median(losses)))` updates only worse-than-median ensemble members, curbing ensemble collapse and overfitting.
2. **Differentiable Metric-Filter Surrogates & Async Multi-GPU Pipelining**:
   - Mirror non-differentiable evaluation defenses (JPEG, crop, blur, FFT) as differentiable PyTorch ops to backpropagate perceptual/VLM losses directly into vector/image parameters (optimize straight-line polygons over unstable Bézier curves in `diffvg`).
   - Use **`DRaFT-LV`** to backpropagate downstream format-conversion fidelity (`-LPIPS(raw, converted)`) into diffusion LoRAs, overlap CPU conversion between `cuda:0` generation and `cuda:1` VLM reranking via 3-process async queues, and prefer simple **binary VLM yes/no logits** over noisy synthetic multi-question VQA chains.


---

## 5. Sparse 3D+T Point Clouds, Directional Losses & 1D Vertical-Column Emulators

### 5.1 Sparse 3D+T Point Clouds & Angular Reconstruction
When each event is a variable-length set of noisy sensor hits `[n_pulses, D]` (e.g., `(x, y, z, t, charge, quality_flag)`) evaluated under **Mean Angular Error ($\Psi$ in radians)**:
1. **Tiered Quality-First Sub-Selection, Sequence Bucketing & Train-Short / Infer-Long**:
   - Always retain **high-coincidence / verified signal pulses first**; backfill noisy background pulses only when verified pulses are fewer than `max_len` (beats sampling by charge or timestamp).
   - **Sequence bucketing** (splitting batches at an `8:2` length threshold or rounding to multiples of `16`) cuts VRAM by **`~3×`** and speeds up training **`>3×`** on heavy-tailed event lengths.
   - Train on short contexts (`192–500` pulses) for throughput, then **infer (or briefly fine-tune) on `768–6,000` pulses** at test time (with FlashAttention / relative bias).
2. **Two Co-Equal Champion Backbones**:
   - **Compact Static `EdgeConv + Transformer` (`≤ 6M` params)**: Stack `3–4` serial `(EdgeConv + Transformer)` blocks using **static `k`NN edges computed once in input `(x, y, z)` or `(x, y, z, t)` space** (avoiding non-differentiable per-layer dynamic latent `k`NN). **Pass the neighbor's raw state $x_j$ explicitly** inside `EdgeConv`: $h(x_i, x_j - x_i, x_j)$, because absolute amplitude and noise-flag values carry physical meaning lost by relative differences alone.
   - **High-Frequency Fourier + Minkowski Space-Time Bias Transformer**: Multiply normalized `(x, y, z, t)` by large scales (e.g., `×4096`) and amplitude by `×1024` *before* sinusoidal Fourier encoding — skipping this causes severe spectral-bias degradation (`~+0.02` rad). Inject the Fourier-encoded **signed-root Minkowski causal interval** $ds = \operatorname{sign}(ds^2)\sqrt{|ds^2|}$ (where $ds^2 = c^2 dt^2 - \|\Delta r\|^2$) as a relative attention bias in the **first `4` blocks**.
3. **Directional Loss Alignment & Confidence-Preserving Ensembling**:
   - Pure 3D **von Mises-Fisher (`vMF`)** loss ($-\kappa\cos\Delta\theta + \ln C_3(\kappa)$) converges smoothly and calibrates uncertainty $\kappa$, **but is misaligned with unweighted opening-angle MAE ($\theta$)**.
   - **Two-stage loss**: Warm up `2–3` epochs on pure `vMF`, then fine-tune on **`opening_angle + 0.05 · vMF`** (or train jointly with $\theta + \text{vMF}$). Keeping the small `0.05 · vMF` term **preserves predicted 3D vector norm $\|\hat{v}\| = \kappa$** so simple weighted summation of **unnormalized** 3D vectors $\sum_m w_m \hat{v}_m$ automatically weights each model by its calibrated per-event confidence!
   - If full-backbone `vMF` training is unstable on a large causal Transformer, **pretrain Stage 1 on Gaussian-smoothed spherical bins** (`128` wrap-around azimuth + `128` cosine-uniform zenith, 1D Gaussian smoothing `len=15, σ=3`), **freeze the backbone**, train Stage-2 `vMF` on cached hidden states + logits, and pick per-event head/model via a lightweight GBDT selector.

### 5.2 1D Vertical-Column / Profile Emulators & Offline-vs.-Online Stability
When emulating vertically layered physical columns (`[B, L_levels, C]` + global scalars) under mean $R^2$ — especially if coupled back into a timestepping simulator:
1. **Treat Vertical Profiles as 1D Sequences (Never Flat GBDTs/MLPs)**:
   - Top architectures: **no-dropout `Squeezeformer`** with a wide `Swish → SwiGLU` head, **residual `BiLSTM` + LayerNorm + GELU**, **Conv-Transformer + BiLSTM hybrid**, **1D `ConvNeXt` using `BatchNorm` (not `LayerNorm`)**, and **Encoder-Decoder MLP → BiLSTM → BiGRU**.
   - **Multi-resolution mixing + soft clipping**: Mixing high-resolution and low-resolution simulation columns (`2:1` ratio) with smooth soft clipping beats extra repeated epochs over a smaller low-res archive.
2. **Confidence Loss & Vertical-Difference Loss**:
   - **Confidence Loss**: Add a parallel head predicting the model's own per-target loss: $L_{\text{conf}} = L_{\text{pred}}(\hat{y}, y) + L_{\text{loss}}(\hat{L}_{\text{pred}}, \operatorname{sg}(L_{\text{pred}}))$. Improves both offline $R^2$ *and* stabilizes coupled online rollouts.
   - **Vertical-Difference Loss**: Add $\operatorname{Huber}(\Delta_z \hat{y}, \Delta_z y)$ to enforce smooth adjacent-layer gradients.
3. **Critical Warning — Offline 1-Step $R^2$ Does NOT Predict Coupled Online Stability**:
   - Features that **universally raise offline $R^2$** — notably **multi-representation stacking** (parallel level-z-score + column-z-score + log-symmetric views) and **lagged forcing inputs** — can trigger **catastrophic online drift or 100% crash rates** on convolutional/attention hybrids inside autoregressive coupled runs (while pure RNNs remain more resilient). Always benchmark online rollout stability and actual **wall-clock throughput** (which is *not* monotonic in parameter count — large 1D `ConvNeXt` can outrun tiny RNNs).
