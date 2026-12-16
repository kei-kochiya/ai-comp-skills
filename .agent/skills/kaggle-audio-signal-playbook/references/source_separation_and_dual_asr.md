# Audio Source Separation, Noise-Robust Training & Dual-ASR Fusion — Universal Recipes

Transferable patterns for multi-stem audio source separation (global SDR), learning from label-noisy or bleed-corrupted target waveforms, and complementary multi-ASR fusion for code-switched / proper-noun-heavy spoken inputs.

---

## 1. Audio Source Separation Architectures & Losses

1. **Band-Split Dual-Axis RoPE Transformers**:
   - Split the complex STFT into **unequal, non-overlapping frequency subbands** (fine spacing at low frequencies where fundamentals/formants live, wider spacing above `4–8 kHz`, e.g., `2 / 4 / 12 / 24 / 48` bins per band) and project each subband independently with `RMSNorm → Linear` into latent width $D$.
   - Alternate inner-band **Time-Transformer** (`(B×N)×T×D`) and inter-band **Subband-Transformer** (`(B×T)×N×D`), each with its **own RoPE encoder** (`RMSNorm + GELU`, FlashAttention, EMA `0.999`).
   - **Critical Warning — Never Replace RoPE with Learnable Absolute PE**: Repeated transposed self-attention across alternating time and frequency axes destroys additive absolute positional-embedding norm scaling, collapsing SDR by `~3–4+ dB` and stalling convergence.
   - Predict **complex Ideal Ratio Masks (cIRMs)** (`RMSNorm → Linear → Tanh → Linear → GLU`, `2×C` real/imag channels), multiply $\hat{Y} = \hat{M} \odot X$, and invert via `iSTFT`.
   - **FP32 STFT/iSTFT Inside FP16 AMP**: Keep both `STFT` and `iSTFT` strictly in `FP32` during mixed-precision training to prevent phase/magnitude truncation artifacts.
   - **Multi-Resolution Complex STFT + Waveform MAE Loss**: Combine time-domain $\|y - \hat{y}\|_1$ with $\sum_s \|Y^{(s)} - \hat{Y}^{(s)}\|_1$ across `5` STFT window sizes (e.g., `[4096, 2048, 1024, 512, 256]`).
2. **Fast Spectrogram U-Net Alternative (`TFC-TDF-ResUNet`)**:
   - When GPU inference speed matters (`~15×` real-time), use a single **multi-target** ResUNet with a time-distributed FC (TDF) block inside every residual block, `4` channel-wise sub-bands, high frequency resolution (`4096` bins), **`InstanceNorm + GELU`** (beats `BatchNorm + ReLU`), **waveform L2 loss** (beats L1 for SDR), and an **input skip-connection** concatenating the raw spectrogram right before the final convolution.
   - **Train short, infer long**: Train on `6 s` chunks; infer on **`24–48 s`** chunks with `4×–8×` overlap-add.
3. **FIFO Loudness-Gated Cross-Track Remix Augmentation**:
   - Maintain a FIFO memory pool (e.g., `512` `8 s` segments per stem) keeping only segments above a loudness floor (`> -50 dB`, avoiding dead silence). Sample random cross-track tuples, apply random per-stem gain (`±3 dB`), drop each stem to silence with `p=0.10`, and sum linearly.
4. **Inference TTA, Cascaded Extraction & Per-Stem Ensembling**:
   - **Overlap-Average (OA) vs. Truncate-and-Concat (TC)**: Overlapping chunks (`50–95%` overlap; `OA` averaging) consistently beat naive concatenation and improve smoothness; **increasing overlap ratio often gives larger gains than increasing random time-shift TTA count**.
   - **Phase-Inversion TTA**: Run inference on both $+x$ and $-x$, negate the $-x$ predictions back, and average in the time domain (free exact symmetry check for phase-sensitive networks).
   - **Residual Stem Subtraction & Cascaded Separation**: When $x = \sum_c s_c$, either train specialist models for the cleanest $K-1$ stems and compute the residual stem $s_K = x - \sum_{c < K} \hat{s}_c$, **or** extract the dominant/easiest stem first (blending direct estimator + `mix - complement_estimator`), subtract it from $x$, and run downstream separators on the cleaner residual mixture.
   - **Per-Stem Independent Weights**: Optimize time-domain ensemble weights **separately for each stem** on a clean, diverse held-out benchmark (the best ensemble for vocals differs from bass/drums/other).
   - **SDR vs. Perceptual Gap**: Above `~9 dB` global SDR, higher objective SDR no longer guarantees higher human listening preference (sharp Transformer masks score higher SDR while smoother CNN/hybrid masks are often preferred by mixing engineers). Match your target to the actual evaluation metric.

---

## 2. Noise- & Bleed-Robust Waveform Separation

First **listen/inspect** the corruption physics before choosing a loss — and **do not hold out a corrupted validation split** (noisy labels reward reproducing the noise; monitor an uncorrupted proxy set instead):

1. **Match Loss-Quantile Truncation Axis to Corruption Type**:
   - **Sparse/loud label noise** (one wrong source swapped in at `≈` clean loudness → some random chunks are clean): truncate per-`(batch, stem)` chunk losses above quantile `q ∈ [0.33, 0.50)`.
   - **Continuous/quiet cross-bleed** (all other sources leak quietly across the entire recording → few fully clean chunks): truncate along fine-grained **`(batch, time)`** with a higher quantile (`q ≈ 0.90–0.95`, discarding only the noisiest `5–10%` frames).

```python
import torch


def quantile_truncated_mse(
    pred: torch.Tensor, target: torch.Tensor, q: float = 0.5, mode: str = "chunk"
) -> torch.Tensor:
    """Drop the highest-loss (1 - q) fraction of chunks or time frames per stem.

    pred, target: shape [B, S, C, T] (batch, stems, channels, time).
    mode='chunk': for sparse loud label noise (quantile over B per stem).
    mode='frame': for continuous quiet bleeding (quantile over B*T per stem).
    """
    sq_err = (pred - target).pow(2)
    if mode == "chunk":
        loss_bs = sq_err.mean(dim=(2, 3))  # [B, S]
        thresh = torch.quantile(loss_bs.detach(), q, dim=0, keepdim=True)
        mask = (loss_bs <= thresh).to(loss_bs.dtype)
        return (loss_bs * mask).sum() / mask.sum().clamp_min(1.0)
    if mode == "frame":
        loss_bst = sq_err.mean(dim=2)  # [B, S, T]
        flat = loss_bst.permute(1, 0, 2).reshape(loss_bst.size(1), -1)  # [S, B*T]
        thresh = torch.quantile(flat.detach(), q, dim=1).view(1, -1, 1)
        mask = (loss_bst <= thresh).to(loss_bst.dtype)
        return (loss_bst * mask).sum() / mask.sum().clamp_min(1.0)
    raise ValueError(f"Unknown mode: {mode!r}")
```

2. **Iterative Single-Stem Filtering with OOD Anti-Memorization Shift**:
   - Train Round 1 with loss truncation. To purge corrupted stems **without falling prey to training-set memorization**:
     1. Run the separator on **individual isolated stems** (not mixtures).
     2. Apply an **out-of-distribution pitch and tempo shift strictly during filtering inference** (e.g., `+6` semitones & `2×` speed when training only used `±2` semitones & `±12%` tempo).
     3. Retain a stem as clean only when the energy of the output matching its claimed class exceeds every other stem's energy by a strict margin (e.g., `≥ 20 dB`), or when self-reconstruction `SDR > 9 dB`.
     4. Retrain cleanly on the filtered subset (repeat `2` rounds).
   - **Filter > Redistribute**: Prefer *filtering* (removing/attenuating leaked energy) over *redistributing* predicted bleed into other stems — redistribution injects first-round separation artifacts and can even degrade clean data.
3. **Self-Supervised & EMA Regularizers**:
   - Under heavy bleed, combine waveform L1 with **Mixture Consistency loss** (prevents silence collapse), **MixIT** (pairwise random sub-mix targets), and **Mean Teacher EMA** (enabled after warmup; compare EMA on input mixture vs. mixed EMA outputs of noisy stems).

---

## 3. Complementary Dual-ASR Fusion for Spoken Agents

1. **Oracle Min-WER Diagnostic First**:
   - Before discarding a weaker second ASR model (`WER` `2×` worse overall), compute **per-utterance oracle `min(WER_1, WER_2)`** on validation. If oracle WER drops noticeably (`≥ 1%` absolute), the two engines make **complementary errors** (e.g., an edge RNN-T/Zipformer + contextual NER hotwords excels on local/native morphology, while a multilingual Whisper encoder-decoder excels on code-switched foreign words and proper names).
   - Run the ONNX RNN-T on **CPU** concurrently with Whisper on **GPU** to hide latency. Stabilize the primary RNN-T via **multi-seed weight souping**.
2. **Agreement-or-Dual Rendering vs. Context-Aware N-Best Rewriting**:
   - **Agreement-or-Dual (Deferred / Late Fusion)**: Align the two hypotheses with normalized Levenshtein edit distance (equivalence keys for benign spelling/number variants) and verify lossless span reconstruction. Emit **one clean transcript when they agree** (saving tokens), and **both raw labelled transcripts when they disagree** (no forced winner) so a downstream tool-using LLM can resolve the word *after* seeing tool outputs.
   - **Context-Aware N-Best Rewriter (Early Fusion)**: Emit `top-K` (`K ≈ 8`) beams from a fine-tuned RNN-T (augmented with synthetic TTS audio), pass `N-best + conversation context` into a lightweight LoRA rewriter (sharing the same LLM base as the agent!). **Always append the original raw ASR spans** alongside the rewritten text so downstream reasoning can recover from over-correction.
3. **Cached-vs-Live Deterministic ASR Parity**:
   - Never assume cached validation transcripts match live Docker audio! Lower-precision GPU autoregressive decoders (`bf16`/`fp16` with TF32) can silently flip rare proper nouns across runs/environments and break exact-argument tasks. Pin **`FP32`**, `torch.use_deterministic_algorithms(True)`, disable `allow_tf32`, fix `CUBLAS_WORKSPACE_CONFIG=:4096:8`, use greedy `num_beams=1, do_sample=False`, and diff live-container transcripts verbatim against cached validation transcripts before trusting scores.


---

## 4. Audio-LLM LoRA Model Soups & Phonetic/Subword CTC Ensembling

### 4.1 Specialized Audio-LLM Word ASR Under Tight GPU-Hour Caps
When decoding `100k–250k+` utterances in `~2 h` via vLLM/batched inference:
1. **Two-Stage LoRA Adapter → Full-Model Weight Soup (`1×` Inference Cost)**:
   - Score training transcripts with an auxiliary fast ASR model and construct **stratum-specific (e.g., age-bucket) CER/WER-filtered subsets** (over-aggressive clean-only filtering hurts noisy robustness; zero filtering leaves label garbage).
   - **Stage 1**: Average `~3` LoRA checkpoints within each run and merge into the base audio-LLM.
   - **Stage 2**: Average merged full weights across `4–18` diverse filtered-subset/seed runs to capture multi-model gains (and big noisy-WER drops) at **single-model inference latency**!
   - Also test **continued SFT at ultra-low LR (`~1e-6`)** and a **frozen-pretrained KL anchor** (`kl_alpha: 0.5 → 0.0` cosine) to protect noisy/OOD robustness during full fine-tuning.
2. **Serving & Data Hygiene**:
   - Split ultra-long clips (`>30–45 s`) into chunks (or route only `>30 s` audio to VAD fallback) with **duration-adaptive `max_new_tokens`**.
   - **Caution with duration-sorting under vLLM**: Sorting strictly by length groups the longest clips into one batch and can trigger mid-run OOM unless gated by `max_batch_duration`.
   - **Verify random noise aug strictly**: Naive additive random noise often **hurts both clean and noisy WER** when it mismatches real room/classroom acoustics.

### 4.2 Small-Vocab Phonetic / Subword CTC ASR (Full-FT, Precision & Reranking)
1. **Group CV Strictly by Speaker (`child_id` / `speaker_id`)**: Random splits leak speaker acoustics and wildly overstate gains; `StratifiedGroupKFold(speaker_id)` tracks Private LB tightly.
2. **Full Fine-Tuning & `FP16 + GradScaler` vs. `BF16`**:
   - Unlike word-level audio-LLMs (where LoRA souping excels), adapting an SSL speech encoder to a **brand-new phonetic/small-symbol CTC head** requires **full fine-tuning** (LoRA loses `~0.02` PER).
   - **Critical precision audit**: On SSL CTC encoders, benchmark **`FP16 + GradScaler` vs. `BF16`** — `BF16`'s lower mantissa precision can degrade CTC blank/token alignment by **up to `~0.03` PER**!
3. **Top-3 High-Leverage Training Tricks**:
   - **Concat Mix (`max_mix=4–8`)**: Concatenate short clips and target sequences (bounded by `audio_sec * label_units <= budget`, balancing in-domain vs. external corpora `50/50`) — frequently the single largest augmentation (`~−0.010` CER).
   - **4-Way CR-CTC Consistency + Dual-Backbone Hybrid**: Pair `CTCLoss(reduction="sum")` with multi-view KL consistency regularization (`~−0.015` CER); when fusing two SSL encoders, concatenate hidden states with **stochastic backbone drop** during training.
   - **Dual-Head Phonetic + Word-BPE CTC**: Attach an auxiliary **Word-BPE** CTC head (`weight ≈ 0.3`) for lexical regularization (beats dual *character* heads).
4. **Cross-Family Ensembling (Never Average Raw CTC Logits!)**:
   - Raw CTC logit averaging fails badly (`+0.10` PER) due to frame-alignment & blank calibration mismatches.
   - **Tier 1 (Strongest)**: Generate **top-`K` (`K=10`) N-best hypotheses** per model across orthogonal families (e.g., TDT/Conformer + SSL CTC), **cross-score every candidate with every model's CTC log-prob**, add pairwise edit-distance consensus + audio stats, and select via a **5-fold GBDT ranker (`CatBoost YetiRankPairwise`)** (beats pure MBR by `~0.004+` CER).
   - **Tier 2 (Training-Free)**: Per-model **MBR (`beam=50`)** → **char-level ROVER** (medoid backbone → edit-distance alignment → weighted char voting + strict-majority insertion), optionally boosting encoder-decoder models on short utterances (`len <= 10`). Note: ROVER/MBR only shines with **cross-family diversity**, and **KenLM** n-gram fusion on phonetic sequences can gain `−0.04` locally with **`0.00` LB gain** (always verify on unseen speakers!).


---

## 5. Multi-Channel Biomedical Time-Series (EEG) & Noisy Multi-Rater `KL` Divergence

When classifying physiological waveforms into **multi-rater soft vote distributions** under **KL divergence** where training mixes noisy low-vote rows (`1–9` raters) + shift duplicates while test is strictly high-vote (`>= 10`):
1. **Deduplicated Subject-Grouped High-Vote CV & 2-Stage Vote Curricula**:
   - Deduplicate shift-augmented/overlapping segments sharing identical labels back to unique anchor IDs, group strictly by **`subject/patient_id`**, and **validate exclusively on high-vote anchors (`>= 10` raters)**.
   - **Pre-normalization additive vote smoothing**: Add a tiny constant (e.g., `+0.02`) to each raw vote count ***before* normalizing to probabilities** — automatically regularizes noisy `1–3`-vote labels far more strongly than clean `15`-vote labels!
   - **2-stage training**: Pretrain on `> 1` vote (dropping single-rater `vote = 1`, weighting loss by `voters_num / K` or decaying low-vote weights over epochs) → fine-tune strictly on high-vote rows (`>= 6–10`) at `0.1×` LR. (Note: raw 1D models often tolerate low-vote data better than 2D spectrogram CNNs; **avoid pseudo-labeling** on noisy vote distributions.)
2. **Preserve Absolute Physical Amplitude & Anatomical Symmetry**:
   - **Drop per-sample and batch normalization on raw waveforms**: Z-scoring erases absolute voltage amplitude separating flat background from acute events (`~+0.02` worse KL!). Use **fixed physical clipping & scaling** (e.g., `clip(-A, A) / S`).
   - **Anatomically paired L/R channel ordering + L/R mirror augmentation**: Place mirrored Left and Right hemisphere bipolar pairs adjacent in the stacked image/tensor so 2D/3D CNN kernels directly detect lateralized asymmetry (`~−0.02` KL).
3. **Orthogonal 1D / 2D / 3D Representations & `entmax` Post-Processing**:
   - Blend **Superlet** scalograms (beats standard STFT) + full-band **CWT** (`0.5–40 Hz`, don't clip fast spikes at `20 Hz`!) + **zoomed scored-center MelSpecs** + **3D-CNN (`x3d`)** over `(channel, freq, time)` + **raw waveform reshaped into 2D** + **1D-CNN + `Squeezeformer`**.
   - **Replace `softmax` with slightly sparse `entmax` (`α ≈ 1.03`) at inference**: Under `KL(p || q)`, trimming tiny probability leakage onto zero-vote classes yields clean `~−0.004` KL gains on both CV and Private LB without extreme `log(0)` explosions (always verify `α` on high-vote OOF!).
