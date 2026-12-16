---
name: kaggle-audio-signal-playbook
description: >-
  Universal competitive audio, bioacoustics, source separation, OOD speech and
  phonetic CTC ASR, audio-LLM soups, dual-ASR fusion, and multi-channel
  biomedical signal (EEG) playbook. Use when building spectrogram SED, audio
  distillation, soft PL, multi-stem demixing, WER/CER/PER transcription, or
  noisy-rater KL-divergence EEG pipelines. Do not use for 2D/3D natural/medical
  images or tabular-only forecasting.
---

# Competitive Audio, Speech & Source Separation Playbook

A universal competitive workflow for multi-label audio, bioacoustics, speech ASR, source separation, and physiological waveform competitions. **Load only the matching reference below** — competition-specific constants stay in `Handbook/multimodal/`. *(**Core** = `≥ 2` comps; **Specialist** = `1`-comp/niche.)*

## Quick Regime Routing

| Regime / Metric | Tier | Open Reference | Avoid / Caveat |
| :--- | :---: | :--- | :--- |
| Bioacoustics SED, KD, capped soft PL, OpenVINO CPU | Core | [`audio_distillation_pl_serving.md`](./references/audio_distillation_pl_serving.md) (§1–4) | Don't raw-average probs across KD & native |
| OOD word ASR (`Whisper` + CTC + KenLM) | Core | [`audio_distillation_pl_serving.md`](./references/audio_distillation_pl_serving.md) (§5) | **Never average raw CTC logits** |
| Multi-stem source separation & noisy/bleed labels | Specialist | [`source_separation_and_dual_asr.md`](./references/source_separation_and_dual_asr.md) (§1–2) | Avoid absolute PE in dual-axis T-F blocks |
| Dual-ASR fusion for spoken tool agents | Specialist | [`source_separation_and_dual_asr.md`](./references/source_separation_and_dual_asr.md) (§3) | Verify `FP32` live vs. cached parity |
| Audio-LLM soups & phonetic/subword CTC ASR | Core | [`source_separation_and_dual_asr.md`](./references/source_separation_and_dual_asr.md) (§4) | LoRA wins word soups, **loses** phonetic CTC; test `FP16` vs `BF16` |
| Multi-channel EEG & noisy multi-rater `KL` div | Specialist | [`source_separation_and_dual_asr.md`](./references/source_separation_and_dual_asr.md) (§5) | **Drop per-sample/BN** on raw EEG (`+0.02` KL) |

---

## 1. Phase 1: Target-Domain Validation Under Capture Shift

Audio competitions routinely train on clean, isolated **focal recordings** while evaluating on noisy, overlapping, multi-source **long-form field recordings**:

1. **Validate Strictly on Target-Domain Recordings**:
   - Never rely solely on focal-clip CV to tune pseudo-labeling or post-processing.
   - Combine two complementary target-domain splits when labeled target recordings are scarce:
     - **Unseen-Site / Unseen-Session Holdout**: Hold out entire recording sites/devices to measure true spatial generalization.
     - **Greedy Rare-Class Coverage Split**: Maximize positive classes present in validation while keeping $\ge 1$ sample per class in train.
2. **Audit Zero-Shot / Zero-Focal Classes Early**:
   - Verify whether any target classes have zero samples in the primary training audio and exist *only* in target-domain recordings; isolate those classes for dedicated pseudo-labeling, sampling, or specialist heads.

---

## 2. Phase 2: Two-Pillar Modeling (Foundation Distillation + Zero-KD Diversity)

Refer to [`references/audio_distillation_pl_serving.md`](./references/audio_distillation_pl_serving.md) for implementations.

1. **Pillar 1 — Two-Phase Cosine Embedding Distillation into Fast SED CNNs**:
   - When a strong audio foundation model (e.g., `Perch`, `AudioProtoPNet`, `BEATs`) is too slow to ensemble directly under CPU limits, distill its embeddings into lightweight 2D spectrogram backbones (`ECA-NFNet-L0`, `EfficientNetV2-S`, `RegNetY`, `SEResNeXt26`, `HGNetV2`) topped with Sound Event Detection (**SED**) attention heads:
     - **Phase 1**: Train a linear projection head with **Cosine Embedding Loss** (outperforms MSE convergence) across focal + unlabeled field recordings; re-distill independently per backbone/seed to preserve diversity.
     - **Phase 2**: Fine-tune end-to-end with `CrossEntropy` / `BCE` / `Focal BCE` + iterative soft pseudo-labeling.
   - Distill from **multiple distinct foundation teachers** when available to decorrelate student representations.
2. **Pillar 2 — Deliberate Zero-KD Diversity + Native Foundation Anchor**:
   - Distillation raises correlation between students and the teacher. Always keep **non-distilled pretrained spectrogram CNNs/Swin models** trained with direct ranking/classification losses (`softAUC + 0.25 BCE`) so cross-family Spearman correlation stays low (`ρ ~ 0.4–0.6`).
   - Retain the **native foundation model** (or a lightweight probe/SSM on its embeddings) at `20%–40%` **rank-blended weight** so rare focal classes forgotten during pseudo-labeling remain protected.
3. **Hierarchical & Minority-Taxon Specialists**:
   - Train auxiliary **parent-hierarchy heads** (e.g., genus/group max-label SED spread back to child classes) and dedicated **minority-taxon specialists** when one macro group dominates training clips.

---

## 3. Phase 3: Domain-Shift-Safe Iterative Soft Pseudo-Labeling

Uncapped pseudo-labeling collapses distilled models and overfits Public LB. Enforce four guardrails:

1. **Non-Overlapping Batch Injectors with Label-Sum Capping**:
   - Mix labeled target recordings (`~15%–20%` of batch) and unlabeled pseudo-labeled recordings (`~20%–75%`) onto **non-overlapping focal samples**, and **cap/normalize each injected target's label sum** (e.g., `≤ 0.5` for labeled target chunks, `≤ 0.75` for pseudo-labeled chunks) so frequent background classes cannot hijack gradient mass.
2. **Inverse-Sqrt Site/Domain Balancing**:
   - Sample unlabeled recordings proportional to $1 / \sqrt{N_{\text{site}}}$ so dominant recording locations do not drown out minority habitats.
3. **Soft Probabilities + Confidence Gating + 2-Round Saturation Cap**:
   - Always use **soft probabilities** (never hard 0/1 thresholds) with precision-calibrated confidence gating (keep clips with $\max_c p_c \ge \tau_{\text{high}}$, zero tail noise $p_c < \tau_{\text{low}}$).
   - Monitor saturation tightly: **2–3 rounds** is usually optimal; audit whether raw clean models outperform over-iterated PL on unseen sites.
4. **Zero-Init Residual Co-Occurrence Adapter**:
   - As a low-risk alternative/complement to heavy PL, train a **zero-initialized residual class-interaction MLP strictly on clean unmixed target-domain labels** to capture real-world co-occurrence without corrupting backbone features.

---

## 4. Phase 4: Audio Frontends, Augmentations, Post-Processing & CPU Serving

1. **Coupled Mel-Spectrogram Frontends & Augmentations**:
   - Match the exact `(sr, n_fft, hop_length, n_mels, fmin, fmax, power)` of any pretrained audio checkpoint; diversify `n_mels` (`128` vs `192` vs `256`) across ensemble members.
   - Core augmentations: waveform **MixUp** (`p=0.5`), mild **SpecAugment**, and **`RandomFiltering`** (STFT → multi-band piecewise-linear EQ `[-20, 0]` dB → iSTFT) to simulate microphone/distance frequency roll-off.
2. **Per-Column Percentile Rank Blending & Temporal Context**:
   - Never average raw probabilities across foundation probes, distilled SED CNNs, and pure CNNs—always **percentile-rank normalize per class column** before blending.
   - **Recording-Level Anchoring & Class-Conditional Temporal Smoothing**:
     - Pull chunk scores gently toward the parent recording max (`file_max` / `top2_mean`), or feed all chunks of a full recording into a **2nd-stage BiGRU/LSTM sequence stacker**.
     - Match temporal smoothing width to event physics: wider kernels (`[0.33, 0.33, 0.33]`) for continuous/stationary sources vs. narrower kernels (`[0.2, 0.6, 0.2]`) for transient events, or uncertainty-adaptive blending `alpha = α_0 * (1 - max_prob)`.
     - **Caution on Site/Time Priors**: Shrink empirical priors with Bayesian smoothing `w = N / (N + K)` in logit space, and verify they still help once ensemble AUC exceeds `0.95` (priors often turn net-negative on ultra-strong models).
3. **Strict CPU Inference Engineering**:
   - Compile CNN/Swin branches into a **single shared-spectrogram OpenVINO IR graph** (raw waveform → 1 shared mel computation → parallel model branches → weighted output) to eliminate redundant CPU FFT/mel overhead.
   - Partition multi-vCPU budgets cleanly (e.g., **2 parallel lanes × 2 threads** running ONNX Runtime + OpenVINO concurrently) rather than letting one process thrash all cores.

---

## 5. Phase 5: Out-of-Domain Speech ASR (`Whisper` + CTC + KenLM)

When the task is sequence-to-sequence speech transcription (`WER`/`CER`) under read→spontaneous OOD shift (see Section 5 of [`references/audio_distillation_pl_serving.md`](./references/audio_distillation_pl_serving.md)):
1. **Iterative Transcript Cleaning & OOD Length Simulation**: Bootstrap clean-data filtering (`WER < 15%` for Whisper; `WER/MOS/chars-per-sec` for CTC), concatenate clips to match test utterance length, simulate `16k→8k→16k` telephony + reverb/music noise, and validate on a target-domain OOD set (not clean read speech).
2. **Custom Compact Whisper Tokenizers & Decoupled Punctuation**: Train a compact language-specific Whisper tokenizer (`~12k` vocab) on non-English scripts to unlock beam search inside tight GPU caps, use timestamp-advancing `>30s` decoding, and decouple speech recognition from a dedicated **Transformer token-classification punctuation restorer** (`-0.02` to `-0.035` WER).
3. **True CTC Ensembling & KenLM Hygiene**: Never average raw CTC logits directly (spike misalignment)—fuse via **frozen hidden-state concat → tiny Transformer+CTC head** or **multi-model N-best KenLM sentence rescoring**; prefer pruned **ARPA > `.bin`**, verify `</s>` EOS, flush logits to disk + call `decoder.cleanup()` against C++ RAM leaks, and avoid unconditional neural speech denoisers (distort phonemes).

---

## 6. Phase 6: Audio Source Separation, Noise-Robust Training & Dual-ASR Fusion

Refer to [`references/source_separation_and_dual_asr.md`](./references/source_separation_and_dual_asr.md) for implementations and details:
1. **Band-Split Dual-Axis RoPE Transformers & Fast ResUNets**: Use unequal non-overlapping subbands + alternating Time/Subband Transformers with **separate RoPE encoders** (never absolute PE, which collapses SDR by `3–4+ dB` across repeated transposed attention!), **FP32 `STFT`/`iSTFT`** inside FP16 AMP, and multi-resolution complex STFT + waveform MAE loss. For fast inference, pair with `TFC-TDF-ResUNet` (`InstanceNorm + GELU`, waveform L2, input skip-connection, train `6 s` → infer `24–48 s` overlap-add). Use FIFO loudness-gated (`> -50 dB`) remix pools, **phase-inversion TTA (`+x` / `-x`)**, high overlap (`50–95%`), cascaded residual subtraction, and **per-stem independent ensemble weights**.
2. **Noise- & Bleed-Robust Waveform Separation**: Match loss-quantile truncation to corruption physics — per-`(batch, stem)` (`q ∈ [0.33, 0.50)`) for sparse loud label noise vs. fine-grained `(batch, time)` (`q ≈ 0.90–0.95`) for continuous quiet bleeding. Purge noisy stems via **iterative single-stem energy-ratio filtering with an OOD pitch/tempo shift at filter time** (breaks training-set memorization; **filter > redistribute**!), and combine with Mixture Consistency, MixIT, and Mean Teacher EMA. Do not validate on corrupted labels.
3. **Complementary Dual-ASR Fusion & Parity**: Run an **oracle per-utterance min-WER check** before discarding a weaker secondary ASR (often complements native RNN-T on code-switched foreign words and proper names). Pair CPU ONNX RNN-T (multi-seed weight soup + contextual hotwords) with GPU Whisper using **agreement-or-dual Levenshtein rendering** (late fusion) or **N-best context rewriter + raw spans** (early fusion). Pin **`FP32` + deterministic algorithms + TF32 off** and diff live-container transcripts against cached validation transcripts to eliminate precision drift.

---

## 7. Universal Audio Anti-Patterns

- **Heavy Vision Transformers (`ViT`, `ConvNeXt-Large`, `PaSST`) under tight CPU caps**: Poor accuracy-per-CPU-second compared to OpenVINO-compiled `EffNetV2-S`, `ECA-NFNet-L0`, `RegNetY`, `SEResNeXt26`.
- **Unfiltered massive external audio dumps**: Domain/microphone mismatch and unverified taxonomy synonyms silently corrupt calibration; audit label joins and cap per-class external volume.
- **Applying identical post-processing blindly across all model families**: Tune smoothing and calibration separately per model family on target-domain CV.
- **Unconditional neural speech enhancement/denoising (`DeepFilterNet`, `CleanUNet`)**: Frequently distorts human speech phonemes and degrades ASR WER unless gated conditionally.
- **Absolute PE in dual-axis T-F Transformers & redistributing noisy stem bleed**: Causes massive SDR collapse and injects round-1 separation artifacts.
- **Assuming cached ASR transcripts match live BF16/FP16 container decoding**: Always verify verbatim transcript parity in `FP32` deterministic mode.

---

## 8. References & Case Studies
- [Cosine Embedding Distillation, Capped Soft PL, Rank Blending, Shared-Mel OpenVINO & OOD Speech ASR](./references/audio_distillation_pl_serving.md)
- [Audio Source Separation, Dual-ASR Fusion, Audio-LLM Soups, Phonetic CTC & EEG `KL`](./references/source_separation_and_dual_asr.md)
- Case Studies: [`BirdCLEF+ 2026`](../../../Handbook/multimodal/birdclef-2026.md) · [`Bengali.AI Speech ASR`](../../../Handbook/multimodal/bengaliai-speech-asr.md) · [`SDX'23 Music Demixing`](../../../Handbook/multimodal/sound-demixing-challenge-2023.md) · [`ZAIC 2026 LifeMate`](../../../Handbook/multimodal/zaic-2026-lifemate.md) · [`On Top of Pasketti (ASR)`](../../../Handbook/multimodal/drivendata-on-top-of-pasketti.md) · [`HMS EEG`](../../../Handbook/multimodal/hms-harmful-brain-activity-classification.md)
