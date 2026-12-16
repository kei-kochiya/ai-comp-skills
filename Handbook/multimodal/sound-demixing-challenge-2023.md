# Sound Demixing Challenge 2023 (SDX'23 — MDX): Top Solutions & Source Separation Post-Mortem

> **Competition**: [Sound Demixing Challenge 2023 — Music Demixing Track (MDX'23)](https://www.aicrowd.com/challenges/sound-demixing-challenge-2023/) (Organized by Sony / Moises; Warm-up Dec 8, 2022; Phase I Jan 23 – Mar 6, 2023; Phase II Mar 6 – May 8, 2023; \$32,000 MDX prize pool — \$10k per leaderboard + \$2k listening test; \$42,000 combined with CDX'23)  
> **Platform**: AIcrowd *(note: overview paper `arXiv:2308.06979` omits exact registered team count; top-5 alone logged hundreds of GitLab container submissions across the 3 leaderboards)*  
> **Track**: Audio Source Separation (4-stem `44.1 kHz` stereo: `vocals`, `bass`, `drums`, `other`, $x = s_V + s_B + s_D + s_O$), Noise- & Bleed-Robust Training, and Perceptual Evaluation  
> **Evaluation Protocol**: Hidden `MDXDB21` test set (`27` scored songs; Phase I showed `9`, Phase II showed `18`, Final scored all `27`; up to `3` manually selected final submissions per team/leaderboard). **3 Leaderboards**: **A (`LabelNoise`)** — restricted to `SDXDB23_LabelNoise` (`203` corrupted Moises songs); **B (`Bleeding`)** — restricted to `SDXDB23_Bleeding` (`203` bleed-corrupted songs); **C (`Standard`)** — unrestricted training data.  
> **Evaluation Metric**: Mean **Global SDR (dB)** across 4 stems, averaged over the 27 test songs (plus a `583`-comparison human TrueSkill listening test on Standard top-3):
> $$\mathrm{SDR} = \frac{1}{4} \sum_{c \in \{V, B, D, O\}} 10 \log_{10} \frac{\sum_n \|s_c(n)\|_2^2}{\sum_n \|s_c(n) - \hat{s}_c(n)\|_2^2}$$

---

## 1. Official Final Leaderboards (`arXiv:2308.06979` Tables 1–3)

### Leaderboard A — Label Noise (Restricted to `SDXDB23_LabelNoise`, 203 songs)

| Rank | Participant | Prize | Mean SDR | Bass | Drums | Other | Vocals | Core Method |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 🥇 **1st** | **CCOM** *(Y. Dong, X. Zhang, J. Liu)* | 1st | **7.46** | **8.12** | **7.99** | **5.34** | **8.37** | `HTDemucs` + loss truncation → **2 rounds of single-stem `≥ 20 dB` energy-ratio filtering with OOD `+6 st / 2× speed` shift** (`519/812` clean stems) |
| 🥈 **2nd** | **subatomicseer** *(N. Goswami, T. Harada)* | 2nd | **6.60** | 6.67 | 7.03 | 4.61 | 8.07 | `WHTDemucs` (Wavelet+STFT+Wave) + `DTUNet` + `BSRNN` on `SDR > 9 dB` self-filtered stems; Mixture Consistency + MixIT + Mean Teacher EMA |
| 🥉 **3rd** | **kuielab** *(M. Kim, J. H. Lee, S. Jung)* | 3rd | **6.51** | 6.71 | 6.71 | 4.82 | 7.82 | `3×` seed `TFC-TDF-UNet v3` + **per-`(batch, class)` `q ∈ [1/3, 1/2)` loss masking** (drops `4/6` highest-loss chunks) |
| 4th | `aim-less` | — | 6.44 | 6.75 | 7.19 | 4.56 | 7.28 | — |
| 5th | `yang_tong` | — | 6.33 | 6.29 | 7.46 | 3.94 | 7.65 | — |
| *Base* | `Demucs` / `MDX-Net` / `UMX` | — | `4.84` / `3.49` / `3.01` | — | — | — | — | Non-robust baselines |

### Leaderboard B — Bleeding (Restricted to `SDXDB23_Bleeding`, 203 songs)

| Rank | Participant | Prize | Mean SDR | Bass | Drums | Other | Vocals | Core Method |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 🥇 **1st** | **kuielab** | 1st | **6.58** | **6.98** | 6.65 | **4.96** | **7.74** | `3×` seed `TFC-TDF-UNet v3` + **fine-grained `(batch, time)` `q=0.93` loss masking** (drops top `7%` frames) |
| 🥈 **2nd** | **ZFTurbo** | 2nd | **6.38** | 6.94 | **6.86** | 4.62 | 7.12 | Robustly trained ensemble |
| 🥉 **3rd** | **subatomicseer** | 3rd | **6.31** | 6.33 | **6.86** | 4.59 | 7.47 | `WHTDemucs` (Mean Teacher V1, `5.86`) + `DTUNet` (Mean Teacher V2, `5.62`) blend (`+0.45 dB`!) |
| 4th | **CCOM** | — | 6.20 | 6.34 | 6.32 | 4.28 | 7.87 | `HTDemucs` + loss truncation |
| *Base* | `Demucs` / `UMX` / `MDX-Net` | — | `5.33` / `3.61` / `3.56` | — | — | — | — | Non-robust baselines |

### Leaderboard C — Standard (Unrestricted Data) & Listening Test

| Rank | Participant | Prize | Mean SDR | Bass | Drums | Other | Vocals | TrueSkill (`μ ± σ`) | Core Method |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 🥇 **1st** | **SAMI-ByteDance** | *(ineligible)* | **9.97** | **11.15** | **10.27** | **7.08** | **11.36** | `24.011 ± 0.779` (#3) | **`BS-RoFormer`** (`L=12, D=384, 93.4M`, `MUSDB18-HQ + 450` in-house songs) for V/B/D + residual `other = mix - V - B - D` |
| 🥈 **2nd** | **ZFTurbo** *(R. Solovyev et al.)* | **1st** | **9.26** | 9.94 | 9.53 | 7.05 | 10.51 | `24.362 ± 0.779` (#2) | Zero-training **MVSep** blend: 3-model vocals → **subtract vocals** → 4× `HTDemucs` + **phase-inversion TTA** + high overlap (`0.95`) |
| 🥉 **3rd** | **kimberley_jensen** | **2nd** | **9.18** | 10.06 | 9.47 | 6.80 | 10.40 | **`24.793 ± 0.779` (#1)** | Ensemble *(draw prob `0.975–0.981` across top-3 → \$2k listening prize split equally)* |
| 4th | **kuielab** | **3rd** | **8.97** | 9.72 | 9.43 | 6.72 | 10.01 | — | `hdemucs_mmi` + `htdemucs_ft` + `3× TFC-TDF-UNet v3` (trained on `150` `MUSDB18-HQ` songs) |
| *Base* | `UMX-L` / `X-UMX-M` / `BSRNN` | — | `6.52` / `6.30` / `6.14` | — | — | — | — | — | Public baselines |

*(Note: Prize eligibility required disclosing solution/data per challenge rules, so `ZFTurbo`, `kimberley_jensen`, and `kuielab` claimed 1st–3rd cash prizes on Standard while `SAMI-ByteDance` won overall SDR by **`+0.71 dB`** — and **`+0.93 dB`** across the 3 directly modeled stems V/B/D!)*

---

## 2. Core Winning Breakthroughs

### 2.1 `BS-RoFormer` — Band-Split Dual-Axis RoPE Transformer (`SAMI-ByteDance`, `9.97 dB`; `arXiv:2309.02612`)
1. **Unequal Non-Overlapping Subband Projection**: Compute complex STFT (`n_fft=2048`, Hann window, `10 ms` hop) and split `44.1 kHz` spectrum into **`62` uneven subbands** (`2` bins/band `<1 kHz`, `4` for `1–2 kHz`, `12` for `2–4 kHz`, `24` for `4–8 kHz`, `48` for `8–16 kHz`, rest split into `2` bands). Project each subband independently with `RMSNorm → Linear` to $D = 384$, outputting **complex Ideal Ratio Masks (cIRMs)** via `RMSNorm → Linear → Tanh → Linear → GLU` (`2×C` real/imag channels), then $\hat{Y} = \hat{M} \odot X$ → `iSTFT`.
2. **Separate Time & Subband RoPE Is Make-or-Break (`+4.02 dB`!)**: Alternate inner-band `Time-Transformer` (`(B×N)×T×D`) and inter-band `Subband-Transformer` (`(B×T)×N×D`), each with its **own RoPE encoder** (`L=12`, 8 heads, FlashAttention, `RMSNorm + GELU`, `EMA=0.999`, `AdamW lr=5e-4`, `×0.9` every 40k steps). On `MUSDB18-HQ` (`L=6`, zero extra data), replacing RoPE with learnable absolute positional embeddings **collapsed median cSDR from `9.80 dB → 5.78 dB`** (drums **`9.49 → 3.08 dB`**!) because repeated transposed self-attention destroys additive absolute-PE norm scaling.
3. **FP32 STFT/iSTFT Inside FP16 AMP + Multi-Resolution Complex Loss**:
   $$\mathcal{L} = \|y - \hat{y}\|_1 + \sum_{s=0}^{4} \|Y^{(s)} - \hat{Y}^{(s)}\|_1, \qquad \text{windows} = [4096, 2048, 1024, 512, 256],\; \text{hop} = 147$$
   Keep `STFT` and `iSTFT` strictly in **FP32** while running Transformer blocks in FP16 with gradient checkpointing.
4. **FIFO Loudness-Gated Remix Pool & Residual Stem Subtraction**:
   - Maintain a FIFO pool of `512` `8 s` segments per stem filtered to loudness **`> -50 dB`**. Sample random 4-stem cross-song tuples, apply `±3 dB` random gain and `10%` silence replacement, and sum linearly.
   - Train 3 specialist models (`vocals`, `bass`, `drums`) and compute `other = mix - vocals - bass - drums` in the time domain.
   - **Deframing (`4 s` hop on `8 s` windows)**: `Overlap-Average (OA)` beat `Truncate-and-Concat (TC)` (`9.80` vs. `9.76 dB`, smoother listening, though `TC` slightly edged vocals `10.68` vs. `10.66`).

### 2.2 Noise- & Bleed-Robust Training (`CCOM` #1 LB-A, `kuielab` #1 LB-B, `subatomicseer` #2/#3)
1. **Loss-Quantile Truncation Matched to Noise Structure (`kuielab`, `arXiv:2306.09382`)**:
   - Listening forensics: `LabelNoise` swaps/adds **one** loud wrong instrument (`loudness ≈ clean`), so some random `6 s` chunks are clean; `Bleeding` leaks **all** other instruments quietly throughout, so clean full chunks are rare.
   - **LB-A (`LabelNoise`)**: Discard per-`(batch, class)` elements above the `q`-quantile of waveform L2 loss (`q ∈ [1/3, 1/2)`, dropping `4` of `6` chunks!) → single-model SDR **`5.05 → 6.26 dB` (`+1.21 dB`)**.
   - **LB-B (`Bleeding`)**: Compute quantile along **`(batch, time)`** with `q = 0.93` (drop top `7%` frames) → single-model SDR **`5.80 → 6.22 dB` (`+0.42 dB`)**.
2. **Iterative Single-Stem Energy-Ratio Filtering with OOD Anti-Memorization Shift (`CCOM`, `+2.50 dB` total!)**:
   - Running a model back over the noisy stems it trained on risks **memorizing the wrong stem**. `CCOM` defeated memorization in **two** ways: (a) feed **individual stems** instead of mixtures, and (b) apply an **out-of-distribution pitch/tempo shift strictly at filtering time** (`+6 semitones` & **`2× speed`**, vs. `±2 semitones` & `±12%` tempo during training!).
   - Keep a stem iff predicted energy of its claimed class is **`≥ 20 dB` above** every other stem estimate (`517/812` kept round 1, `~36%` purged; `519/812` round 2).
   - **Progression (`HTDemucs`)**: Baseline **`4.96 dB`** → `+ loss truncation` **`6.26 dB`** (`+1.30`) → `+ 1st filtered retrain` **`6.89 dB`** (`+0.63`) → `+ 2nd filtered FT` **`7.46 dB`** (`+0.57` — **`+0.86 dB`** over #2!).
3. **`TFC-TDF-UNet v3` Architecture Upgrades (`kuielab`, `7.03 → 7.90 dB` @ `15.0×` real-time, `8.04 dB` w/ OA)**:
   - ResUNet + TDF block in every residual block; `4` channel-wise sub-bands (`n_fft=8192/12288`, `4096` freq bins); **single multi-target 4-stem model** (faster + better than 4 separate); **`InstanceNorm + GELU`** replacing `BatchNorm + ReLU`; **waveform L2** replacing L1; **input skip-connection** concatenating the raw input spectrogram right before the final conv. Train on `6 s` chunks, infer on **`24–48 s`** chunks with `8×` overlap-add!
4. **Mixture Consistency + MixIT + Mean Teacher EMA (`subatomicseer`)**:
   - Combine L1 + **Mixture Consistency loss** (prevents silence collapse) + **MixIT** (random pairwise sub-mixes) + **Mean Teacher EMA** (V1: mix EMA outputs of noisy stems after 30k steps; V2: EMA output on mixture after 75k steps). Filter individual stems at **`SDR > 9 dB`** for a clean-subset `BSRNN`.

### 2.3 Zero-Training Ensemble & TTA Engineering (`ZFTurbo`, #2 / 1st Prize `9.26 dB`)
- **Cascaded residual extraction**: First blend 3 vocal models (`UVR-MDX1` + `mix - UVR-MDX2_instrumental` + `HTDemucs`) in the time domain; **subtract vocals from the original mixture** to form a vocal-free instrumental; feed that cleaner instrumental into `4× HTDemucs` (`ft`, base, `6s`, `mmi`) to extract bass, drums, and other.
- **Phase-inversion TTA**: Separate both `+x` and `-x`, negate `-x`'s output back, and average.
- **Per-stem independent weight optimization** on an external benchmark (`MultiSong`, 100 tracks) — the optimal ensemble for vocals differs from drums/bass/other.
- **Shift + overlap scaling (`HTDemucs` Table 5)**: `(2 shifts, 0.50 overlap) = 9.43` → `(4, 0.75) = 9.47` → `(1, 0.95) = 9.48` → `(10, 0.95) = 9.49 dB` (high overlap mattered more than large shift count!).

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Absolute PE instead of RoPE in `BS-RoFormer`** (`SAMI-ByteDance`) | **`9.80 → 5.78 dB`** (`-4.02 dB`; drums `-6.41 dB`!) | Repeated transposed attention across time and subband axes destroys additive absolute-PE norm scales and slows convergence `> 2×`. |
| **Redistributing vs. filtering noisy stems (organizer Table 4)** | `LabelNoise`: filtered **`3.90`** vs. redistributed `3.44`; `Bleeding`: **`4.09`** vs. `3.59`; clean `MoisesDB`: **`4.46`** vs. **`4.27` (`-0.16 dB`!)** | Redistributing model-predicted bleed onto other stems injects round-1 separation artifacts even on clean data; **filtering** consistently won. |
| **Holding out a noisy validation split on `LB-A/B`** (`kuielab`) | Did not generalize to clean test SDR | Corrupted validation labels reward reproducing label noise/bleeding; build a clean external proxy benchmark (`ZFTurbo` `MultiSong`) or monitor loss-truncated behavior. |
| **Optimizing SDR alone for perceptual quality (`> 9 dB`)** | `SAMI-ByteDance` (`9.97 dB`) ranked `#3` in TrueSkill (`24.011`) behind `kimberley_jensen` (`9.18 dB`, `24.793`) | Above `~9 dB`, global SDR no longer separates human preference cleanly (draw prob `~0.98`; producers preferred smoother CNN hybrids while musicians/educators preferred sharper `BS-RoFormer`). |

---

## 4. Verified Primary Sources
- **Official Overview Paper**: Fabbro et al., *The Sound Demixing Challenge 2023 – Music Demixing Track* ([arXiv:2308.06979](https://arxiv.org/abs/2308.06979))
- **1st Place Standard (`SAMI-ByteDance`)**: Lu et al., *Music Source Separation with Band-Split RoPE Transformer* ([arXiv:2309.02612](https://arxiv.org/abs/2309.02612))
- **1st Place Bleeding / 3rd LabelNoise / 4th Standard (`kuielab`)**: Kim, Lee & Jung, *TFC-TDF-UNet v3* ([arXiv:2306.09382](https://arxiv.org/abs/2306.09382)) · [GitHub (`kuielab/sdx23`)](https://github.com/kuielab/sdx23)
- **Official Challenge Page**: [AIcrowd Sound Demixing Challenge 2023](https://www.aicrowd.com/challenges/sound-demixing-challenge-2023/)
