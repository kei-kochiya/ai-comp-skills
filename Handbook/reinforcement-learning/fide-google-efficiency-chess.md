# FIDE & Google Efficient Chess AI Challenge: `64 KiB` NNUE & Ultra-Low-RAM Search Post-Mortem

> **Competition**: [FIDE & Google Efficient Chess AI Challenge](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge) *(Kaggle Simulation; deadline Feb 11, 2025; final games ran through Mar 6, 2025; closed Mar 7, 2025)*  
> **Platform**: Kaggle *(Simulation)*  
> **Participation & Prize**: **`1,120` teams** (`5,203` entrants, `1,275` participants, `1,902` submissions) · **`$50,000`** prize pool (`$15k / $10k / $10k / $10k / $5k`)  
> **Track**: Extreme Edge Compression (`64 KiB` compressed!), Ultra-Low-RAM C/C++ Search (`5 MiB`), Tiny `NNUE` Quantization/Weight-Sharing, Short-Time-Control (`STC`) Tuning & Compiler Binary Minimization  
> **Hardware & Submission Contract**:
> - **Compressed archive cap**: **`64 KiB`** max (`.tar.gz` — **engine binary + NNUE weights + Python wrapper combined!**)
> - **RAM cap**: **`5 MiB`** *(soft/gradient enforced; error rates spike near limit!)*
> - **CPU**: **`1` dedicated `2.20 GHz` core**
> - **Time control**: **`10 s` + `0.1 s` Simple Delay** *(unused delay not banked)*; paired color-swapped games; threefold repetition & 50-move auto-draw.  
> **Evaluation Metric**: Gaussian skill rating $N(\mu, \sigma^2)$ ↑ updated via live win/loss/draw simulation matches *(single final ladder; no Public/Private split)*.

---

## 1. Official Final Top-5 Leaderboard

| Rank | Team / Winner | Rating ↑ | Base Engine & RAM Budget | NNUE / Evaluator Architecture | Primary Source |
| :---: | :--- | :---: | :--- | :--- | :--- |
| 🥇 **1st** | **`linrock`** | **`2055.7`** | Stripped **`Cfish`** (`896 KB` TT, pondering) | Dual-perspective `768hm → 64 → 1` (`~20 KB` weights, `8`-bit per-piece LUTs) | [Writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/linrock-my-solution-cfish-nnue-data-1st) · [GitHub (`minifish`)](https://github.com/linrock/minifish) |
| 🥈 **2nd** | **`Approvers`** | `2053.9` | Stripped **`Cfish`** + `4` STC search mods | `(768×1hm → 64)×1 → 1×8` SCReLU (`704` active inputs, `8` output buckets) | [Writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/approvers-approvers-submission-2nd) · [GitHub](https://github.com/peregrineshahin/Approvers) |
| 🥉 **3rd** | **`Fix the bugs?`** | `2041.2` | Stripped **`Cfish`** (`768 KB` TT, `avx2-bitboards`) | Dual-FT NNUE (`704` PSQBB + king/pawn FT) + pairwise mul + `8`-bucket MLP (`~48 KB`) | [Writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/fix-the-bugs-fix-the-bugs-solution-write-up-3rd) · [GitHub (`KaggleFish`)](https://github.com/AndyGrant/KaggleFish) |
| **4th** | **`nagiss`** | `1963.9` | Stripped **`Stockfish 16`** HCE (`1 MiB` TT) | `0.5×` residual 3-layer MLP (`2,489` params, SIMD-packed) on `NNUE − HCE` | [Writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/nagiss-4th-place-solution) |
| **5th** | **`A`** *(Rafbill)* | `1957.6` | Modified **`Obsidian`** `.so` (`ctypes`, no ponder) | `768 → 128×2 → 16 → 32 → 1` with **symmetric `[A B; B A]` weight sharing** | [Writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/a-my-solution-5th-place) |

*(Notice the massive **`+77.3` Elo cliff** between #1–#3 [`Cfish` + full NNUE, `2041–2056`] and #4 [HCE + tiny residual MLP, `1963.9`]! In `80k` local control games by `Approvers`, the Top 3 were within `~4` Elo of each other: `linrock vs Approvers = −3.95 ± 1.90`, `Fix the bugs? vs Approvers = −3.43 ± 1.97`, and `Approvers` sat only **`−189.7 ± 8.4` Elo** behind full Stockfish `fa6c30af` — inside **`64 KiB`**!)*

---

## 2. Core Winning Breakthroughs

### 2.1 Weak-to-Strong Data Curriculum & Filtering (`+100` Elo, `linrock` #1)
- Data quality beat raw network size: **clean, diverse training data yielded `+100` Elo over HCE even without incremental NNUE updates!**
- **2-stage curriculum (`bullet` trainer + `Primer` filter, #1)**:
  1. Stage 1: `100` superbatches (`10B` positions) from **Stockfish 5k-node** self-play.
  2. Stage 2: `120` superbatches (`12B` positions) from **Lc0 `T77/T79`** nets (`Q + WDL` targets).
  - Flattened piece-count distribution; skipped tactical captures (`SEE >= 0`) and first `28` opening plies.
- **`Approvers` (#2)**: `3`-stage `Bullet` training + **`~20M` OpenBench SPSA games**; `8` output buckets indexed by `(piece_count - 2) / 4`.
- **`Fix the bugs?` (#3)**: `2`-stage training (`50/50` eval/WDL → pure WDL on Ethereal self-play) + **`~38M` OpenBench games**; **`SPSA` directly on `L1/L2/L3` weights**!
- **`nagiss` (#4 — residual shrinkage)**: Adding `1.0×` of a `2,489`-param MLP trained on `NNUE − HCE` MSE gained **`< +10` Elo**, whereas scaling to **`0.5×`** jumped to **`+30` Elo**!

### 2.2 Compression-Aware Quantization & Structural Weight Sharing (`#1–#3`, `#5`)
Every single saved byte bought extra search code or hidden neurons:
1. **Prune impossible input states (`768 → 704`, #1, #2, #3)**: Zero/remove illegal pawns on ranks `1` and `8` and mirrored king-file columns (`-64` inputs) for better `LZMA`/`7z` compressibility.
2. **Transpose feature-transformer weights (`#1`, `#3`)**: Transposing aligns similarly scaled weights of adjacent squares/pieces into contiguous byte strides, dramatically boosting entropy coders (`xz`/`7z`).
3. **Per-piece 8-bit codebook LUTs (`linrock`, #1)**: With `QA=101, QB=160`, mapped `<= 256` unique 16-bit weights *per piece type* (clustering `~300` queen weights down to `<= 256`) into **8-bit indices + compact C++ lookup tables** → **`~20 KB`** compressed NNUE!
4. **Symmetric block weight-sharing (`A`, #5)**: Partitioned mirrored file pairs (`A–D` vs. `E–H`) into a `[A B; B A]` block matrix, storing a `768 × 128` feature transformer as **`768 × 64`** (`2×` smaller, stronger than `768 → 64` yet weaker than unconstrained `768 × 128`).
5. **Double-layer / stronger inner compression (`#1`, `#3`)**: Because Kaggle forced `.tar.gz` (`gzip`), winners put **`xz` (`lzma`, #3)** or **`7z` (#1)** *inside* a `zopfli`-compressed `.tar.gz` and decompressed at startup from a `python-minifier`-shrunk `main.py`!

### 2.3 Compiler Binary Minimization & Ultra-Low-RAM `5 MiB` Hygiene (`#1–#5`)
- **Drop heavy standard libraries (`#2`, `#3`, `#4`)**: Completely stripping **`libm`**, **`libpthread`**, and especially **`libstdc++`** *(which was **not** preloaded in the container unlike `glibc`, causing `nagiss` RAM/timeout penalties!)* saved both binary size and resident memory.
- **Cold-function `clang` size flags (`#2`, `#3`)**: Switched `gcc → clang` (`-fno-unwind-tables -fno-asynchronous-unwind-tables -fvisibility=hidden`), tagging **non-hot functions only** with `__attribute__((minsize, cold))` and `section(".text.small")` + disabling `#pragma` loop unrolling (keeping hot search/eval loops fast while shrinking cold parsing/init code!).
- **C over C++ (`Cfish`) + shared-library loading (`#5`)**: `Cfish` (pure C port of Stockfish) dominated #1–#3; `A` (#5) compiled `Obsidian` as a `.so` loaded directly by Python (`~25 KB` excl. NNUE, sharing stack, zero subprocess overhead); `#3` saved **`~200 KB` RAM** via `avx2-bitboards`.
- **Pondering & STC search heuristics (`#1`, `#2`, `#3`)**:
  - Single-threaded `stdin` pondering (#1, #3) used opponent clock time; `#1` scaled `optimumTime` from `+1/4×` to `+1/3×` / `+2/5×`; `#2` added 4 STC-specific rules (skipping odd root depths, STC fail-high handling, quiescence-search time check, sudden-death move-to-go).
  - **OpenBench SPRT Elo ablations (`Fix the bugs?`, #3)**: Pawn correction history **`+11`**, non-pawn correction history **`+11`**, prior counter-move bonus **`+9`**, deeper LMR **`+7`**, minor/major correction history **`+6`**, counter correction history **`+6`**, fail-soft/fail-hard mixing **`+6`**, depth-based counter-move pruning **`+2`**, doubling TT `768 KB → 1.5 MB` **`+14` Elo** *(deliberately omitted for `5 MiB` RAM safety!)*.

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Pushing transposition table (`TT`) close to `5 MiB` cap** (#1, #3) | `#1`'s `896 KB` TT hit **`3–4%` RAM error losses** (worsened by post-deadline env change); `#3` skipped a **`+14` Elo** TT doubling to stay at `768 KB` | Under soft/gradient RAM enforcement, rare RSS spikes cause instant forfeit losses (`-1` full game), wiping out tiny Elo gains. |
| **Training from scratch on strongest data / larger Lc0 nets** (#1, #3) | Worse than **weak-to-strong curriculum** (`SF 5k → Lc0 T77/T79`); distillation & staged prune+retrain failed to beat Ethereal baseline at `~48 KB` (#3) | Tiny `64`-neuron NNUEs lack capacity to fit hyper-sharp tactical evaluations from massive nets directly; smoother weak-to-strong targets optimize far better. |
| **Copying VVLTC (long time-control) search tweaks blindly to `10 s` STC** (#2) | Failed unless all search hyperparameters were **retuned around STC** | Node depth is shallow (`10 s` + tiny TT); late-game/deep-search pruning triggers too early at STC. |
| **Unchecked inner `7z` & `libstdc++`** (#3, #4) | `7z` decompression failed in Kaggle env for #3 (switched to `xz`); `libstdc++` caused memory/timeout issues (#4) | Always verify exact container binaries and preloaded `.so` RSS overhead early! |
| **Adding `1.0×` vs. `0.5×` residual MLP on HCE** (#4) | `< +10` Elo vs. **`+30` Elo** | Shrinkage regularizes noisy tiny-net residuals blended onto mature hand-crafted heuristics. |
| **`LEB128` weight encoding** (#1) | Did not compress enough vs. per-piece 8-bit codebook LUTs + `7z` | Variable-length varints disrupt byte-aligned patterns exploited by `LZMA`. |

---

## 4. Verified Primary Sources
- **Competition**: [Kaggle — FIDE & Google Efficient Chess AI Challenge](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge)
- **1st (`linrock`)**: [Writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/linrock-my-solution-cfish-nnue-data-1st) · [GitHub (`linrock/minifish`)](https://github.com/linrock/minifish)
- **2nd (`Approvers`)**: [Writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/approvers-approvers-submission-2nd) · [GitHub (`peregrineshahin/Approvers`)](https://github.com/peregrineshahin/Approvers)
- **3rd (`Fix the bugs?`)**: [Writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/fix-the-bugs-fix-the-bugs-solution-write-up-3rd) · [GitHub (`AndyGrant/KaggleFish`)](https://github.com/AndyGrant/KaggleFish)
- **4th (`nagiss`)**: [Writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/nagiss-4th-place-solution)
- **5th (`A`)**: [Writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/a-my-solution-5th-place)
