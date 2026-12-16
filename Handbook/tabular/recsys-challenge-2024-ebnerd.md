# ACM RecSys Challenge 2024 (Ekstra Bladet / EB-NeRD): News RecSys & Temporal Leakage Post-Mortem

> **Competition**: [ACM RecSys Challenge 2024 — Ekstra Bladet News Recommendation](https://recsys.eb.dk/) *(ACM RecSys '24, Oct 14–18, 2024, Bari, Italy; organized by Ekstra Bladet / JP/Politikens Media Group)*  
> **Platform**: ACM RecSys / Codabench  
> **Participation**: **`145` teams** (`11` academic) · **`202` active participants** · **`774` submissions**  
> **Track**: News Session/Impression Ranking, Severe Item Cold-Start, Temporal Popularity Forensics & Accuracy-vs.-Editorial-Values Evaluation  
> **Dataset (`EB-NeRD`)**: **`1,103,602` unique users**, **`125,541` Danish news articles**, and **`37,966,985` impression logs** over **`6` weeks (`Apr 27 – Jun 8, 2023`)** *(active users had `5–1,000` clicks during `May 18 – Jun 8, 2023`)*. Each split pairs a **`7`-day** impression log with **`21`-day** prior click history. The hidden test set also inserts **`200,000` manufactured impressions** over **`250` newly published articles** purely for beyond-accuracy auditing.  
> **Evaluation Metrics**:
> - *Accuracy (impression-level mean)*: **AUC** (primary rank), **MRR**, **nDCG@5**, **nDCG@10**.
> - *Beyond-Accuracy (top-`5` of `250` manufactured candidates, logged for editorial audit)*: Intralist Diversity (**DIV**), Serendipity (**SER**), Novelty (**NOV**), Coverage (**COV %**), and category mix (incl. Auto-generated **AG %**).

---

## 1. Official Final Leaderboard (`arXiv:2409.20483` Table 2)

| Rank | Team | AUC ↑ | MRR | nDCG@5 | nDCG@10 | DIV | NOV | COV (`%`) | News (`NW%`) | Ent. (`EN%`) | Auto-Gen (`AG%`) | Primary Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 🥇 **1st** | **`:D`** | **`89.24`** | **`73.27`** | **`79.05`** | **`79.85`** | `0.77` | `3.70` | **`63.2%`** | `41.6%` | `4.5%` | **`0.0%`** | [GitHub (`k-fujikawa`)](https://github.com/k-fujikawa/recsys-challenge-2024-1st-place) |
| 🥈 **2nd** | **`BlackPearl`** | `88.15` | `71.44` | `77.44` | `78.44` | `0.69` | `4.93` | `32.0%` | `4.2%` | `36.4%` | `5.0%` | [GitHub (`BlackPearl-Lab`)](https://github.com/BlackPearl-Lab/RecSys-Challenge-2024-2nd-Solution) |
| 🥉 **3rd** | **`Tom3TK`** | `87.07` | `70.22` | `76.26` | `77.46` | `0.71` | `4.77` | `61.2%` | `10.6%` | `22.3%` | `0.5%` | Overview paper |
| **4th** | `axi2017` | `86.92` | `69.84` | `76.06` | `77.21` | `0.62` | `9.93` | `40.0%` | `2.5%` | `12.8%` | `34.8%` | — |
| **5th** | `hrec` | `86.67` | `68.21` | `74.63` | `75.88` | `0.76` | `11.20` | `21.6%` | `28.3%` | `0.3%` | **`50.1%`** | — |
| 🎓 **1st Acad.** | **`FeatureSalad`** *(PoliMi)* | `85.13` | `66.58` | `73.16` | `74.66` | — | — | — | — | — | — | [GitHub (`remaplab`)](https://github.com/remaplab/recsys-challenge-2024-ekstrabladet) |
| — | `Clicks` / `Random` baselines | `59.70` / `49.98` | `37.74` / `31.56` | `42.36` / `34.89` | `49.65` / `43.38` | `0.84` / `0.75` | `3.07` / `11.10` | `2.0%` / `100%` | `20%` / `16%` | `0%` / `8.4%` | `0%` / `38%` | — |

---

## 2. Critical Forensic Discovery: Future-Information Leakage Ablation (`Table 3`)

> [!IMPORTANT]
> Because `EB-NeRD` shipped aggregate article popularity statistics and batch test-week logs containing future impressions, **the single largest driver of raw leaderboard AUC was offline/future popularity signal** (`arXiv:2409.20483` Table 3)! When organizers required top teams to strip future information and re-evaluate in a **strictly online-causal setting**, every team dropped sharply — **and the ranking inverted**:

| Team | With Future Info (`+`) | Strictly Causal (`−`) | $\Delta$ AUC | Causal Rank *(Table 3)* |
| :--- | :---: | :---: | :---: | :---: |
| **`:D`** | `88.64` | `76.99` | **`−11.65`** | 5th *(of 6)* |
| **`BlackPearl`** | `88.15` | **`82.20`** | **`−5.95`** | 🥇 **1st** |
| **`hrec`** | `82.94` | `80.91` | `−2.03` | 🥈 **2nd** |
| **`axi2017`** | `86.92` | `80.15` | `−6.77` | 🥉 **3rd** |
| **`FeatureSalad`** | `81.13` | `79.01` | `−2.12` | 4th |
| **`Tom3TK`** | `85.25` | `77.75` | `−7.50` | 6th *(of 6)* |

*(Universal lesson: in batch-released news/impression competitions, **always audit** whether article-level exposure counts, click counts, and impression-window timestamps leak future popularity. In production or strict causal splits, isolate features at `t <= t_impression`; in offline batch benchmarks where transductive test features are permitted by rules, separate a strict causal baseline from transductive features to measure real modeling gain vs. exposure leakage!)*

---

## 3. Core Winning Techniques

### 3.1 `:D` (#1 Overall, `89.24` AUC): 3-Stage Transformer + GBDT + Pseudo-Labeling Pipeline
- Combined **3 complementary branches** across `768–896 GB` RAM + L4 GPU (`k-fujikawa` repo):
  1. **`kami` (GBDT stream)**: Large-scale temporal/candidate feature tables feeding LightGBM and CatBoost trained iteratively across temporal splits (`first → third`).
  2. **`kfujikawa` (Transformer stream)**: Multi-depth sequence Transformers (`L8 128d`, `L4 256d` BERT-style) trained from scratch on historical click behavior, followed by **pseudo-labeling (`PL_bert`)** generated from the Round-1 scratch ensemble!
  3. **`sugawarya` (Ensembling)**: Combined weighted-mean blending and Level-2 stacking over GBDT + Transformer predictions.

### 3.2 `BlackPearl` (#2 Overall `88.15` / **#1 Strictly Causal `82.20`!**): `QueryCrossEntropy` + `PairLogitPairwise` + DIN/HUIM
- **Top signal discoveries** (`BlackPearl-Lab` README): (1) **length of the candidate news list** displayed in each impression exposure sequence, and (2) **same-day hourly-granularity news exposure counts** inside the exposure interval, combined with **Hierarchical User Interest Modeling (HUIM)** separating long-term invariant interests from short-term rapidly shifting interests.
- **Simple 3-model weighted blend (`8× A100 + 1 TB RAM`)**:

| Model | Loss / Architecture | Offline GAUC | Online Test AUC |
| :--- | :--- | :---: | :---: |
| **DIN** | Deep Interest Network (neural) | `0.856` | `0.873` |
| **CatBoost Pair** | `PairLogitPairwise` | `0.860` | `0.873` |
| **CatBoost Query** | **`QueryCrossEntropy`** *(listwise!)* | **`0.866`** | **`0.879`** |
| **Weighted Blend** | DIN + CatBoost Pair + CatBoost Query | **`0.8678`** | **`0.8808`** *(final `88.15`)* |

*(Crucial ablation: **`CatBoost QueryCrossEntropy` (`0.879`) beat `PairLogitPairwise` (`0.873`) by `+0.006` online AUC**, and blending in a `0.006`-weaker neural DIN (`0.873`) still added `+0.0018` over the strongest single tree!)*

### 3.3 `Tom3TK` (#3, `87.07`) & `FeatureSalad` (1st Academic, `85.13`)
- **`Tom3TK`**: GBDT ensemble coupling fine-grained **article timeliness / freshness** features with content-based similarity over historical implicit feedback.
- **`FeatureSalad`**: Two-level **temporal validation stacking** (`train` → L1 predicts `val` → fit L2 CatBoost+LGBM classifiers on `val` features + L1 preds → refit L1 on `train+val` → infer test → average L2 CatBoost+LGBM). L1 mixed **`8` diverse models**: CatBoost/LightGBM Classifier & Ranker + `4` tabular NNs (**MLP, GANDALF, Deep & Cross, Wide & Deep**). Note: CatBoost ranker required **batched training** to fit RAM, while classifiers trained on subsampled impressions.

---

## 4. Empirical Negative Results & Editorial Caveats

| Observation / Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Classic Collaborative Filtering (item-ID CF)** | Underperformed GBDT/content/temporal models | Severe cold-start — news articles turn over within hours/days (`125k` articles in `6` weeks, most clicks on fresh items). |
| **Single-metric AUC hides extreme editorial collapse** | `:D` (`89.24`) had `63.2%` COV, `41.6%` News, `0.0%` AG; `BlackPearl` (`88.15`) dropped to `32.0%` COV, `4.2%` News, `36.4%` Ent., `33.3%` Music; `axi2017`/`hrec` pushed **`34.8%` / `50.1%` Auto-generated (`AG`)** | Pure click-probability AUC places zero weight on catalog coverage, topic balance, or low-quality auto-generated articles. |
| **Ignoring future popularity leakage** | **`−2.03` to `−11.65` AUC** drop when restricted to strictly causal features (`Table 3`) | Offline test-batch exposure counts encode future editor placement and viral breaking-news cycles unavailable at live serving time. |
| **Unranked manufactured eval impressions** (`FeatureSalad`) | Missing beyond-accuracy metrics | Always verify submission scripts handle synthetic/cold-start candidate rows alongside real impressions. |

---

## 5. Verified Primary Sources
- **Overview Paper**: Kruse et al., *RecSys Challenge 2024: Balancing Accuracy and Editorial Values in News Recommendations* ([arXiv:2409.20483](https://arxiv.org/abs/2409.20483)) · [Official Site](https://recsys.eb.dk/)
- **1st Place (`:D`)**: [GitHub (`k-fujikawa/recsys-challenge-2024-1st-place`)](https://github.com/k-fujikawa/recsys-challenge-2024-1st-place)
- **2nd Place (`BlackPearl`)**: [GitHub (`BlackPearl-Lab/RecSys-Challenge-2024-2nd-Solution`)](https://github.com/BlackPearl-Lab/RecSys-Challenge-2024-2nd-Solution)
- **1st Academic (`FeatureSalad`)**: [GitHub (`remaplab/recsys-challenge-2024-ekstrabladet`)](https://github.com/remaplab/recsys-challenge-2024-ekstrabladet)
