# DrivenData — Water Supply Forecast Rodeo: Probabilistic Quantile Forecasting Post-Mortem

> **Competition**: [Water Supply Forecast Rodeo](https://www.drivendata.org/competitions/group/reclamation-water-supply-forecast/) *(DrivenData / U.S. Bureau of Reclamation; completed Jul 2024; Forecast Stage evaluated Aug 2024)*  
> **Platform**: DrivenData  
> **Participation & Prize**: **`560` joined** overall (`540` participants, `2,500+` forecast subs; `34` in Final Stage) · **`$500,000`** prize pool (`$325k` Overall + `$75k` Explainability + Hindcast/Forecast)  
> **Track**: Probabilistic Seasonal Quantile Forecasting (`P10, P50, P90`), Small-`N` Hydrology, Live Operational Data Delays, Conformal Calibration & Non-Crossing Enforcement  
> **Task**: Predict cumulative seasonal streamflow volume quantiles **`(0.10, 0.50, 0.90)`** (in KAF) across **`26` Western U.S. sites** on **`4` scheduled issue dates/month from January through July**. Three stages: **Hindcast** (`10` odd years `2004–2023`), **Forecast** (live frozen Jan 2024, run Jan–Jul 2024), and **Final/Overall** (`20`-year LOYO CV `2004–2023` + live Forecast + panel rigor review).  
> **Evaluation Metric**: **Averaged Mean Quantile Loss** ↓ (`2 × pinball loss` averaged over `0.10, 0.50, 0.90` in KAF; `80%` prediction interval coverage between `P10` and `P90` is tracked alongside).

---

## 1. Official Final Winners (`drivendataorg/water-supply-forecast-rodeo`)

| Overall Rank | Winner | Overall 20-yr LOYO CV ↓ | Interval Coverage *(80% ideal)* | Live 2024 Forecast ↓ | Hindcast 10-yr ↓ | Core Model Family |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 🥇 **1st** (`$100k`) | **`oshbocker`** | `85.8416` | `0.7566` | **`56.83`** *(1st)* | `101.59` *(3rd)* | Pooled **CatBoost** (`Yearly + Monthly` quantile blend, `log(vol)`) |
| 🥈 **2nd** (`$75k`) | **`ck-ua`** | `90.1138` | **`0.7854`** | `56.91` *(2nd)* | `90.78` *(2nd)* | Pooled **5-layer `MLPSumRes`** (residual skip from current water level) + joint pinball loss |
| 🥉 **3rd** (`$50k`) | **`rasyidstat`** | **`79.4874`** | `0.8370` | `59.16` *(3rd)* | **`87.82`** *(1st)* | Pooled **LightGBM** (`9` missing-source dependency variants; Tweedie `P50` + Quantile `P10/P90`) |
| **4th** | **`kurisu`** *(C. Molnar)* | `88.9473` | `~0.80` *(conformal)* | *not stated* | *not stated* | Pooled **`XGBoost reg:quantileerror`** (`10`×`3`×`20` = `600`) + **split-conformal calibration** |
| **5th** | **`progin`** | `86.7809` | per-yr `0.53–0.93` | *not stated* | *not stated* | Per-month LightGBM + **lead-time-decaying parametric MLE distribution tail blend** |

*(Note on CV LB: raw CV LB #1 `mmiron` `61.3494` and #2 `kmande` `73.4772` are marked unverified non-winners on DrivenData's leaderboard; verified winners' Overall ranking combined CV, live 2024 Forecast — where `oshbocker` `56.83` and `ck-ua` `56.91` edged `rasyidstat` `59.16` — and scientific rigor/operational robustness.)*

---

## 2. Core Winning Breakthroughs

### 2.1 Strict Fold-Isolated LOYO CV + Separate Design Holdout (`#1–#5`)
- **Zero inter-year leakage (`oshbocker`, #1)**: With only `~40–64` historical years (`year >= 1960`), inside every `cv_year` fold of `2004–2023` LOYO CV, **exclude `cv_year` *before*** computing station-to-target correlations and per-`month_day` z-score means/stds!
- **Secondary untouched decade for architecture choices (`kurisu`, #4)**: Validated post-Forecast modeling decisions on **1994–2003 LOOCV** to prevent meta-overfitting the `2004–2023` scored CV window.
- **Retrospective-revision freeze (`progin`, #5)**: Used a frozen USGS streamflow snapshot (`2023-11-10`) so 2024 retrospective gauge corrections wouldn't leak into training.

### 2.2 Pooling Across Sites + Observed In-Season Flow Decomposition (`#1`, `#2`, `#3`, `#5`)
- **4 of Top 5 pooled all `26` sites** (`site_id` categorical + static lat/lon/elevation/drainage + normalized/z-score deviations) rather than fitting tiny `~50`-row per-site models.
- **Substituting already-observed partial-season flow (`oshbocker`, #1; `rasyidstat`, #3; `ck-ua`, #2)**:
  - **#1 (`oshbocker`)**: Trained **two** CatBoost quantile suites on `np.log(volume)`: a **Yearly** direct-season model and a **Monthly** model (`24` sites with monthly logs). Whenever `pred_month < issue_month`, **replaced the predicted month with actual observed naturalized flow** before summing! Blended Yearly + Monthly in months `1–6` with quantile-specific weights (`mth = 0.35 / 0.45 / 0.55` for `P10 / P50 / P90`; monthly-only in month `7`; yearly-only when monthly missing).
  - **#3 (`rasyidstat`)**: **Residual/diff target** — subtracted known cumulative previous-month naturalized flow from the seasonal total for in-season months (`season_start + 1 .. 7`).
  - **#2 (`ck-ua`)**: **Direct physics skip connection (`MLPSumRes`)** — `y = mlp(x) + current_season_water_level[:, None]`, predicting `[P50, P10, P90]` jointly with exact `2 × pinball` loss (`1 h 35 m` CPU train, `1 m 20 s` CPU infer!). Also normalized SNOTEL stations via **per-site RANSAC linear mini-models** robust to corrupted gauges.

### 2.3 Robustness to Live Operational Data Delays & Small-`N` Augmentation (`#3`, `#4`)
- **Graceful-degradation multi-dependency ensemble (`rasyidstat`, #3)**: Live hydrometeorological feeds suffer delays that **degraded live 2024 Forecast skill by `~3 KAF` (`2–5 KAF` in simulations)**! Training **`9` LightGBM variants with different subsets of data-source dependencies** + `0–max` scaling so averaging top-`K=9` SNOTEL/CDEC stations survives missing gauges kept live inference resilient.
- **Multiplicative scaling augmentation (`rasyidstat`, #3)**: Generated `4` synthetic copies per year (`5×` data) by multiplying positive target & flow/SWE features by `Uniform(0.5, 1.5)` (handling negatively signed/correlated features like temperature separately).
- **End-of-month melt-bias date freeze (`kurisu`, #4)**: Instead of always pulling SWE at `issue_date - 1`, froze in-season SWE lookups at the prior `MonthEnd` (or `Mar 31` for `no_flow_sites`) so late-spring snowmelt zeros wouldn't break the SWE→volume relationship.
- **Data-source ROI (`rasyidstat`, #3)**: Adding `CDEC SWE + UA/SWANN SWE + ECMWF SEAS51 + ERA5-Land` improved CV by **`~5 KAF`** (`87.82 → 79.49`); `gridMET PDSI` (drought) added **`~1 KAF`** in dry years; dropping `ERA5-Land` lost only **`~1 KAF`** while saving `~1 h/date` download time.

### 2.4 Conformal Calibration, Parametric Tail Blending & Non-Crossing (`#4`, `#5`)
- **Grouped Conformalized Quantile Regression (`kurisu`, #4)**: Grouped by `(site_id, issue_day)`:
  ```python
  lower_adj = np.quantile(q10 - y_true, 0.9)
  upper_adj = np.quantile(y_true - q90, 0.9)
  # calibrated: [q10 - lower_adj, q90 + upper_adj]
  ```
  Hit the exact **`80%` target coverage per `(site, issue_day)` without hurting pinball loss!**
- **Lead-time-decaying parametric tail blend (`progin`, #5)**: Early in winter (`Jan`), GBDT `P10/P90` underestimates rare floods/droughts (notice `progin`'s extreme years: `2011` MQL `166` / cov `0.54`, `2015` MQL `107` / cov `0.53`!). Fitting MLE parametric distributions per `site_id`, centering them at LightGBM `P50`, and blending their `P10/P90` with LightGBM `P10/P90` via **decaying weights `{Jan: 0.60, Feb: 0.50, Mar: 0.45, Apr: 0.30, May: 0.25, Jun: 0.15, Jul: 0.05}`** stabilized long-horizon tails.
- **3-step monotonic/physical clipping (`progin`, #5)**: (1) historical min/max per reservoir, (2) **non-crossing enforcement** (`P10 = min(P10, P50)`, `P90 = max(P90, P50)`), (3) lower-bound clipping at already-observed prior-month naturalized flow in `May–Jul`.

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Climate teleconnection indices (`ONI`, etc.)** (#1, #3, #4) | Dropped by **3 of Top 4** — "higher uncertainty and instability" | Weak, noisy sample correlations across only `~40–60` annual observations overfit historical years. |
| **Dropout in small-`N` quantile MLP** (#2) | "**Always reduced** the final score" | Random neuron masking distorted calibrated `P10/P90` tail quantiles on compact tabular input. |
| **Bayesian full-PDF estimation** (#2) | Abandoned due to posterior-estimation obstacles | Direct multi-output pinball loss + residual skip was far simpler and more stable. |
| **Linear-model ensembles, `SNODAS`, `RCC-ACIS PRISM`** (#1, #3) | Dropped / no significant skill gain | Linear models missed nonlinear snowmelt/basin interactions; gridded PRISM was redundant with SNOTEL/CDEC/UA-SWANN. |
| **Separate per-site / per-`(site, issue_date)` models** (#4) | Rejected in favor of pooled model | Insufficient annual observations per single basin to estimate `P10/P90` tails reliably. |

---

## 4. Verified Primary Sources
- **Official Challenge, Blog & Winners Repo**: [DrivenData Group](https://www.drivendata.org/competitions/group/reclamation-water-supply-forecast/) · [Winner Blog](https://drivendata.co/blog/water-supply-forecast-and-final-winners) · [GitHub (`drivendataorg/water-supply-forecast-rodeo`)](https://github.com/drivendataorg/water-supply-forecast-rodeo)
