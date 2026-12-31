# Understanding Online Shopper Behavior: Multivariate Analysis & Purchase Prediction

> **Coursework Disclaimer:** This repository archives a Group 11 mini project for *Analisis Data Statistik* (Statistical Data Analysis, Class B), Department of Statistics, Institut Teknologi Sepuluh Nopember (ITS). It is a student academic portfolio project and not an official publication or repository of ITS.

## Overview

This end-to-end project examines e-commerce browsing behavior and predicts purchase conversion (`Revenue`) using the public **UCI Online Shoppers Purchasing Intention** dataset (`12,330` sessions, `17` features, `10` months excluding January and April; overall conversion rate `15.5%`).

- **Course:** Analisis Data Statistik — Class B (Group 11)
- **Dataset Source:** [UCI Machine Learning Repository — Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)

## Data Cleaning & Preprocessing

- **Cleaning:** Removed `131` rows (`125` duplicates to prevent leakage + `6` impossible values) → **`12,199` clean sessions** (`84.36%` non-buyers / `15.64%` buyers).
- **Outliers:** Extreme values were retained as legitimate browsing behavior (`PageValues > 0` converts at `56.3%` vs. `3.9%` for `PageValues = 0`).
- **Leakage-free Pipeline (`ColumnTransformer`):**
  - Stratified `80/20` split (`9,759` train / `2,440` test, `random_state = 42`)
  - `log1p` transform on skewed numeric variables (excluding 0–1 scales: `BounceRates`, `ExitRates`, `SpecialDay`)
  - Rare-category grouping (`min_frequency = 30`) on `OperatingSystems`, `Browser`, and `TrafficType`
  - One-hot encoding (`drop = 'first'`) + Z-score standardization → **`17 → 59` features**
  - Multicollinearity check: all `VIF < 10` (highest: `ExitRates = 7.67`)

## Key Findings

### Nonparametric EDA
- **Mann–Whitney (rank-biserial `r`):** `PageValues` (`r = 0.73`), `ExitRates` (`r = -0.41`), `ProductRelated_Duration` (`r = 0.35`), `ProductRelated` (`r = 0.32`).
- **Chi-Square (Cramér's `V`):** `Month` (`V = 0.177`; highest CR in Nov `25.4%`, lowest in Feb `1.6%`), `TrafficType` (`V = 0.174`). `Region` was not significant (`p = 0.321`).

### Multivariate Analysis & Segmentation (`n = 9,759` train)
- **PCA:** `KMO = 0.695`, Bartlett `χ² = 82,761.85` (`df = 45`, `p < 0.05`). Five components capture **`90.66%`** of variance; `PC5` (`PageValues`) is the strongest separator (`r = 0.65`).
- **Factor Analysis (Varimax):** Four factors explain **`75.13%`** of common variance (`Bounce & Exit`, `Administrative`, `Informational`, `Product Exploration`).
- **Clustering (`k = 6`, Silhouette = `0.429`):** Segments built without the `Revenue` label cleanly separate conversion rates:

| Cluster | Segment | % of Sessions | Conversion Rate |
| :---: | --- | ---: | ---: |
| 0 | Bouncer | 5.95% | 0.52% |
| 1 | Passive Visitor | 32.81% | 4.09% |
| 2 | Special-Day Visitor | 6.65% | 4.16% |
| 3 | Casual Account Visitor | 25.01% | 6.72% |
| 4 | Active Explorer | 16.95% | 22.79% |
| 5 | High-Intent Buyer | 12.62% | **66.88%** |

## Classification & Model Selection

To handle the `84:16` class imbalance **without introducing fractional dummy values via SMOTE**, `LDA` used equal priors (`[0.5, 0.5]`) and `Logistic Regression` used `class_weight = 'balanced'` (`L2`, `C = 1`). Classification thresholds were tuned out-of-fold on the training set (`LDA: 0.44`, `LogReg: 0.64`).

### Held-Out Test Set (`n = 2,440`, `382` buyers; majority baseline accuracy = `0.843`)

| Metric | LDA (`t = 0.44`) | Logistic Regression (`t = 0.64`) |
| --- | ---: | ---: |
| Accuracy | 0.884 | 0.884 |
| Precision | 0.598 | **0.606** |
| Recall | **0.780** | 0.744 |
| Specificity | 0.903 | **0.910** |
| F1-Score | **0.677** | 0.668 |
| ROC-AUC | 0.919 | **0.922** |
| PR-AUC | **0.684** | 0.665 |

- **Model Comparison:** Predictions agreed on **`98.40%`** of test sessions (Cohen's Kappa = `0.950`, McNemar `χ² = 0.000`, `p = 1.000`).
- **Selected Model — Logistic Regression:** Matched LDA performance without relying on violated normality/covariance assumptions (Box's `M = 7,081.38`, `p < 0.001`) while offering clear odds-ratio interpretation (`PageValues OR = 4.25`, `ExitRates OR = 0.65`, `Returning_Visitor OR = 0.62`, `Month_Nov OR = 1.72`).

## Limitations

- `PageValues` is formed near transaction completion, limiting early-session prediction.
- No user ID is available to distinguish repeat visits by the same shopper.
- External factors (price, stock, shipping fees) and two months (January, April) are absent; findings reflect association rather than causation.

## Repository Structure

```
├── notebooks/   # End-to-end Python analysis notebook (.ipynb)
└── slides/      # 35-slide presentation deck (PDF)
```

## Team — Kelompok 11

- **Evriza Ramadhan Maulana** — [LinkedIn](https://www.linkedin.com/in/evriza-ramadhan-maulana) · [GitHub](https://github.com/Adhonevriza)
- **Fahriezal Azmi Shidqii Abdillah** — [LinkedIn](https://www.linkedin.com/in/fahriezalazmi/) · [GitHub](https://github.com/azminaf)
- **Akbar Kurnia Habibi** — [LinkedIn](https://www.linkedin.com/in/akbar-kurnia-habibi-7aa778338/)
- **Luthfi Adiyatma** — [LinkedIn](https://www.linkedin.com/in/luthfiadiyatma/)
