# Heart Failure Survival — Reproducibility Dashboard

Interactive Streamlit dashboard for our reproduction of
**Chicco & Jurman (2020)**, *Machine learning can predict survival of patients with heart failure
from serum creatinine and ejection fraction alone*, BMC Medical Informatics and Decision Making 20:16.

| Page | What it shows |
|---|---|
| 🏠 Overview | Cohort KPIs, headline findings (computed live from our results), the two key features |
| 📊 Data explorer | Descriptive statistics by outcome with tests, interactive distributions, binary-feature death rates, correlation matrix, filterable raw data + CSV download |
| ⚖️ Model comparison | Paper vs authors' code vs our code for any metric; difference table; variability across the 100 splits; paired full-vs-two-feature comparison |
| 🧬 Feature importance | Permutation importance for every model, RF Gini, LR coefficients, statistical tests, rank-agreement matrix |
| 🩺 Prediction tool | Enter a patient (or load a typical/random real patient); live risk from the full and two-feature models, every algorithm side by side, a two-feature risk map with the decision boundary, and what-if curves |

## Project structure

```
heart_failure_dashboard/
├── app.py                      # the Streamlit dashboard (UI only)
├── hf_core.py                  # data loading, models, evaluation, importance, stats (no UI)
├── train.py                    # run once: trains everything and writes ./artifacts
├── data/
│   ├── paper_results.csv       # published numbers (Table 4 + two-feature table)
│   └── authors_code_results.csv  # ← fill in with your results from the authors' code
├── artifacts/                  # created by train.py (models + result tables)
├── .streamlit/config.toml
└── requirements.txt
```

## Run locally

```bash
pip install -r requirements.txt
python train.py          # ~3–6 min: 100 splits × 4 models × 2 feature sets + permutation importance
streamlit run app.py
```

`python train.py --quick` runs 20 splits for fast testing. If `artifacts/` is missing, the app trains a
quick version itself on first launch.

The dataset is downloaded with `ucimlrepo` (id 519) and cached to `data/heart_failure.csv`. To work
offline, put the UCI CSV in `data/` yourself (either `heart_failure.csv` or
`heart_failure_clinical_records_dataset.csv`).

## Adding the authors' code results

Open `data/authors_code_results.csv` and type in the metrics you got from running the authors'
original R code. Blank cells are ignored. Restart the app and the numbers show up as a third bar
on the Model comparison page and as an extra column in the difference table.

## Deploy on Streamlit Community Cloud

1. Run `python train.py` locally and **commit the `artifacts/` folder and `data/heart_failure.csv`**.
2. Pin scikit-learn in `requirements.txt` to the version you trained with (shown in the app sidebar);
   pickled models only load reliably with the same version.
3. Push to GitHub → share.streamlit.io → *New app* → pick the repo, main file `app.py`.

## Differences from the notebook (worth mentioning in the report)

* **Ranking bug fixed.** In the notebook, `gini_ranking` was built from `importance_df` — the
  permutation table for *all* models stacked together — so each feature appeared several times, the
  column was not actually Gini, and the Spearman correlations were computed on duplicated rows.
  `hf_core.ranking_table` ranks the 11 features once per method.
* **Gini values fixed.** The notebook stored `fitted_model.feature_importances_` (the whole array)
  for every feature instead of element `[i]`.
* Each split now fits a fresh `clone()` of the model (same results, cleaner).
* Out-of-fold (5-fold) predictions are used to place a new patient within the cohort, since
  in-sample random-forest probabilities are overfit.

## Paper reporting note

In the paper's two-feature results table the **F1 score and accuracy columns appear swapped**
(Random forests prints F1 0.754 and accuracy 0.585). With TP rate 0.541, TN rate 0.855 and a
32.1% death rate, accuracy ≈ 0.32·0.541 + 0.68·0.855 ≈ 0.754, and F1 ≈ 0.585. `paper_results.csv`
stores the corrected values; the same holds for gradient boosting and SVM radial.

---
*Educational research demonstration only. Not clinically validated; not for medical decisions.*
