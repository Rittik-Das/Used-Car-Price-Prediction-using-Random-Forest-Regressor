# Used Car Price Prediction using Random Forest Regressor

An end-to-end, **leakage-free** machine learning pipeline that estimates fair market listing prices (`selling_price`, in ₹) for pre-owned cars in India using the CarDekho dataset. The project is structured into two independently executable notebooks covering Exploratory Data Analysis (EDA) and Feature Engineering / Modeling, backed by a single serialized inference pipeline.

**Team:** Team Neural Nexus  
**Pipeline:** 2-part notebook workflow (`01_exploratory_data_analysis.ipynb` → `02_feature_engineering_and_modeling.ipynb`)

---

## 1. Project Overview

The Indian used-car market is fragmented and decentralized, causing sellers and small dealerships to either **overprice** (prolonged listing times) or **underprice** (direct financial loss). This project addresses that gap as a **supervised continuous regression** problem:

- **Target:** `selling_price` (₹)
- **Primary Model:** `RandomForestRegressor` encapsulated in a single scikit-learn `Pipeline`
- **Validation Strategy:** 80/20 train–test split prior to preprocessing, 5-fold cross-validation on the training set for model selection, and 3-fold `RandomizedSearchCV` for hyperparameter tuning
- **Best Test Performance:** **R² = 0.9448**, **MAE = ₹95,487**, **RMSE = ₹203,798**, **Median Abs % Error = 9.5%** (**80.1%** of predictions within ±20%)

---

## 2. Project Structure

```text
Used-Car-Price-Prediction-using-Random-Forest-Regressor/
├── data/
│   ├── raw/
│   │   └── cardekho_imputated.csv             # Original raw dataset (preserved unchanged)
│   └── processed/
│       ├── train_split.csv                    # 80% training split
│       └── test_split.csv                     # 20% holdout test split
├── models/
│   └── car_price_pipeline.pkl                 # Complete preprocessing + tuned RF bundle (~87.3 MB)
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb     # Notebook 01: EDA & data quality audit
│   ├── 02_feature_engineering_and_modeling.ipynb  # Notebook 02: Pipeline, tuning, eval & SHAP
│   └── Used_Car_Price_Prediction_Random_Forest.ipynb # Original combined notebook (preserved)
├── references/
│   ├── problem_statement.md
│   ├── project_workflow.png
│   └── reference_notebook_from_themanhattanproject.ipynb
├── reports/
│   ├── artifacts/
│   │   ├── best_params.json
│   │   ├── cv_results.csv
│   │   ├── error_by_price_band.csv
│   │   ├── final_metrics.json
│   │   ├── mdi_feature_importance.csv
│   │   └── permutation_importance.csv
│   └── figures/
│       ├── eda/                               # 8 EDA plots (01–08)
│       └── modeling/                          # 8 modeling & explainability plots (01–08)
├── README.md
└── requirements.txt
```

---

## 3. Environment Setup & Execution

### Local Setup
```powershell
# 1. Create the virtual environment
python -m venv .venv

# 2. Activate it
.\.venv\Scripts\Activate.ps1

# 3. Upgrade packaging tools
python -m pip install --upgrade pip setuptools wheel

# 4. Install project dependencies
python -m pip install -r requirements.txt
```

### Execution Order
1. Run `notebooks/01_exploratory_data_analysis.ipynb` to audit the dataset, generate EDA plots in `reports/figures/eda/`, and review pricing drivers.
2. Run `notebooks/02_feature_engineering_and_modeling.ipynb` to build the leakage-free pipeline, benchmark 7 models, tune the Random Forest, evaluate on the holdout test set, generate explainability plots, and save all artifacts.

Both notebooks resolve `PROJECT_ROOT` dynamically using `pathlib.Path`, so they run cleanly from either the project root or the `notebooks/` directory without hardcoded machine paths.

### Note on Notebook 02 Execution (Windows Application Control)
On Windows systems with strict Application Control / Smart App Control policies, running Notebook 02 locally inside `.venv` may fail with:
`ImportError: DLL load failed while importing _seq_dataset: An Application Control policy has blocked this file.`

This is an OS-level restriction on compiled `.pyd` binaries inside `.venv`, not a code defect. The quickest workaround is **Google Colab**:
1. Upload `notebooks/02_feature_engineering_and_modeling.ipynb` to Colab.
2. Create `data/raw/` in the Colab Files pane and drag-and-drop `cardekho_imputated.csv` into it.
3. Click **Runtime → Run all**.
4. Zip and download `data/processed`, `models`, `reports/figures/modeling`, and `reports/artifacts`, then extract them into the project root.

---

## 4. Feature Engineering

Guided by the EDA findings in Notebook 01, all preprocessing is encapsulated inside a scikit-learn `ColumnTransformer` + `Pipeline` fitted strictly inside each cross-validation fold:

| Feature Group | Columns | Treatment | Rationale |
|---|---|---|---|
| High-cardinality categorical | `brand`, `model` | `TargetEncoder(target_type="continuous", smooth="auto")` | Avoids ~150 sparse one-hot columns; internal cross-fitting prevents target leakage. |
| Low-cardinality categorical | `seller_type`, `fuel_type`, `transmission_type` | `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` | Unordered categories with safe fallback for unseen production values. |
| Numerical | `vehicle_age`, `km_driven`, `mileage`, `engine`, `max_power`, `seats` | Passthrough (trees) / `StandardScaler` (linear & KNN baselines) | Tree ensembles are scale-invariant; scaling is applied only to scale-sensitive baselines. |
| Dropped | `Unnamed: 0`, `car_name` | Removed | Row index / redundant concatenation of `brand` and `model`. |

<!--
Pipeline Safeguards & Reproducibility Notes:
- Data splitting (80/20 with fixed RANDOM_STATE = 42) is executed strictly before any target encoding, one-hot encoding, or scaling to guarantee zero data leakage between training and holdout test evaluation.
- Smoothed TargetEncoder uses scikit-learn's internal cross-fitting so training rows never see their own target value during encoding.
- Both raw-target and log1p-transformed target Random Forest pipelines are compared objectively via 5-fold cross-validation; the winning variant is persisted alongside known brand/model vocabularies in models/car_price_pipeline.pkl.
- Project architecture and pipeline maintained by Rittik Das.
- All notebooks resolve paths dynamically relative to PROJECT_ROOT and avoid printing absolute local filesystem paths.
- Rare luxury records and legitimate duplicate listings are explicitly retained so the estimator remains unbiased across high-value market segments.
-->

---

## 5. Summary of Results

### 5-Fold Cross-Validation Benchmark (Training Set Only)

| Model | CV R² | R² Std | CV MAE (₹) | CV RMSE (₹) | Time (s) |
|---|---:|---:|---:|---:|---:|
| **Random Forest (raw target)** | **0.8871** | 0.0667 | **₹97,994** | **₹298,547** | 28.6 |
| Random Forest (log target) | 0.8544 | 0.0899 | ₹99,353 | ₹339,693 | 27.5 |
| KNN | 0.8314 | 0.1047 | ₹110,167 | ₹365,670 | 1.0 |
| Linear Regression | 0.7773 | 0.1350 | ₹132,750 | ₹420,574 | 0.4 |
| Ridge | 0.7773 | 0.1349 | ₹132,736 | ₹420,585 | 0.5 |
| Lasso | 0.7739 | 0.1355 | ₹133,120 | ₹424,136 | 0.4 |
| Decision Tree | 0.7601 | 0.1360 | ₹130,396 | ₹437,695 | 0.6 |

### Best Hyperparameters (`RandomizedSearchCV`, 3-Fold CV)
- **Target Transform:** Raw (`log_target = false`)
- **Best CV R²:** `0.8618`
- **Parameters:** `n_estimators = 100`, `max_depth = 20`, `max_features = 1.0`, `min_samples_split = 2`, `min_samples_leaf = 1`

### Holdout Test Set Performance (20% Unseen Data)

| Metric | Train (Tuned RF) | Test (Tuned RF) | Test (Baseline RF) |
|---|---:|---:|---:|
| **R²** | 0.9584 | **0.9448** | 0.9439 |
| **MAE (₹)** | ₹57,220 | **₹95,487** | ₹95,795 |
| **RMSE (₹)** | ₹183,624 | **₹203,798** | ₹205,586 |
| **MAPE (%)** | 8.01% | **13.24%** | 13.26% |
| **Median Abs % Error** | 5.88% | 9.51% | 9.45% |

- **Tolerance Accuracy (Test Set):** `52.3%` within ±10%, **`80.1%` within ±20%**, `91.7%` within ±30%.

### Error Analysis by Price Band (Test Set)

| Price Band | Listings | MAE (₹) | Median Abs % Error |
|---|---:|---:|---:|
| `< ₹3L` | 474 | ₹46,047 | 16.1% |
| `₹3–6L` | 1,267 | ₹55,553 | 9.3% |
| `₹6–10L` | 816 | ₹79,701 | 7.9% |
| `₹10–20L` | 364 | ₹159,996 | 9.3% |
| `> ₹20L` | 162 | ₹487,040 | 9.4% |

---

## 6. Key Insights & Interpretation

- **Non-linear pricing dominates:** Random Forest substantially outperforms linear models (Linear/Ridge/Lasso R² ≈ 0.777) and KNN (0.831), capturing strong `brand × age × power` interactions while reducing single-tree variance.
- **Raw target beat log target in CV:** Although `log1p(selling_price)` reduced skewness, cross-validation favored the raw-target Random Forest (R² `0.8871` vs `0.8544`), so the raw-target variant was selected objectively.
- **Top price drivers (MDI & Permutation Importance):**
  - `max_power` — **58.6%** MDI importance (`Δ R² = 1.002` when shuffled)
  - `vehicle_age` — **12.4%** MDI importance (`Δ R² = 0.360`)
  - `model` (target-encoded) — **12.3%** MDI importance (`Δ R² = 0.253`)
  - Followed by `mileage` (`6.3%` MDI), `km_driven` (`4.5%` MDI), `brand` (`2.7%` MDI), and `engine` (`2.5%` MDI).
- **Relative vs. absolute error trade-off:** Luxury listings (`> ₹20L`) exhibit the largest rupee MAE (₹4.87L) simply due to scale, while maintaining a steady **9.4%** median percentage error. Budget cars (`< ₹3L`) show the lowest rupee error (₹46k) but the highest relative error (**16.1%**).

---

## 7. Saved Artifacts & Visualizations

- **Processed Splits (`data/processed/`):** `train_split.csv`, `test_split.csv`
- **Serialized Model (`models/`):** `car_price_pipeline.pkl` (preprocessing + tuned Random Forest + known brands/models; supports point prediction and 10th–90th percentile price band)
- **Metrics & Metadata (`reports/artifacts/`):**
  - `cv_results.csv`, `best_params.json`, `final_metrics.json`, `error_by_price_band.csv`, `mdi_feature_importance.csv`, `permutation_importance.csv`
- **EDA Figures (`reports/figures/eda/`):**
  - `01_target_distribution.png`, `02_categorical_distributions.png`, `03_top_brands_models.png`, `04_numerical_distributions.png`, `05_bivariate_numerical_vs_price.png`, `06_price_by_categorical.png`, `07_brand_equity.png`, `08_correlation_heatmap.png`
- **Modeling Figures (`reports/figures/modeling/`):**
  - `01_cv_model_comparison.png`, `02_test_diagnostics.png`, `03_mdi_feature_importance.png`, `04_permutation_importance.png`, `05_shap_beeswarm.png`, `06_shap_bar.png`, `07_partial_dependence.png`, `08_age_monotonicity_check.png`

---

## 8. Notes & Limitations

- **Listing vs. transaction prices:** The model predicts *listed* website prices, not final negotiated sale prices.
- **Unobserved condition factors:** Accident history, owner count, service records, city, and listing date are not present in the dataset.
- **Tail segments:** Rare categories (Electric, LPG, Trustmark Dealer) and luxury vehicles (`> ₹20L`) have fewer observations, leading to wider uncertainty bands. Unseen brands/models fall back gracefully to the smoothed global average encoding.
- **Next steps:** Benchmark Gradient Boosting regressors (XGBoost / LightGBM / CatBoost), engineer ratio features (`km_per_year`, `power_to_engine`), and deploy `models/car_price_pipeline.pkl` behind a Streamlit or FastAPI service.
