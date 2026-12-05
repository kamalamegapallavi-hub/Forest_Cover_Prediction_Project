# PRCP-1005: Forest Cover Type Prediction

An end-to-end machine learning classification pipeline built to predict the 7 Roosevelt National Forest cover types from cartographic, topographic, hydrological, and soil-type measurements.

---

## Project Overview

Accurately mapping forest cover types across rugged mountainous terrain supports ecological conservation, wildfire risk management, and sustainable forestry planning without requiring exhaustive field surveys. This repository implements a reproducible, leakage-free multi-class classification workflow covering exploratory data analysis, statistical hypothesis testing, domain-guided feature engineering, hyperparameter optimization, probability calibration, and spatial generalization validation.

### Target Classes (`Cover_Type`)
1. **Spruce/Fir** (`1`)
2. **Lodgepole Pine** (`2`)
3. **Ponderosa Pine** (`3`)
4. **Cottonwood/Willow** (`4`)
5. **Aspen** (`5`)
6. **Douglas-fir** (`6`)
7. **Krummholz** (`7`)

---

## Key Highlights & Results

* **Top Predictive Driver:** `Elevation` is the strongest single discriminator across all 7 forest cover types, followed by Euclidean/Manhattan distances to roadways, fire points, and hydrology, as well as `Wilderness_Area` and key `Soil_Type` indicators.
* **Best Performing Model:** **`Extra Trees (Tuned + Features)`** selected via repeated stratified cross-validation and validated on a stratified held-out test set:
  * **Test Accuracy:** `90.30%`
  * **Macro F1-Score:** `0.9030`
  * **Calibration & Uncertainty:** Evaluated via multi-class `log_loss`, Brier score, and top-2 probability margin thresholds to quantify high-confidence vs. ambiguous boundary predictions.
* **Spatial Generalization:** Assessed using 4-fold spatial `GroupKFold` grouped by `Wilderness_Area` to benchmark performance when predicting across unseen geographic zones.
* **Production Readiness:** Includes schema/range validation (`validate_input()`), reproducible random seeding, and a serialized `joblib` model bundle (`models/forest_cover_model.pkl`).

---

## Repository Structure

```text
PRCP-1005-Forest-Cover-Prediction/
├── notebook/
│   └── PRCP_1005_Forest_Cover_Prediction_final.ipynb   # Full end-to-end analysis & modeling notebook
├── models/
│   └── forest_cover_model.pkl                          # Serialized Extra Trees model + metadata bundle
├── data/
│   └── README_DATA.md                                  # Dataset source & expected folder layout
├── reports/
│   └── project_report.md                               # Executive summary, methodology & findings report
├── README.md                                           # Project overview & quickstart instructions
└── requirements.txt                                    # Python dependencies
```

---

## Quickstart & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/PRCP-1005-Forest-Cover-Prediction.git
cd PRCP-1005-Forest-Cover-Prediction
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Dataset Setup
Place `train.csv` inside the `data/` directory (`data/train.csv`) or update the dataset path configuration cell at the top of the notebook.

### 4. Run the Notebook
Launch Jupyter Notebook or JupyterLab and run all cells top-to-bottom:
```bash
jupyter notebook notebook/PRCP_1005_Forest_Cover_Prediction_final.ipynb
```

---

## Loading the Saved Model for Inference

```python
import joblib
import pandas as pd

bundle = joblib.load("models/forest_cover_model.pkl")
model = bundle["model"]
feature_columns = bundle["feature_columns"]

# Ensure input DataFrame contains the engineered features in `feature_columns`
predictions = model.predict(X_new[feature_columns])
probabilities = model.predict_proba(X_new[feature_columns])
```