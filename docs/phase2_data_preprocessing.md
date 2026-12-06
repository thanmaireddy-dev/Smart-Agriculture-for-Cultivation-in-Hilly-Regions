# Phase 2: Data Preprocessing, Feature Engineering & Cleaning Report

**Project Title:** Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions  
**Project Phase:** Phase 2 – Data Preprocessing, Feature Engineering & Cleaning  
**Academic Context:** Final-Year B.Tech Computer Science & Engineering Major Project  
**Date:** September 2026 / Verified November 2026  
**Document Classification:** Academic Project Documentation, Report Chapter & Viva Defense Reference  

---

## Executive Summary

The objective of **Phase 2** is to bridge the gap between raw, immutable agricultural data and model-ready datasets prepared for machine learning development in Phase 3. 

In strict adherence to the project guidelines, Phase 2 prioritizes **correctness, simplicity, physical explainability, and the prevention of data leakage**. We avoid artificial complexity, black-box pipelines, and ungrounded transformations. Every transformation performed in this phase is grounded in agricultural domain realities and machine learning theory.

This report documents all 13 critical preprocessing areas, detailing the technical decisions, formulas, and structural outputs ready for subsequent Random Forest and XGBoost model development.

---

## 1. Overview of Preprocessing Pipeline

The Phase 2 data processing workflow is organized into three modular Python scripts in `src/`:

1. [`src/data_cleaning.py`](file:///c:/Major Project/src/data_cleaning.py): Ingestion, structural validation, categorical string normalization, yield unit discrepancy isolation, zero-yield auditing, and hilly region filtering.
2. [`src/feature_engineering.py`](file:///c:/Major Project/src/feature_engineering.py): Mathematical calculation of agricultural input intensities (`Fertilizer_per_ha`, `Pesticide_per_ha`), target skewness stabilization (`log1p(Yield)`), inverse transform definition, and leakage-free categorical One-Hot Encoding.
3. [`src/data_preparation.py`](file:///c:/Major Project/src/data_preparation.py): Pipeline orchestration, stratified splitting for classification, chronological splitting for regression, target leakage prevention (omitting `Production`), and dataset serialization to `data/processed/`.

```
========================================================================================================
                                     DATA PREPROCESSING CONTINUUM
========================================================================================================

  [data/raw/crop_recommendation.csv] (2,200 rows x 8 cols)
          │
          ├──> Integrity & Range Check (Zero NaNs, Zero Duplicates, 22 Balanced Classes)
          ├──> Feature Scaling: Retained in Original Units (Random Forest Classifier invariant)
          └──> Stratified Train/Test Split (80/20, random_state=42)
                  ├──> data/processed/crop_recommendation_train.csv (1,760 rows, 80/class)
                  └──> data/processed/crop_recommendation_test.csv  (440 rows, 20/class)

  [data/raw/crop_yield.csv] (19,689 rows x 10 cols)
          │
          ├──> Categorical Whitespace Stripping (Crop: 172 rows; Season: 19,689 rows)
          │
          ├──> Yield Unit Discrepancy Isolation
          │       ├──> Coconut (172 rows, measured in nuts/ha) ──> data/processed/crop_yield_coconut.csv
          │       └──> Weight-Based Crops (19,517 rows, measured in tonnes/ha)
          │
          ├──> Feature Engineering
          │       ├──> Fertilizer_per_ha = Fertilizer / Area (kg/ha)
          │       ├──> Pesticide_per_ha  = Pesticide / Area  (kg/ha)
          │       └──> Yield_log1p       = ln(1 + Yield) (reduces skewness from 21.57 to 1.94)
          │
          ├──> TARGET LEAKAGE PREVENTION: Omit 'Production' from Model Inputs (Yield = Production / Area)
          │
          ├──> Chronological Train/Test Split (Threshold: Year <= 2015)
          │       ├──> Training Set (1997-2015): 15,265 rows (78.2%)
          │       └──> Testing Set  (2016-2020):  4,252 rows (21.8%)
          │
          ├──> Leakage-Free One-Hot Encoding (OneHotEncoder fitted STRICTLY on train split)
          │       ├──> data/processed/crop_yield_train_encoded.csv (15,265 rows x 98 cols)
          │       └──> data/processed/crop_yield_test_encoded.csv  (4,252 rows x 98 cols)
          │
          └──> Hilly Regions Specialization (11 Himalayan & North-Eastern States, 5,876 rows)
                  ├──> data/processed/crop_yield_hilly_train.csv (4,558 rows)
                  └──> data/processed/crop_yield_hilly_test.csv  (1,318 rows)
========================================================================================================
```

---

## 2. Problems Identified in the Raw Datasets

During data inspection in Phase 1 and detailed audit in Phase 2, five major data quality issues were identified:

| Issue # | Dataset | Column(s) | Problem Description | Impact on Modeling if Unresolved |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Crop Yield | `Season`, `Crop` | Trailing whitespace padding (e.g. `'Kharif     '`, `'Coconut '`). | Creates artificial duplicates and breaks exact string matching. |
| **2** | Crop Yield | `Crop`, `Yield` | **Unit Heterogeneity:** Coconut recorded in thousands of nuts/ha ($Y$ up to 21,105), whereas all 54 other crops are in metric tonnes/ha ($Y \in [0, 165]$). | Severe distortion of continuous loss functions (MSE, RMSE) by mixing nuts with tonnes. |
| **3** | Crop Yield | `Production`, `Yield` | **Target Leakage Risk:** In Indian agricultural telemetry, $\text{Yield} \approx \frac{\text{Production}}{\text{Area}}$. | If `Production` is an input feature, model memorizes the division, achieving $R^2 \approx 0.999$ but failing completely in pre-harvest deployment. |
| **4** | Crop Yield | `Yield` | **Severe Right Skewness:** Raw yield has skewness of $+21.57$ (mean = 4.41, median = 1.02, max = 989.87). | Regression gradient updates become unstable; tree splits over-index on high-magnitude biomass crops. |
| **5** | Crop Yield | `Production`, `Yield` | **Zero-Value Records:** 105 non-coconut records contain zero yield and zero production despite positive cultivated land area. | Potential deletion bias if discarded blindly, or confusion between missing data and genuine catastrophic crop failure. |

---

## 3. Handling of Missing Values and Duplicates

### Crop Recommendation Dataset:
* **Missing Values:** Zero null cells across all 2,200 rows and 8 columns ($0.00\%$).
* **Duplicates:** Zero duplicate rows ($0.00\%$).
* **Action:** Confirmed data completeness; no imputation or synthetic data generation was required.

### Crop Yield Dataset:
* **Missing Values:** Zero missing values across all 19,689 rows and 10 columns ($0.00\%$).
* **Duplicates:** Zero duplicate rows ($0.00\%$).
* **Action:** Confirmed complete historical records from the Directorate of Economics and Statistics; no synthetic data generation required.

---

## 4. Categorical String Cleaning & Normalization

In `data/raw/crop_yield.csv`, trailing whitespace padding was present across categorical variables due to fixed-width database export formatting in legacy agricultural databases:
- **`Season`:** Trailing spaces found in **all 19,689 rows** (e.g., `'Kharif     '` with 5 trailing spaces, `'Whole Year '` with 1 trailing space).
- **`Crop`:** Trailing space found in **172 rows** (specifically `'Coconut '`).
- **`State`:** 0 trailing spaces found (all 30 states cleanly formatted).

**Implementation:**
Applied `.str.strip()` across all categorical string features in [`src/data_cleaning.py`](file:///c:/Major Project/src/data_cleaning.py):
```python
for col in ["Crop", "Season", "State"]:
    df[col] = df[col].astype(str).str.strip()
```

**Verification:**
After stripping:
* `Season` normalized cleanly into 6 unique categories: `Whole Year`, `Kharif`, `Rabi`, `Autumn`, `Summer`, `Winter`.
* `Crop` normalized into 55 distinct crop categories.
* `State` normalized into 30 distinct Indian States/UTs.

---

## 5. Handling of Invalid, Suspicious, and Zero-Yield Values

### Minimum and Boundary Validation
All numeric columns were checked for physically invalid values:
* In Crop Recommendation: $N, P, K \ge 0$, Temperature $\in [8.8^\circ\text{C}, 43.7^\circ\text{C}]$, Humidity $\in [14.3\%, 100\%]$, $\text{pH} \in [3.5, 9.9]$, Rainfall $\ge 20\text{ mm}$. All values lie within biologically viable agricultural bounds. Zero negative values.
* In Crop Yield: Cultivated land `Area` has a minimum of $0.50\text{ ha}$ (no zero or negative areas). `Annual_Rainfall` has a minimum of $301.3\text{ mm}$ (no negative precipitation).

### Audit of Zero-Yield Records
In the weight-based crop yield dataset (19,517 rows), exactly **105 records ($0.54\%$)** contain $\text{Yield} = 0.0$ and $\text{Production} = 0$:
1. **Agronomic Justification:** In Indian agriculture, farmers frequently prepare and sow land ($\text{Area} > 0$), but experience total crop failure before harvest due to catastrophic drought (e.g. the severe 2002 nationwide drought in Andhra Pradesh and Tamil Nadu), devastating floods, or pest swarms.
2. **Rounding Effect:** In four records with small cultivated plots (e.g., Cardamom on 2,674 ha yielding 7 tonnes of harvest, yielding $0.0026\text{ t/ha}$), the value was rounded to $0.0$ in two-decimal reporting.
3. **Decision:** We **do NOT delete** these 105 records. Deleting them would introduce survivorship bias and falsely teach the machine learning model that farming has 0% failure probability. Keeping them preserves true agricultural risk representation.
4. **Mathematical Safety:** With $\log(1 + \text{Yield})$, a yield of $0.0$ transforms cleanly to $\ln(1 + 0.0) = 0.0$, avoiding division-by-zero or $\ln(0) = -\infty$ arithmetic crashes.

---

## 6. Yield-Unit Inconsistencies & The Coconut Resolution

### The Technical Problem
In the raw dataset, the target column `Yield` exhibited values ranging from $0.0$ to $21,105.0$. Investigation revealed an agronomic unit inconsistency:
* **Field & Horticultural Crops (54 crops):** Grains (Rice, Wheat, Maize), Pulses (Gram, Arhar), Oilseeds (Groundnut, Mustard), Cash Crops (Sugarcane, Cotton), Vegetables (Potato, Onion), Spices (Ginger, Garlic). These are weighed on scales, and production is reported in **metric tonnes**. Yield = **metric tonnes per hectare (t/ha)**, where median yields range from $0.4\text{ t/ha}$ (pulses) to $53.2\text{ t/ha}$ (sugarcane biomass).
* **Coconut (1 crop, 172 records):** In Indian government agricultural reporting (DES), coconut harvests are officially counted by fruit count in **thousands of nuts**, NOT metric tonnes! Thus, Coconut yield is expressed in **nuts per hectare**, where median yield is $8,466.3\text{ nuts/ha}$ and maximum is $21,105.0\text{ nuts/ha}$.

### Technical Resolution
Attempting to predict tonnes/hectare and nuts/hectare using a single continuous regression loss function (such as Mean Squared Error) is physically meaningless and severely distorts gradient calculations. Because official nut-to-weight conversion factors vary widely by husk moisture and variety ($0.8\text{ kg}$ to $1.4\text{ kg}$ per nut), inventing an arbitrary conversion factor would violate academic integrity.

**Action Taken:**
1. Isolated all 172 Coconut records into a dedicated dataset: [`data/processed/crop_yield_coconut.csv`](file:///c:/Major Project/data/processed/crop_yield_coconut.csv).
2. The primary regression dataset [`data/processed/crop_yield_clean.csv`](file:///c:/Major Project/data/processed/crop_yield_clean.csv) (19,517 rows) consists strictly of **weight-based crops with uniform target units: metric tonnes/hectare (t/ha)**.
3. No data was silently discarded; Coconut data remains fully auditable for crop-specific study.

---

## 7. Critical Target Leakage Prevention: Why `Production` Must Be Excluded

### Mathematical Analysis of Target Leakage
In agricultural statistics:
$$\text{Yield} = \frac{\text{Production}}{\text{Area}}$$
where:
* $\text{Production}$ = total harvested weight across the entire district/state (metric tonnes)
* $\text{Area}$ = total land area cultivated (hectares)

If `Production` is provided to a machine learning model as an input feature:
1. Any tree-based regressor (Random Forest or XGBoost) or linear model will immediately discover that predicting $\frac{\text{Production}}{\text{Area}}$ achieves an artificial $R^2 \approx 0.999$ and near-zero error.
2. In real-world agricultural planning, a farmer or extension officer uses our Decision Support System **at sowing or mid-season to decide crop planning and anticipate expected harvest**. Total harvested production is completely unknown until months later!
3. Retaining `Production` as an input would constitute **Target Leakage** (using information available only after the event to predict the event).

**Decision:**
`Production` is **strictly excluded** from all model training and testing feature sets in [`src/data_preparation.py`](file:///c:/Major Project/src/data_preparation.py) and [`src/feature_engineering.py`](file:///c:/Major Project/src/feature_engineering.py). Cultivated land `Area` is retained because farm terrace size is known prior to cultivation.

---

## 8. Feature Engineering Rationale & Formulations

To provide meaningful agronomic signals to the regression models without creating artificial complexity, two input intensity ratios and one target transformation were engineered:

### Feature 1: Fertilizer Intensity per Hectare
$$\text{Fertilizer\_per\_ha} = \frac{\text{Fertilizer}}{\text{Area}} \quad (\text{kg/ha})$$
* **Agricultural Rationale:** Absolute fertilizer application (e.g. 100,000 kg) is uninterpretable without knowing land size. 100,000 kg applied to 1,000 ha ($100\text{ kg/ha}$) represents balanced nourishment, whereas the same 100,000 kg on 10,000 ha ($10\text{ kg/ha}$) indicates severe nutrient deficiency. Normalizing by area provides a landholding-invariant application rate.
* **Empirical Validation:** Mean = $137.17\text{ kg/ha}$, Median = $144.49\text{ kg/ha}$, Min = $94.67\text{ kg/ha}$, Max = $193.61\text{ kg/ha}$. These match official Indian Council of Agricultural Research (ICAR) national application averages ($130-160\text{ kg/ha}$).
* **Division-by-Zero Protection:** Verified $\text{Area} \ge 0.5\text{ ha} > 0$ across all rows.

### Feature 2: Pesticide Intensity per Hectare
$$\text{Pesticide\_per\_ha} = \frac{\text{Pesticide}}{\text{Area}} \quad (\text{kg/ha})$$
* **Agricultural Rationale:** Normalizes plant protection chemicals by cultivated area to capture crop health management intensity.
* **Empirical Validation:** Mean = $0.27\text{ kg/ha}$, Median = $0.27\text{ kg/ha}$, Min = $0.09\text{ kg/ha}$, Max = $0.38\text{ kg/ha}$. Matches Indian national pesticide consumption norms ($0.25-0.35\text{ kg/ha}$).

### Feature 3: Target Logarithmic Stabilization
$$\text{Yield\_log1p} = \ln(1 + \text{Yield})$$
* **Mathematical Rationale:** Raw yield exhibits extreme positive skewness ($+21.57$). Applying $\log_{1p}$ compresses extreme high-biomass outliers (e.g. sugarcane at $165\text{ t/ha}$) while preserving linear ordering for field grains ($1-4\text{ t/ha}$), bringing skewness down to $+1.94$.
* **Inverse Transformation for Prediction:**
  $$\hat{Y} = \exp(\hat{y}_{\text{log1p}}) - 1 = \text{expm1}(\hat{y}_{\text{log1p}})$$
  This guarantees all final user-facing predictions in Phase 4 and Phase 5 will be output in interpretable, original units (metric tonnes/hectare).

---

## 9. Hilly-Region Dataset Extraction

A key differentiator of this major project is its specialization for **mountainous and hilly agro-ecological zones**. In Phase 2, we extracted a dedicated hilly region dataset covering the 11 Indian hilly states:

| Hilly State | Geographic Zone | Total Records (Weight Crops) |
| :--- | :--- | :---: |
| **Uttarakhand** | Western Himalaya | 764 |
| **Assam** | North-East Sub-Himalayan | 708 |
| **Nagaland** | Eastern Himalaya / Patkai | 689 |
| **Meghalaya** | Shillong Plateau / Hilly | 649 |
| **Jammu and Kashmir** | North-Western Himalaya | 631 |
| **Himachal Pradesh** | Western Himalaya | 616 |
| **Manipur** | Eastern Mountain Range | 444 |
| **Tripura** | Tripura Hills | 441 |
| **Mizoram** | Lushai Hills | 416 |
| **Arunachal Pradesh** | Eastern Himalaya | 292 |
| **Sikkim** | Central Himalaya (Organic State) | 226 |
| **Total Hilly Records** | **11 States** | **5,876 records (30.11% of national data)** |

Saved to:
* Complete Hilly Dataset: [`data/processed/crop_yield_hilly_regions.csv`](file:///c:/Major Project/data/processed/crop_yield_hilly_regions.csv) (5,876 rows)
* Hilly Training Split: [`data/processed/crop_yield_hilly_train.csv`](file:///c:/Major Project/data/processed/crop_yield_hilly_train.csv) (4,558 rows)
* Hilly Testing Split: [`data/processed/crop_yield_hilly_test.csv`](file:///c:/Major Project/data/processed/crop_yield_hilly_test.csv) (1,318 rows)

---

## 10. Categorical Encoding Strategy

### Why One-Hot Encoding?
The nominal categorical variables in the yield dataset are:
- `Crop`: 54 categories
- `Season`: 6 categories
- `State`: 30 categories

Total binary one-hot indicators generated: $54 + 6 + 30 = 90$ columns.
1. **Model Suitability:** Both Random Forest and XGBoost excel at splitting on binary indicator features without imposing artificial ordinal rankings (unlike LabelEncoding, which falsely implies that $\text{Crop}_3 > \text{Crop}_2$).
2. **Cardinality Feasibility:** 90 one-hot columns is small and computationally trivial for tabular gradient boosting and decision tree ensembles.
3. **Target Leakage Prevention:** `OneHotEncoder(handle_unknown='ignore')` is fitted **strictly on the training split** (`train_df`), and then used to transform both train and test splits. Test data is never observed during encoder fitting.
4. **Metadata Serialization:** All feature column names and mapping parameters are stored in [`data/processed/feature_metadata.json`](file:///c:/Major Project/data/processed/feature_metadata.json) to guarantee identical column alignment during future Phase 4 Web API inference.

---

## 11. Train/Test Splitting Strategy

### A. Crop Recommendation Dataset: Stratified 80/20 Split
* **Method:** `train_test_split(..., test_size=0.20, stratify=df['label'], random_state=42)`
* **Training Set:** 1,760 rows (80.0%)
* **Testing Set:** 440 rows (20.0%)
* **Stratification Guarantee:** Exactly **80 training samples** and **20 testing samples** for every single one of the 22 crop classes. Prevents class imbalance or sampling bias.
* **Reproducibility:** Seed fixed at `42`.

### B. Crop Yield Dataset: Chronological 80/20 Split
* **Method:** Temporal threshold split on `Crop_Year`:
  $$\text{Train Set} = \{\text{Records with } \text{Crop\_Year} \le 2015\}$$
  $$\text{Test Set} = \{\text{Records with } \text{Crop\_Year} \ge 2016\}$$
* **Training Set:** 15,265 rows (78.2%) spanning 1997 to 2015
* **Testing Set:** 4,252 rows (21.8%) spanning 2016 to 2020
* **Agronomic & Scientific Justification:**
  In agricultural forecasting, practitioners use historical records of past decades to predict future agricultural seasons. A random train/test split allows future weather events and production anomalies (e.g. from 2019) to leak into the training set when predicting past years (e.g. 2005). Chronological splitting strictly evaluates the model's true prospective generalization ability.

---

## 12. Technical Decisions on Feature Scaling & Transformations

### Why Feature Scaling Was OMITTED for Model Inputs
In traditional neural networks or SVMs, feature scaling (`StandardScaler` or `MinMaxScaler`) is mandatory because gradient descent updates depend on Euclidean feature magnitudes.
However, for our planned algorithms:
* **Task A:** Random Forest Classifier
* **Task B:** Random Forest Regressor & XGBoost Regressor

Decision tree split algorithms evaluate thresholds on individual features independently ($\text{Feature}_i \ge \theta$). Monotonic linear transformations (scaling or standardization) do not change the ranking or split points of decision trees. 
Omitting scaling offers two major advantages:
1. **Explainability in Viva:** Farmers and evaluators can view inputs directly in real physical units ($N = 90\text{ kg/ha}$, $\text{pH} = 6.5$, $\text{Rainfall} = 1200\text{ mm}$, $\text{Temperature} = 22^\circ\text{C}$) rather than abstract z-scores ($Z = -0.42$).
2. **Simplified Inference:** Future web API endpoints in Phase 4 do not need to deserialize and maintain scaler state files.

### Why Target Transformation WAS Applied for Yield Regression
Unlike input features, the regression target variable directly determines the loss function gradients ($L_2 = (y - \hat{y})^2$). Because raw yield has heavy positive skewness ($+21.57$), large biomass crops would dominate tree splits. Applying `log1p(Yield)` compresses the variance and reduces skewness to $+1.94$. Both `Yield` and `Yield_log1p` are saved in processed datasets, allowing empirical comparison of raw vs log-transformed targets in Phase 3.

---

## 13. Inventory of Final Processed Deliverables

All generated datasets are stored in [`data/processed/`](file:///c:/Major Project/data/processed):

| Deliverable File | Target Task | Rows | Columns | Description & Contents |
| :--- | :--- | :---: | :---: | :--- |
| `crop_recommendation_clean.csv` | Classification | 2,200 | 8 | Cleaned dataset across all 22 balanced crop classes. |
| `crop_recommendation_train.csv` | Classification | 1,760 | 8 | 80% stratified training partition (80 samples/class). |
| `crop_recommendation_test.csv` | Classification | 440 | 8 | 20% stratified evaluation partition (20 samples/class). |
| `crop_yield_clean.csv` | Regression | 19,517 | 12 | Cleaned weight-based crops (t/ha) with engineered features. |
| `crop_yield_coconut.csv` | Reference | 172 | 10 | Isolated Coconut records (unit = nuts/ha) for auditability. |
| `crop_yield_hilly_regions.csv` | Regression | 5,876 | 12 | Specialized subset covering the 11 Indian hilly states. |
| `crop_yield_train.csv` | Regression | 15,265 | 11 | Unencoded historical training set (1997-2015, no Production). |
| `crop_yield_test.csv` | Regression | 4,252 | 11 | Unencoded prospective testing set (2016-2020, no Production). |
| `crop_yield_train_encoded.csv` | Regression | 15,265 | 98 | Model-ready one-hot encoded training set. |
| `crop_yield_test_encoded.csv` | Regression | 4,252 | 98 | Model-ready one-hot encoded testing set. |
| `crop_yield_hilly_train.csv` | Regression | 4,558 | 11 | Hilly regions historical training set (1997-2015). |
| `crop_yield_hilly_test.csv` | Regression | 1,318 | 11 | Hilly regions prospective testing set (2016-2020). |
| `feature_metadata.json` | API / Inference | – | – | JSON registry of input feature names and encoding metadata. |

---

## 14. Verification & Quality Assurance Summary

Automated testing was executed via [`tests/test_phase2_deliverables.py`](file:///c:/Major Project/tests/test_phase2_deliverables.py) and [`tests/test_phase1_deliverables.py`](file:///c:/Major Project/tests/test_phase1_deliverables.py):

* **Total Phase 2 Test Suites:** 8 suites executed
* **Passed:** 8 / 8 ($100\%$)
* **Regression Check:** Phase 1 test suite (5 suites) also verified at $100\%$ pass rate.
* **Raw Dataset Immutability:** Confirmed `data/raw/` remains completely unmodified (`git status` clean).
* **Target Leakage Assertions:** Confirmed zero presence of `Production` in model training datasets.
* **Division-by-Zero Assertions:** Confirmed zero NaNs and zero infinite values in per-hectare ratios.
* **Stratification & Temporal Integrity:** Confirmed uniform class counts for Dataset A and strict non-overlapping year ranges ($1997-2015$ vs $2016-2020$) for Dataset B.

