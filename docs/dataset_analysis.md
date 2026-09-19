# Comprehensive Dataset Analysis Report

**Project Title:** Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions  
**Project Phase:** Phase 1 – Project Initialization, Dataset Discovery and Data Understanding  
**Date of Analysis:** September 2026  
**Document Classification:** Academic Project Documentation & Viva Reference  

---

## Executive Summary

The **Smart Agriculture Decision Support System** relies on a dataset-driven methodology to assist farmers, agricultural planners, and extension officers in hilly agro-ecological zones. Rather than deploying fragile, point-sampled physical IoT hardware sensors across mountainous terrain, this project uses authentic, historical agricultural datasets covering multi-year crop cycles, soil characteristics, and environmental parameters.

In Phase 1, two primary datasets were identified, vetted, and ingested into `data/raw/`:
1. **Dataset A (`crop_recommendation.csv`):** Benchmark agricultural dataset containing 2,200 records across 8 soil and climatic features, targeted at multi-class crop suitability recommendation.
2. **Dataset B (`crop_yield.csv`):** Historical agricultural dataset containing 19,689 records across 10 features spanning 1997 to 2020 in India, targeted at comparative crop yield regression modeling with substantial representation of hilly states.

This report provides the full architectural, statistical, and domain analysis of both datasets.

---

## 1. Selected Datasets & Provenance

| Parameter | Dataset A: Crop Recommendation | Dataset B: Crop Yield Prediction |
| :--- | :--- | :--- |
| **File Name** | `crop_recommendation.csv` | `crop_yield.csv` |
| **Location** | `data/raw/crop_recommendation.csv` | `data/raw/crop_yield.csv` |
| **Primary Task** | Multi-Class Classification (Task A) | Comparative Regression (Task B) |
| **Primary Model Scope** | Random Forest Classifier | Random Forest Regressor vs. XGBoost Regressor |
| **Original Source** | Kaggle / Vetted Open Agricultural Repositories | Directorate of Economics & Statistics, Ministry of Agriculture (India) |
| **Time Period** | Consolidated multi-season benchmark | 1997 – 2020 (Historical Annual Records) |
| **Total Rows** | 2,200 | 19,689 |
| **Total Columns** | 8 | 10 |
| **Missing Values** | 0 (0.00%) | 0 (0.00%) |
| **Duplicate Rows** | 0 (0.00%) | 0 (0.00%) |
| **Unique Target Classes / Range** | 22 Crops (100 samples/class) | Numerical Yield: 0.0 to 21,105.0 t/ha |

---

## 2. Rationales for Dataset Selection

### 2.1 Why `crop_recommendation.csv` was Selected
1. **Balanced Multi-Class Ground Truth:** Contains 22 distinct crop types with exactly 100 observations each, avoiding majority-class bias.
2. **Comprehensive Soil & Climate Parameterization:** Covers the essential soil macronutrients (Nitrogen $N$, Phosphorus $P$, Potassium $K$), soil reaction (pH), and micro-climatic drivers (temperature, relative humidity, precipitation).
3. **Agro-Ecological Alignment:** The 22 crops include both temperate/highland crops (apple, coffee, maize, lentil, kidneybeans) and staple/subtropical crops (rice, banana, papaya), enabling multi-elevation recommendations.

### 2.2 Why `crop_yield.csv` was Selected
1. **Direct Empirical Relevance to Hilly Regions:** Out of 19,689 records, **5,899 records (29.96%)** originate from Indian mountainous and hilly states:
   - Uttarakhand: 764 records
   - Assam: 731 records
   - Nagaland: 689 records
   - Meghalaya: 649 records
   - Jammu and Kashmir: 631 records
   - Himachal Pradesh: 616 records
   - Manipur: 444 records
   - Tripura: 441 records
   - Mizoram: 416 records
   - Arunachal Pradesh: 292 records
   - Sikkim: 226 records
2. **Sufficient Temporal Depth:** Spanning 24 years (1997–2020), capturing seasonal variability, drought years, and policy shifts.
3. **Agricultural Inputs Included:** Beyond land area and total production, it records `Annual_Rainfall`, `Fertilizer` (kg), and `Pesticide` (kg), allowing regression models to learn input-yield response curves.

---

## 3. Data Dictionary & Statistical Profiles

### 3.1 Dataset A: Crop Recommendation

| Column | Data Type | Physical Unit | Description | Min | Mean | Median | Max |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `N` | Numeric | Ratio / kg/ha | Nitrogen content in soil | 0.00 | 50.55 | 37.00 | 140.00 |
| `P` | Numeric | Ratio / kg/ha | Phosphorus content in soil | 5.00 | 53.36 | 51.00 | 145.00 |
| `K` | Numeric | Ratio / kg/ha | Potassium content in soil | 5.00 | 48.15 | 32.00 | 205.00 |
| `temperature` | Numeric | °Celsius (°C) | Ambient temperature | 8.83 | 25.62 | 25.60 | 43.68 |
| `humidity` | Numeric | Percentage (%) | Relative air humidity | 14.26 | 71.48 | 80.47 | 99.98 |
| `ph` | Numeric | pH Scale (0–14) | Soil acidity/alkalinity | 3.50 | 6.47 | 6.43 | 9.94 |
| `rainfall` | Numeric | Millimeters (mm) | Total seasonal precipitation | 20.21 | 103.46 | 94.87 | 298.56 |
| `label` | Categorical | String | Recommended crop category | 22 unique crop names |

**Target Variable:** `label` (22 classes: *rice, maize, chickpea, kidneybeans, pigeonpeas, mothbeans, mungbean, blackgram, lentil, pomegranate, banana, mango, grapes, watermelon, muskmelon, apple, orange, papaya, coconut, cotton, jute, coffee*).

#### Exploratory Observations:
- **Class Balance:** Perfectly uniform across all 22 classes (100 samples per class).
- **Nutrient Variability:** Potassium ($K$) exhibits extreme variation (from 5 to 205), showing that certain crops (e.g., grapes and apples) require high potassium levels compared to legumes.
- **pH Spectrum:** Soil pH ranges from strongly acidic (3.50) to alkaline (9.94), matching hillside soil acidity (frequently acidic due to organic leaching) and valley soils.

---

### 3.2 Dataset B: Crop Yield

| Column | Data Type | Physical Unit | Description | Min | Mean | Median | Max |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Crop` | Categorical | String | Cultivated crop (55 varieties) | – | – | – | – |
| `Crop_Year` | Integer | Year | Harvesting year (1997–2020) | 1997 | 2009.13 | 2010 | 2020 |
| `Season` | Categorical | String | Agro-season (Kharif, Rabi, Whole Year, etc.) | – | – | – | – |
| `State` | Categorical | String | Indian State / UT (30 distinct regions) | – | – | – | – |
| `Area` | Float | Hectares (ha) | Land area under cultivation | 0.50 | 179,926.6 | 15,000.0 | 50,808,100 |
| `Production` | Integer / Float | Metric Tonnes | Total harvested agricultural output | 0 | 16,435,941 | 31,605 | 6,326,000,000 |
| `Annual_Rainfall`| Float | Millimeters (mm) | Recorded annual precipitation | 301.3 | 1,437.76 | 1,249.2 | 6,552.7 |
| `Fertilizer` | Float | Kilograms (kg) | Estimated aggregate chemical fertilizer | 54.18 | 24,103,312 | 2,025,978 | 4,835,407,000 |
| `Pesticide` | Float | Kilograms (kg) | Estimated aggregate pesticide applied | 0.09 | 48,848.35 | 3,409.0 | 15,750,510 |
| `Yield` | Float | Tonnes/Hectare | Agricultural productivity ($\frac{\text{Production}}{\text{Area}}$) | 0.00 | 79.95 | 1.03 | 21,105.00 |

**Target Variable:** `Yield` (Numerical continuous, representing metric tonnes per hectare).

---

## 4. Visual Exploratory Findings

### 4.1 Crop Recommendation Class Balance & Nutrient Correlations
![Crop Recommendation Distribution](../docs/figures/crop_rec_distribution.png)
*Figure 1: Uniform distribution of 100 observations across each of the 22 crop classes.*

![Crop Recommendation Correlations](../docs/figures/crop_rec_correlations.png)
*Figure 2: Correlation heatmap among soil nutrients (N, P, K, pH) and climatic features (temperature, humidity, rainfall).*

**Key Observations from Correlation Matrix:**
- **Phosphorus ($P$) and Potassium ($K$):** Show a positive correlation ($r = 0.74$). Specific perennial and fruit crops (such as apples and grapes) demand high levels of both $P$ and $K$.
- **Rainfall vs. Nutrients:** Mild negative correlation with Nitrogen ($r = 0.06$), indicating that high rainfall alone does not dictate soil nutrient richness; nutrient leaching is common in high-precipitation zones.
- **pH Independence:** Soil pH shows minimal linear correlation with macronutrients ($|r| \le 0.17$), indicating it serves as an independent gating feature for crop tolerance.

---

### 4.2 Yield Distribution, Outlier Discovery & Units Discrepancy
![Yield Distribution](../docs/figures/yield_distribution.png)
*Figure 3: Linear vs. Log-Transformed Distribution of Crop Yield.*

**Critical Discovery: The Skewness and Units Discrepancy:**
1. In raw linear space, `Yield` displays extreme positive skewness (mean = 79.95, median = 1.03, max = 21,105.00).
2. Inspection of the highest yield records reveals:
   - **Coconut:** Median yield = 8,466.3, Maximum yield = 21,105.0. In Indian agricultural statistics, coconut production is officially enumerated in **thousands of nuts** rather than metric tonnes.
   - **Sugarcane & Banana:** Average yield = 50–55 t/ha (high biomass crops).
   - **Field Grains & Pulses (Rice, Wheat, Gram):** Average yield = 1.0–3.5 t/ha.
3. Applying a logarithmic transformation $\log(1 + \text{Yield})$ regularizes the continuous distribution into a smooth, multi-modal curve suitable for tree-based ensemble regression.

---

### 4.3 Yield Responses to Rainfall and Fertilizer
![Yield vs Rainfall and Fertilizer](../docs/figures/yield_vs_rainfall_fertilizer.png)
*Figure 4: Bivariate relationship between field crop yield, annual rainfall, and fertilizer intensity (kg/ha).*

**Key Agricultural Insights:**
- **Diminishing Marginal Returns:** Higher fertilizer intensity ($> 200 \text{ kg/ha}$) does not continuously increase yield; points cluster around 2–8 tonnes/hectare, indicating biological saturation.
- **Rainfall Envelope:** Most high-yielding field crops cluster between 800 mm and 2,500 mm of annual rainfall. Beyond 3,500 mm (prevalent in northeastern hilly regions like Meghalaya and Assam), waterlogging or steep terrace runoff can diminish cereal grain yields unless specialized cultivars (e.g., terrace rice) are used.

---

### 4.4 Hilly Region Representation & Comparative Productivity
![Hilly Region Breakdown](../docs/figures/hilly_region_yield_breakdown.png)
*Figure 5: Historical record counts and median field crop yields across 11 Indian hilly and mountainous states.*

**Key Findings for Hilly Region Cultivation:**
1. **Substantial Sample Representation:** The 11 hilly states comprise 5,899 records (~30% of the entire yield dataset), ensuring strong statistical validity.
2. **State-Level Productivity Differences:**
   - **Tripura and Assam:** Exhibit relatively higher median yields (~2.0–2.8 t/ha) due to fertile riverine valleys and temperate low hills.
   - **Himachal Pradesh, Uttarakhand, and J&K:** Feature median yields between 1.2 and 1.8 t/ha for field crops, reflecting colder alpine seasons and terraced geography.
   - **Sikkim and Mizoram:** Exhibit median yields of ~1.0–1.4 t/ha, reflecting steep elevation gradients and limited chemical input intensity (e.g., Sikkim's organic farming framework).

---

## 5. Identified Data Anomalies & Quality Issues

1. **Whitespace in Categorical Fields:**
   - The `Season` column in `crop_yield.csv` contains trailing whitespace padding: `'Whole Year '`, `'Kharif     '`, `'Rabi       '`, `'Autumn     '`, `'Summer     '`, `'Winter     '`.
   - *Resolution for Phase 2:* Apply `.str.strip()` during ingestion.

2. **Crop Yield Unit Heterogeneity:**
   - Tree crops (particularly `Coconut`) use distinct production units (nuts/ha) compared to weight-based agronomic yields (tonnes/ha).
   - *Resolution for Phase 2:* Either exclude non-weight crops during general grain/field yield modeling or build crop-specific scaling models.

3. **Zero-Yield / Zero-Production Anomalies:**
   - A small fraction of records exhibit 0.0 production/yield despite positive cultivation area, corresponding to catastrophic crop failure (e.g., flood, frost, pest infestation) or reporting omissions.
   - *Resolution for Phase 2:* Audit zero-yield rows; distinguish genuine agricultural failure from missing telemetry.

4. **Extreme Skewness in Regressor Target:**
   - Linear tree regression without target transformation or robust loss penalization will over-index on high-magnitude biomass crops.
   - *Resolution for Phase 2:* Evaluate $\log_{1p}(\text{Yield})$ transformation and robust evaluation metrics (MAE, RMSE, $R^2$).

---

## 6. Preprocessing & Engineering Roadmap for Phase 2

In Phase 2, the following systematic steps will be implemented:

```text
data/raw/
   │
   ├── crop_recommendation.csv
   │      ↓
   │   [Feature Scaling: StandardScaler / RobustScaler]
   │      ↓
   │   [Train/Test Split: 80/20 Stratified]
   │      ↓
   │   data/processed/crop_recommendation_train.parquet
   │   data/processed/crop_recommendation_test.parquet
   │
   └── crop_yield.csv
          ↓
       [Whitespace Stripping & Clean Names]
          ↓
       [Crop Unit Normalization / Filtering]
          ↓
       [Categorical Encoding: State, Season, Crop (One-Hot / Target)]
          ↓
       [Target Transformation: log1p(Yield)]
          ↓
       [Train/Test Split: 80/20 Grouped/Stratified]
          ↓
       data/processed/crop_yield_train.parquet
       data/processed/crop_yield_test.parquet
```

---

## 7. Assumptions & Anti-Patterns Explicitly Avoided

To ensure strict academic defense during project viva and technical reviews:

1. **No Fabricated Accuracy or Metrics:** No hypothetical or placeholder accuracy numbers (e.g., *"Our model achieved 98.7% accuracy"*) are stated. Real metrics will only be documented post-training in Phase 3.
2. **No Hardware Pretenses:** We do not claim physical sensors or IoT telemetry are actively deployed in remote mountain slopes; the system's empirical strength is based on verified historical datasets.
3. **No Unwarranted Model Hierarchy:** We do not assume XGBoost will outperform Random Forest; both models will be trained on identical train/test splits in Phase 3 and evaluated scientifically using MAE, RMSE, and $R^2$.
4. **No Premature Architecture:** Complex deep learning models (such as LSTMs or CNNs) are not introduced without domain necessity; interpretable tree ensembles remain the primary focus.

---

## 8. Summary of Phase 1 Deliverables

The project foundation is now fully established:

1. **Clean Directory Layout:** Initialized `data/`, `notebooks/`, `src/`, `models/`, `frontend/`, `backend/`, `docs/`, `tests/`.
2. **Dependencies & Version Control:** Pinned `requirements.txt`, created `.gitignore`, initialized Git repository.
3. **Dataset Ingestion:** Raw datasets stored immutably in `data/raw/` (`crop_recommendation.csv` and `crop_yield.csv`).
4. **Reproducible Inspection Script:** `src/data_inspection.py` executed successfully.
5. **Interactive Exploration Notebook:** `notebooks/01_dataset_exploration.ipynb` created.
6. **Publication Figures:** 5 exploratory charts generated in `docs/figures/`.
7. **Comprehensive Documentation:** `README.md` and `docs/dataset_analysis.md` finalized.
