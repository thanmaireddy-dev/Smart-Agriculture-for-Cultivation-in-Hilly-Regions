# Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions

**Web application name:** TerraWise · *Intelligent Agriculture. Informed Decisions.*  
**Domain:** Machine Learning & Data-Driven Decision Support for Agriculture  
**Academic Context:** Final-Year B.Tech Computer Science & Engineering Major Project  
**Status:** All five phases complete. The web application, backend and models work together end to end.

---

## Quick start (complete application)

Two terminals, both opened in the project root (`Major Project/`).

**Terminal 1: backend (FastAPI)**
```bash
pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2: frontend (React + Vite)**
```bash
cd frontend
npm install
npm run dev
```

Open **http://127.0.0.1:5173** in a browser. The badge in the top bar must say **Backend connected**.
API documentation: **http://127.0.0.1:8000/docs**

---

## 1. Project Overview

Agriculture in hilly and mountainous terrains faces distinctive challenges: fragmented landholdings, micro-climatic variations, slope-driven soil erosion, uneven nutrient depletion, and reliance on rainfall. Traditional flatland agricultural practices cannot be applied directly to hilly regions without understanding historical agricultural patterns and environmental constraints.

The **Smart Agriculture Decision Support System** is a dataset-driven machine learning decision-support platform designed to empower farmers, agricultural planners, and extension officers in making informed, scientifically grounded decisions.

The completed system answers three operational questions through the TerraWise web application:
1. **Crop Recommendation (Classification):** *Which crop is most suitable for given soil and environmental conditions?*
2. **Crop Yield Prediction (Regression):** *What crop yield (tonnes/hectare) can realistically be expected under given soil, weather, and input conditions?*
3. **Irrigation Guidance (Rule-Based / Explainable):** *What irrigation level or advisory should be considered based on moisture and climate variables?*

The architectural continuum is:
$$\text{Agricultural Data} \longrightarrow \text{Data Preprocessing} \longrightarrow \text{Machine Learning} \longrightarrow \text{Prediction \& Evaluation} \longrightarrow \text{Decision Support Web Dashboard}$$

> **Important Note:** This system is an assistive decision-support tool for farmers and researchers. It is not designed to replace agronomists or professional agricultural extension services.

---

## 2. Dataset-Driven Approach (Why No Physical IoT Sensors)

A common design pitfall in academic agricultural projects is relying on small, physical IoT prototypes (such as ESP32/Arduino microcontrollers and single-point analog soil sensors). While IoT hardware is conceptually attractive, it introduces significant vulnerabilities in production and research settings:
* **Fragility in Mountainous Terrain:** Physical sensors suffer rapid wear, calibration drift, power instability, and signal degradation under harsh hilly weather and steep topography.
* **Point-Sample Bias:** A single physical probe measures a few cubic centimeters of topsoil, failing to reflect terrace gradients or historical multi-season trends.
* **Lack of Historical Depth:** Physical prototypes cannot supply years of historical crop cycles, extreme weather events, or yield outcomes.

Instead, this project adopts a **rigorous dataset-driven approach** utilizing authenticated, multi-year historical agricultural datasets sourced from government agencies (e.g., Directorate of Economics and Statistics, Ministry of Agriculture & Farmers Welfare, India) and vetted open research repositories. This ensures:
- Statistical validity across thousands of seasonal records.
- Coverage of diverse regional crops and hilly states.
- High reproducibility without dependence on physical hardware failures.

---

## 3. Planned Machine Learning Algorithms

To maintain scientific integrity and academic rigor, the ML scope is focused on well-grounded ensemble algorithms:

### Task A: Crop Recommendation (Multi-Class Classification)
* **Primary Algorithm:** **Random Forest Classifier**
* **Input Parameters:** Soil Nitrogen ($N$), Phosphorus ($P$), Potassium ($K$), Soil pH, Temperature (°C), Humidity (%), Rainfall (mm).
* **Output:** Recommended crop type (22 distinct crop categories).

### Task B: Crop Yield Prediction (Regression & Model Comparison)
* **Algorithms Compared:**
  1. **Random Forest Regressor** (Bagging ensemble of decision trees)
  2. **XGBoost Regressor** (Extreme Gradient Boosting sequentially minimizing residual loss)
* **Inputs:** Crop name, cropping season, state, cultivated area, annual rainfall, fertilizer usage, pesticide usage (plus fertilizer and pesticide per hectare, calculated by the backend). `Production` is excluded to prevent target leakage.
* **Target Output:** Crop Yield (tonnes/hectare).
* **Evaluation Metrics:** Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), Coefficient of Determination ($R^2$).
* **Result:** Random Forest was selected. On the held-out hilly-state test set (2016–2020) it reached MAE 0.504 t/ha, RMSE 1.725 t/ha, R² 0.945 (XGBoost: 0.833, 2.345, 0.898).

### Task C: Irrigation Guidance
* **Approach:** Explainable, rule-based guidance from rainfall, temperature and humidity thresholds taken from the quartiles of the crop recommendation dataset. Indicative only: no water quantity or schedule.

---

## 4. Development Roadmap

The project is structured into five sequential phases:

| Phase | Description | Status |
| :--- | :--- | :--- |
| **Phase 1** | **Project Initialization, Dataset Discovery & Data Understanding** | **Completed** |
| **Phase 2** | **Data Preprocessing, Feature Engineering & Cleaning** | **Completed** |
| **Phase 3** | **Machine Learning Model Development & Scientific Comparison** | **Completed** |
| **Phase 4** | **Backend API & Decision Support Engine Development** | **Completed** |
| **Phase 5** | **Web Dashboard Interface (TerraWise), Integration & End-to-End Testing** | **Completed** |

---

## 5. Technology Stack

* **Programming Language:** Python 3.13+
* **Data Processing & Analytics:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn, XGBoost, Joblib
* **Data Visualization:** Matplotlib, Seaborn
* **Backend API:** FastAPI, Uvicorn, Pydantic
* **Interactive Exploration:** Jupyter Notebook
* **Frontend:** React 19, Vite 8, plain CSS, HTML, JavaScript; fonts Playfair Display + DM Sans (bundled locally via Fontsource)
* **Testing:** Pytest (Phases 1–5), Playwright browser check (Phase 5, optional)

---

## 6. Directory Structure

```text
Major Project/
├── data/
│   ├── raw/                           # Immutable original datasets
│   │   ├── crop_recommendation.csv
│   │   └── crop_yield.csv
│   └── processed/                     # Cleaned, model-ready datasets (Phase 2)
│       ├── crop_recommendation_clean.csv
│       ├── crop_recommendation_train.csv
│       ├── crop_recommendation_test.csv
│       ├── crop_yield_clean.csv
│       ├── crop_yield_coconut.csv
│       ├── crop_yield_hilly_regions.csv
│       ├── crop_yield_train.csv
│       ├── crop_yield_test.csv
│       ├── crop_yield_train_encoded.csv
│       ├── crop_yield_test_encoded.csv
│       ├── crop_yield_hilly_train.csv
│       ├── crop_yield_hilly_test.csv
│       └── feature_metadata.json
├── notebooks/                         # Interactive Jupyter notebooks
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── 03_model_development.ipynb
├── src/                               # Modular Python source modules
│   ├── __init__.py
│   ├── data_inspection.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── data_preparation.py
│   ├── train_crop_recommendation.py
│   ├── train_crop_yield.py
│   └── generate_confusion_matrix.py   # 22x22 confusion matrix (Phase 4)
├── models/                            # Serialized model binaries & metadata (Phase 3)
│   ├── crop_recommendation_rf.joblib
│   ├── crop_yield_rf.joblib
│   ├── crop_yield_xgboost.joblib
│   └── model_metadata.json
├── frontend/                          # TerraWise web interface (Phase 5, React + Vite)
│   ├── .env.example                   # VITE_API_BASE_URL (backend address)
│   ├── package.json                   # npm scripts: dev, build, preview
│   ├── index.html
│   ├── public/figures/                # Copy of the real confusion matrix image
│   └── src/
│       ├── main.jsx, App.jsx          # Entry point, page navigation, /health check
│       ├── config.js                  # The ONE place the backend URL is set
│       ├── api.js                     # All backend calls + error handling
│       ├── styles.css                 # Design system (beige, plum, maroon, gold)
│       ├── data/                      # categories.json (from model metadata), modelResults.js (Phase 3 results)
│       ├── utils/                     # validation, usePrediction hook, formatting
│       ├── components/                # Navbar, Footer, HealthStatus, form fields, feedback, icons, illustration
│       └── pages/                     # Home, Crop Recommendation, Yield Prediction, Irrigation, Model Insights, About
├── backend/                           # REST API application (Phase 4)
│   ├── __init__.py
│   ├── main.py                        # FastAPI app: routes, CORS, error handlers, startup
│   ├── schemas.py                     # Pydantic request/response models (input validation)
│   ├── model_loader.py                # Loads models once, keeps them in memory, selects yield model
│   ├── README.md                      # Backend developer notes
│   └── services/
│       ├── crop_recommendation.py     # RF Classifier inference service
│       ├── yield_prediction.py        # RF/XGBoost Regressor inference service
│       └── irrigation_guidance.py    # Rule-based irrigation advisory engine
├── docs/                              # Academic reports & viva documentation
│   ├── figures/                       # Exploratory & model evaluation charts
│   │   ├── confusion_matrix_crop_recommendation.png  # 22x22 classifier matrix (Phase 4)
│   │   └── confusion_matrix_data.csv                 # Matrix numerical data (Phase 4)
│   ├── dataset_analysis.md            # Phase 1 dataset analysis
│   ├── phase2_data_preprocessing.md   # Phase 2 preprocessing report
│   ├── phase3_model_development.md    # Phase 3 model development report
│   ├── phase4_backend_development.md  # Phase 4 backend documentation
│   ├── phase5_frontend_and_integration.md  # Phase 5 frontend, integration and testing
│   └── confusion_matrix_explanation.md  # Academic confusion matrix explanation
├── tests/                             # Automated test suites
│   ├── __init__.py
│   ├── test_phase1_deliverables.py
│   ├── test_phase2_deliverables.py
│   ├── test_phase3_deliverables.py
│   ├── test_phase4_backend.py         # Phase 4 backend API tests (17 tests)
│   ├── test_phase5_frontend.py        # Phase 5 frontend/backend consistency tests (9 tests)
│   └── e2e_browser_check.py           # Phase 5 browser end-to-end check (run manually)
├── .gitignore                         # Git exclusions
├── requirements.txt                   # Pinned project dependencies
└── README.md                          # Project root documentation
```

---

## 7. Reproduction & Execution

### Phase 1: Data Understanding & Exploration
```bash
python src/data_inspection.py
python tests/test_phase1_deliverables.py
```

### Phase 2: Preprocessing, Feature Engineering & Cleaning
```bash
python src/data_preparation.py
python tests/test_phase2_deliverables.py
```

### Phase 3: Model Training & Scientific Comparison

> **Note:** the trained model files in `models/` (`*.joblib`, `model_metadata.json`) are not stored in this repository because the yield Random Forest is about 130 MB, over GitHub's 100 MB file limit. Run the two training scripts below once after cloning to create them before starting the backend.

```bash
# Train Crop Recommendation Classifier
python src/train_crop_recommendation.py

# Train & Compare Crop Yield Regressors (Random Forest vs. XGBoost)
python src/train_crop_yield.py

# Run Phase 3 automated test suite
python tests/test_phase3_deliverables.py
```

### Phase 4: Backend API & Decision Support Engine

Run all commands from the project root (the folder containing `backend/` and `models/`).

**Install dependencies** (scikit-learn is pinned to 1.5.2, the version the models were saved with):
```bash
pip install -r requirements.txt
```

**Start the API server:**
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

**Open the interactive API documentation:** http://127.0.0.1:8000/docs
(model status: http://127.0.0.1:8000/health)

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Basic application information |
| GET | `/health` | Backend and model status |
| POST | `/api/crop-recommendation` | Predict a suitable crop |
| POST | `/api/yield-prediction` | Predict crop yield (tonnes per hectare) |
| POST | `/api/irrigation-guidance` | Rule-based irrigation guidance |

**Regenerate the confusion matrix (mandatory academic artifact):**
```bash
python src/generate_confusion_matrix.py
```

**Run all tests (Phases 1-5):**
```bash
python -m pytest tests -v
```
Each test file can also be run on its own, e.g. `python tests/test_phase4_backend.py`.

Details: [docs/phase4_backend_development.md](docs/phase4_backend_development.md), [docs/confusion_matrix_explanation.md](docs/confusion_matrix_explanation.md)

### Phase 5: Web Application (TerraWise), Integration & Testing

#### Prerequisites

| Software | Version | Check with |
|---|---|---|
| Python | 3.10 or newer (developed with 3.13) | `python --version` |
| Node.js | 20.19+ or 22.12+ (required by Vite 8) | `node --version` |
| npm | comes with Node.js | `npm --version` |
| A modern browser | Chrome, Edge or Firefox | |

#### Installation (once)

From the project root:
```bash
# optional but recommended: a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate      # macOS / Linux

pip install -r requirements.txt

cd frontend
npm install
copy .env.example .env           # Windows   (macOS / Linux: cp .env.example .env)
cd ..
```
The `.env` file is optional: without it the frontend uses `http://127.0.0.1:8000`.

#### Running the backend

From the project root:
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Wait for `Application startup complete.` (loading the 130 MB yield model takes a few seconds).

#### Running the frontend

In a second terminal:
```bash
cd frontend
npm run dev
```

#### Accessing the application

- Web application: **http://127.0.0.1:5173**
- Backend API documentation: **http://127.0.0.1:8000/docs**
- Backend status: http://127.0.0.1:8000/health

Optional production build: `npm run build` then `npm run preview` (serves the build at http://127.0.0.1:4173).

#### Tests

```bash
python -m pytest tests -v                                  # Phases 1-5 (the backend server does not need to be running)
```
Browser end-to-end check (both servers running; uses Playwright):
```bash
pip install playwright
python -m playwright install chromium
python tests/e2e_browser_check.py
```

#### Troubleshooting

| Problem | Cause and fix |
|---|---|
| Top bar says **Backend disconnected** / "Cannot reach the backend" | The backend is not running. Start it with the backend command above, from the project root. |
| Backend runs but the frontend still cannot reach it | Wrong API URL. Check `frontend/.env` (`VITE_API_BASE_URL=http://127.0.0.1:8000`) and restart `npm run dev` after editing it. |
| Top bar says **Model unavailable** | A `.joblib` file in `models/` is missing or could not be loaded. Read the `[MODEL LOADER]` lines in the backend terminal. Install the pinned versions with `pip install -r requirements.txt` (scikit-learn 1.5.2). |
| `ModuleNotFoundError: No module named 'fastapi'` (or pandas, sklearn, ...) | Dependencies are missing: `pip install -r requirements.txt` (activate the virtual environment first if you use one). |
| `'npm' is not recognized` / `vite: not found` | Install Node.js, then run `npm install` inside `frontend/`. |
| `Error: Port 5173 is already in use` | Another dev server is running. Close it, or run `npm run dev -- --port 5174` and open that port. |
| `[Errno 10048]` / address already in use on port 8000 | Another backend is running. Close it, or start on another port (`--port 8001`) and set `VITE_API_BASE_URL=http://127.0.0.1:8001` in `frontend/.env`. |
| `ModuleNotFoundError: No module named 'backend'` | The backend command was run from the wrong folder. Run it from the project root, not from `backend/`. |

Details: [docs/phase5_frontend_and_integration.md](docs/phase5_frontend_and_integration.md)
