<div align="center">

# 🚀 ModelPilot

**Automated Machine Learning Benchmarking & Prediction Platform**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?style=flat-square&logo=streamlit)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=flat-square&logo=scikit-learn)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-008000?style=flat-square)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-02B9F5?style=flat-square)](https://lightgbm.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

*Load → Health Check → Preprocess → Benchmark 12+ Models → Predict. Zero code. Portfolio-grade.*

[Demo](#demo) · [Features](#features) · [Installation](#installation) · [Usage](#usage) · [Screenshots](#screenshots)

---

</div>

## 📖 Overview

**ModelPilot** is a no-code, browser-based AutoML platform built with Streamlit. It lets data scientists, analysts, and students go from a raw dataset to a benchmarked, production-ready ML model in minutes — without writing a single line of code.

Whether you're prototyping a model, exploring a new dataset, or building a portfolio project, ModelPilot handles the entire pipeline from data ingestion to ensemble prediction, all through an elegant, themeable UI.

---

## ✨ Features

### 📂 Flexible Data Ingestion
- **File upload** — CSV, Excel (.xlsx / .xls), JSON, XML
- **URL loading** — GitHub raw files, Kaggle datasets, Google Sheets, or any direct `.csv` / `.xlsx` / `.json` URL
- **Built-in sklearn datasets** — Iris, Breast Cancer, Wine, Digits, Diabetes, California Housing

### 🩺 Dataset Health Check
- Automated health score (0–100) based on missing values, cardinality, and data quality
- Column-level null map, type summary, and schema inspection
- Auto-detection of problem type (Classification vs Regression)
- Smart model recommendations based on dataset characteristics

### 🔬 Exploratory Data Analysis (EDA)
- **Numerical distributions** — histograms with KDE overlays
- **Categorical bar charts** — frequency plots for object columns
- **Correlation heatmap** — Pearson correlation matrix with annotations
- **Pair plots** — scatter matrix for feature relationships
- **Outlier box plots** — IQR-based visualizations

### ⚙️ Preprocessing Pipeline
Configurable, one-click pipeline with full audit log:

| Step | Options |
|------|---------|
| Missing Values | Drop columns above threshold · Fill with median / mean / zero |
| Rows | Drop duplicates · Drop extreme outliers (IQR ×3) · Drop constant columns |
| Encoding | Label Encoder · One-Hot Encoding (OHE) · None |
| Scaling | Standard (Z-score) · MinMax [0,1] · Robust · None |
| Column Removal | Manual multi-select of columns to drop |

Processed dataset is available for download as CSV.

### 🏆 Model Benchmarking (12+ Models)
Cross-validated benchmarking with a progress bar and ranked leaderboard:

**Classification:**
Logistic Regression, SVC, KNN, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, AdaBoost, LightGBM, XGBoost

**Regression:**
Linear Regression, Ridge, Lasso, SVR, KNN, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, AdaBoost, LightGBM, XGBoost

- Configurable CV folds and test split ratio
- Holdout score for the best model
- Downloadable results as CSV

### 🎯 Prediction Engine
- **Single-row prediction** — enter feature values manually or pre-fill from any dataset row
- **Ensemble prediction** — aggregate votes / averaged probabilities across all trained models
- Probability breakdown for classification tasks

### 💡 Insights & Explainability
- **Auto Insights** — natural-language observations about the dataset
- **Feature Importance** — bar chart of the most influential features from the best model
- **Column Statistics** — per-column descriptive stats (mean, std, min, max, skew, nulls, unique count)

### 🎨 UI & Theming
- **Dark / Light mode** toggle
- Custom pill-style navigation bar
- Responsive two-column layouts
- Gradient hero banner with brand typography (Syne font)

---

## 🗂️ Project Structure

```
modelpilot/
│
├── app.py                  # Main Streamlit application & page routing
│
└── utils/
    ├── __init__.py
    ├── preprocessing.py    # Data loading, health scoring, pipeline runner
    ├── benchmarking.py     # Model definitions, CV benchmarking, prediction
    ├── eda.py              # EDA chart functions (distributions, heatmap, etc.)
    ├── insights.py         # Auto insights, feature importance, column stats
    └── theme.py            # CSS tokens, dark/light theme, global styling
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.9 or higher
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/Shiveksingh007/ModelPilot.git
cd ModelPilot

# 2. (Optional but recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`.

---

## 📦 Dependencies

```
streamlit>=1.35.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
requests>=2.31.0
openpyxl>=3.1.0
kagglehub>=0.2.0
xgboost>=2.0.0
lightgbm>=4.0.0
```

---

## 🚀 Usage

### Quickstart Workflow

```
① Load & Health   →   Upload a CSV or paste a Kaggle/GitHub URL.
                        ModelPilot scores data quality and recommends models.

② EDA             →   Explore distributions, correlations, and outliers
                        across all columns visually.

③ Preprocess      →   Configure missing-value handling, encoding, scaling,
                        and column drops. Click Apply → download cleaned CSV.

④ Train Models    →   Select a target column, set CV folds and test split,
                        then benchmark all 12+ models in one click.

⑤ Predict         →   Enter feature values (or pre-fill from a dataset row)
                        and get single-model or ensemble predictions instantly.

⑥ Insights        →   Review auto-generated observations, feature importance
                        rankings, and per-column statistics.
```

### Loading from Kaggle

ModelPilot supports direct Kaggle dataset URLs. Paste a URL like:
```
https://www.kaggle.com/datasets/owner/dataset-name
```
into the URL field and click **Load from URL**. `kagglehub` handles authentication automatically if your Kaggle API credentials are configured.

---

## 📸 Screenshots

| Page | Preview |
|------|---------|
| Load & Health | ![Load & Health](screenshots/01_load_health.png) |
| EDA | ![EDA](screenshots/02_eda.png) |
| Preprocess | ![Preprocess](screenshots/03_preprocess.png) |
| Train Models | ![Train Models](screenshots/04_benchmark.png) |
| Predict | ![Predict](screenshots/05_predict.png) |
| Insights | ![Insights](screenshots/06_insights.png) |

---

## 🗺️ Roadmap

- [ ] Export trained model as `.pkl` / `.joblib`
- [ ] SHAP-based explainability integration
- [ ] Hyperparameter tuning (Optuna / GridSearch)
- [ ] Time-series dataset support
- [ ] Multi-target prediction
- [ ] Docker image for one-command deployment

---

## 🤝 Contributing

Contributions are welcome! Please open an issue first to discuss what you'd like to change.

```bash
# Fork the repo → create a feature branch
git checkout -b feature/your-feature-name

# Commit your changes
git commit -m "feat: add your feature"

# Push and open a Pull Request
git push origin feature/your-feature-name
```

Please follow [PEP 8](https://peps.python.org/pep-0008/) style and keep pull requests focused.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Shivek Singh**

[![GitHub](https://img.shields.io/badge/GitHub-@[YOUR_USERNAME]-181717?style=flat-square&logo=github)](https://github.com/Shiveksingh007)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin)](https://linkedin.com/in/shivek-singh-805454330)

---

<div align="center">

*Built with ❤️ using Streamlit, scikit-learn, XGBoost & LightGBM*

⭐ Star this repo if you found it useful!

</div>
