 # 🌍 XAI One Health Project

> **Explainable AI for Ecological Health Prediction** — Applying machine learning and XAI techniques (SHAP & LIME) to understand the factors driving ecological health outcomes through the One Health lens.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-8A2BE2?style=for-the-badge)](https://shap.readthedocs.io)
[![LIME](https://img.shields.io/badge/LIME-Explainability-00B4D8?style=for-the-badge)](https://lime-ml.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Google Colab](https://img.shields.io/badge/Run%20on-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com)

---

## 📋 Table of Contents

- [About the Project](#-about-the-project)
- [One Health Framework](#-one-health-framework)
- [Dataset](#-dataset)
- [Project Pipeline](#-project-pipeline)
- [Models Used](#-models-used)
- [XAI Methods](#-xai-methods)
- [Results](#-results)
- [Installation](#-installation)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Technologies](#-technologies)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🧬 About the Project

The **XAI One Health Project** bridges machine learning and ecological sciences to predict and explain ecological health levels using the **One Health** framework — a multidisciplinary approach recognizing the interconnection between human, animal, and environmental health.

Traditional ML models are often "black boxes." This project goes further by making predictions **transparent and interpretable** using state-of-the-art Explainable AI techniques (SHAP and LIME), allowing scientists and policymakers to understand *why* a prediction was made.

**Key Goals:**
- Predict the ecological health status of environments (Healthy / Degraded / Critical)
- Identify the most influential features driving ecological outcomes
- Compare SHAP vs LIME explanations for interpretability
- Build an interactive dashboard for result visualization

---

## 🌿 One Health Framework

The One Health initiative recognizes that the health of people, animals, and ecosystems are deeply interconnected. This project classifies dataset features into **three One Health pillars**:

| Pillar | Description | Example Features |
|--------|-------------|-----------------|
| 🧑 **Human Health** | Indicators related to human activity and wellbeing | Population density, sanitation index |
| 🐾 **Animal Health** | Biodiversity and wildlife metrics | Species richness, wildlife stress index |
| 🌱 **Environmental Health** | Ecological and climate variables | Air quality, water quality, soil health |

Feature correlations with the target (ecological health level) were computed across all three pillars to identify the most predictive signals.

---

## 📊 Dataset

**Source:** [Ecological Health Dataset — Kaggle](https://www.kaggle.com/datasets/datasetengineer/ecological-health-dataset)

| Property | Value |
|----------|-------|
| File | `ecological_health_dataset.csv` |
| Task | Multi-class Classification |
| Target Variable | Ecological Health Level |
| Classes | Ecologically Healthy · Ecologically Degraded · Ecologically Critical |
| Train/Test Split | 80% / 20% |
| Class Balancing | SMOTE / `class_weight='balanced'` |

> ⚠️ The dataset exhibits class imbalance — balancing strategies were applied during preprocessing.

---

## 🔄 Project Pipeline

The project follows a structured 10-step pipeline, fully implemented in Google Colab:

```
Step 1  ──▶  Google Colab Setup (GPU verification, Drive mount)
Step 2  ──▶  Kaggle Dataset Download
Step 3  ──▶  Exploratory Data Analysis (EDA)
Step 4  ──▶  Data Preprocessing
               ├── Missing value handling
               ├── Numeric feature selection
               ├── Target encoding (LabelEncoder)
               ├── Train/Test split (80/20)
               └── Feature scaling (StandardScaler)
Step 5  ──▶  Baseline Model Building
Step 6  ──▶  Model Optimization (GridSearchCV)
Step 7  ──▶  XAI with SHAP (Global & Local explanations)
Step 8  ──▶  XAI with LIME (Case-level explanations)
Step 9  ──▶  Interactive Dashboard
Step 10 ──▶  Model Saving & Export
```

---

## 🤖 Models Used

| Model | Purpose | Library |
|-------|---------|---------|
| **Random Forest** | Baseline + feature importance | `scikit-learn` |
| **Gradient Boosting** | Optimized classifier | `scikit-learn` |
| **Logistic Regression** | Interpretable baseline | `scikit-learn` |
| **Decision Tree** | Visual explainability | `scikit-learn` |
| **XGBoost** | Boosted performance | `xgboost` |
| **LightGBM** | Fast gradient boosting | `lightgbm` |

Model selection was guided by both predictive performance and interpretability requirements.

---

## 🔍 XAI Methods

### SHAP (SHapley Additive exPlanations)

SHAP assigns each feature a contribution score based on game theory (Shapley values). Used here for:

- **Global explanations** — Which features matter most across the entire dataset?
- **Local explanations** — Why did the model predict this specific case?
- Visualizations: Summary plots, Waterfall plots, Beeswarm plots

### LIME (Local Interpretable Model-agnostic Explanations)

LIME builds a local linear approximation around a single prediction to explain it. Used for:

- Per-instance prediction explanations
- Side-by-side comparison with SHAP results

### SHAP vs LIME Comparison

Both methods were applied to the same test cases to compare consistency, stability, and ease of interpretation for domain experts.

---

## 📈 Results

> Results below are from the multi-class classification task (3 ecological health classes).

| Model | Test Accuracy | Avg AUC |
|-------|--------------|---------|
| Random Forest (Baseline) | 33% | ~0.50 |
| Random Forest (Optimized) | 48% | — |
| Gradient Boosting | In progress | — |

> ⚠️ **Note:** The baseline model's low accuracy reflects the class imbalance challenge in the dataset. Optimization steps (GridSearchCV, SMOTE) were applied to improve performance.

**Key SHAP Findings:**
- Environmental pillar features showed the highest average SHAP values
- Top features include water quality index, air quality, and biodiversity score
- SHAP and LIME largely agreed on the top 3 influential features per case

---

## 🛠️ Installation

### Prerequisites

- Python 3.10+
- Google Colab (recommended) or local Jupyter environment
- Kaggle API token (`kaggle.json`)

### Google Colab Setup

```python
# 1. Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# 2. Install dependencies
!pip install -q shap lime pandas numpy scikit-learn matplotlib seaborn xgboost lightgbm imbalanced-learn
```

### Local Setup

```bash
# Clone the repository
git clone https://github.com/your-username/xai-one-health.git
cd xai-one-health

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Kaggle Dataset

```bash
# Place your kaggle.json in ~/.kaggle/
mkdir ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Download the dataset
kaggle datasets download datasetengineer/ecological-health-dataset
unzip ecological-health-dataset.zip -d data/
```

---

## 🚀 Usage

### Run in Google Colab

1. Open the notebook in Colab
2. Mount your Google Drive
3. Upload your `kaggle.json` token
4. Run all cells sequentially (Runtime → Run All)

### Run Locally

```bash
# Launch Jupyter
jupyter notebook notebooks/XAI_One_Health_Project.ipynb
```

### Key Code Snippets

```python
# Load and preview data
import pandas as pd
df = pd.read_csv('data/ecological_health_dataset.csv')
print(df.shape)
df.head()

# Train Random Forest
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
rf.fit(X_train_scaled, y_train)

# Generate SHAP explanations
import shap
explainer = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X_test_scaled)
shap.summary_plot(shap_values, X_test_scaled, feature_names=feature_names)
```

---

## 📁 Project Structure

```
xai-one-health/
│
├── 📓 notebooks/
│   └── XAI_One_Health_Project.ipynb    # Main Colab notebook
│
├── 📊 data/
│   └── ecological_health_dataset.csv   # Dataset (download via Kaggle)
│
├── 🖼️ assets/
│   ├── shap_summary_plot.png           # SHAP global summary
│   ├── shap_waterfall.png              # SHAP local explanation
│   ├── lime_explanation.png            # LIME local explanation
│   ├── feature_importance.png          # RF feature importance
│   └── confusion_matrix.png           # Model evaluation
│
├── 💾 models/
│   └── best_model.pkl                  # Saved trained model
│
├── 📄 requirements.txt                 # Python dependencies
├── 📄 README.md                        # This file
└── 📄 LICENSE                          # MIT License
```

---

## 🧪 Technologies

| Category | Tools |
|----------|-------|
| **Language** | Python 3.10+ |
| **ML Framework** | Scikit-learn, XGBoost, LightGBM |
| **Deep Learning** | TensorFlow 2.x |
| **XAI** | SHAP, LIME |
| **Data** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Imbalance** | imbalanced-learn (SMOTE) |
| **Environment** | Google Colab, Jupyter |
| **Data Source** | Kaggle API |

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the project
2. Create your feature branch: `git checkout -b feature/amazing-feature`
3. Commit your changes: `git commit -m 'Add amazing feature'`
4. Push to the branch: `git push origin feature/amazing-feature`
5. Open a Pull Request

Please make sure your code follows the existing style and includes relevant comments.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

## 👤 Author

**Fawz El Houda**
- Kaggle: [@fawzelhouda](https://www.kaggle.com/fawzelhouda)
- GitHub: [Fawz El Houda Ghalba](https://www.linkedin.com/in/fawzelhouda02)

---

## 🙏 Acknowledgements

- [Kaggle — Ecological Health Dataset](https://www.kaggle.com/datasets/datasetengineer/ecological-health-dataset) by Dataset Engineer
- [SHAP Library](https://github.com/slundberg/shap) by Scott Lundberg
- [LIME Library](https://github.com/marcotcr/lime) by Marco Tulio Ribeiro
- [One Health Initiative](https://www.onehealthinitiative.com/) for the conceptual framework
- Google Colab for the free GPU compute environment

---

<div align="center">
  <sub>Built with ❤️ for science, ecology, and explainable AI</sub>
</div>
