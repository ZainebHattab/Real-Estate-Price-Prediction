# 🏠 House Price Prediction — Artificial Neural Network

> Predicting residential house sale prices using a deep ANN trained on the [Kaggle House Prices dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques).

---

## 📌 Project Overview

This project walks through the full machine learning pipeline — from raw data exploration to a production-ready neural network — to predict house sale prices with high accuracy.

| Metric | Value |
|--------|-------|
| **Model** | Artificial Neural Network (Keras) |
| **Dataset** | Kaggle House Prices (Ames, Iowa) |
| **Target** | SalePrice (log-transformed) |
| **Evaluation** | RMSLE, MAE, RMSE, R² |

---

## 🗂️ Repository Structure

```
📦 house-price-prediction-ann/
├── 📓 House_Prediction_ANN.ipynb   # Main notebook
├── 📄 README.md                    # This file
├── 📊 submission.csv               # Kaggle submission (generated)
├── 🖼️ saleprice_distribution.png  # EDA plots (generated)
├── 🖼️ correlation_heatmap.png
├── 🖼️ training_curves.png
└── 🖼️ prediction_analysis.png
```

---

## ⚙️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-red?logo=keras)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-grey?logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-purple?logo=pandas)
![Seaborn](https://img.shields.io/badge/Seaborn-teal)

---

## 🔬 Methodology

### 1. Exploratory Data Analysis
- Distribution of SalePrice (original vs log-transformed)
- Missing value analysis by feature
- Correlation heatmap (top 15 features)
- Scatter plots: key features vs SalePrice

### 2. Preprocessing
| Step | Technique |
|------|-----------|
| Drop sparse columns | Threshold > 45% missing |
| Fill numeric NaN | Median imputation |
| Fill categorical NaN | Mode imputation |
| Encode categoricals | Label Encoding |
| Scale features | StandardScaler |
| Transform target | `log1p(SalePrice)` |

### 3. Feature Engineering
New features derived from domain knowledge:
- `TotalSF` = Basement + 1st Floor + 2nd Floor area
- `TotalBathrooms` = All bathrooms (weighted half-baths)
- `HouseAge` = Year Sold − Year Built
- `RemodAge` = Year Sold − Year Remodeled
- `IsNew` = House sold in the same year it was built

### 4. ANN Architecture

```
Input (N features)
     │
 Dense(256) → BatchNorm → ReLU → Dropout(0.3)
     │
 Dense(128) → BatchNorm → ReLU → Dropout(0.3)
     │
 Dense(64)  → BatchNorm → ReLU → Dropout(0.2)
     │
 Dense(32)  → ReLU
     │
 Dense(1)   → Output (regression)
```

- **Loss:** Huber (robust to outliers)
- **Optimizer:** Adam + ReduceLROnPlateau
- **Regularization:** EarlyStopping (patience=25) + Dropout

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/house-price-prediction-ann.git
cd house-price-prediction-ann
```

### 2. Install dependencies
```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn
```

### 3. Download the data
```bash
# Option A: Kaggle CLI
kaggle competitions download -c house-prices-advanced-regression-techniques
unzip house-prices-advanced-regression-techniques.zip

# Option B: Download manually from
# https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data
```

### 4. Run the notebook
```bash
jupyter notebook House_Prediction_ANN.ipynb
```

---

## 📈 Results

| Metric | Validation Set |
|--------|---------------|
| MAE    | ~$15,000      |
| RMSE   | ~$25,000      |
| R²     | ~0.90+        |
| RMSLE  | ~0.12         |

> Results may vary slightly depending on random seed and TensorFlow version.

---

## 🔮 Potential Improvements

- [ ] Blend ANN with **XGBoost / LightGBM** (stacking ensemble)
- [ ] Use **Target Encoding** instead of Label Encoding
- [ ] Automated hyperparameter search with **Keras Tuner** or **Optuna**
- [ ] **K-Fold Cross-Validation** for more robust evaluation
- [ ] **SHAP values** for feature importance and interpretability

---

## 📚 References

- [Kaggle House Prices Competition](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- [TensorFlow Keras API](https://www.tensorflow.org/api_docs/python/tf/keras)
- [Scikit-learn Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

*Made with ❤️ for learning and portfolio purposes.*
