# Flight Price Prediction

## Project Overview

This project analyzes flight pricing data to uncover patterns, relationships, and key drivers of ticket prices across different flight classes. Using machine learning techniques, we build predictive models to estimate flight prices and classify flight types based on their characteristics.

**Key Objectives:**
- Exploratory analysis of flight pricing trends across routes, seasons, and booking windows
- Predictive modeling of flight prices (regression) and flight classes (classification)
- Identification of features that most influence flight pricing decisions
- Comparison of multiple machine learning algorithms for performance and interpretability

---

## Authors

- **Lina Cheung** (lc3749)
- **Rujula Pradeep** (rp3248)
- **Aditya Nangia** (an3325)
- **Addrish Roy** (ar4613)
- **Molly Verhaaren** (mcv2150)

**Course:** COMSW 4995 Applied Machine Learning (Columbia University)

---

## Dataset

### Input Files

The project uses two cleaned CSV datasets:

| File | Description |
|------|-------------|
| `business.csv` | Business class flight records with pricing |
| `economy.csv` | Economy class flight records with pricing |

**Expected Columns:** (May include)
- `price` — Flight ticket price (target for regression)
- `airline` — Airline operator
- `route` — Flight route/destination
- `days_left` — Days until departure
- `flight_class` — Cabin class (Business/Economy)
- `departure_time` — Time of day for departure
- `arrival_time` — Time of day for arrival
- `duration` — Flight duration
- Other relevant features (check data dictionary)

### Data Placement

Place both CSV files in the project root directory or a `data/` folder:

```
project/
├── business.csv
├── economy.csv
├── notebook.ipynb
└── README.md
```

---

## Project Structure

### Notebook Workflow

The Jupyter notebook (`notebook.ipynb`) follows this pipeline:

1. **Data Loading & Merging**
   - Load `business.csv` and `economy.csv`
   - Merge datasets with proper class labeling

2. **Data Preprocessing**
   - Handle missing values (imputation/removal)
   - Standardize numerical features
   - Encode categorical variables
   - Feature scaling and normalization

3. **Exploratory Data Analysis (EDA)**
   - Feature distributions and summary statistics
   - Correlation analysis and heatmaps
   - Relationship between price and key features:
     - City destination
     - Days left before departure
     - Flight class
     - Airline
     - Departure/arrival times
   - Price trends over time/season
   - Outlier detection and visualization

4. **Feature Engineering** (as needed)
   - Create new features from existing ones
   - Select most predictive features
   - Handle multicollinearity

5. **Regression Modeling** (Price Prediction)
   - Models evaluated:
     - Linear Regression
     - Decision Trees
     - Random Forests
     - Gradient Boosting (GBM, XGBoost, LightGBM)
     - Neural Networks (LSTM, GRU)
   - Train/test split and cross-validation
   - Hyperparameter tuning

6. **Classification Modeling** (Flight Class Prediction)
   - Models evaluated:
     - Logistic Regression
     - Decision Trees
     - Gradient Boosted Classifiers
     - Neural Networks
   - Class balance assessment and handling
   - Performance evaluation

7. **Model Evaluation & Comparison**
   - Visualize predictions vs. actual values
   - Compare models across metrics
   - Feature importance analysis
   - Final model selection

---

## Installation & Setup

### Prerequisites

- Python 3.7 or higher
- pip (Python package manager)

### Required Dependencies

Install all dependencies using:

```bash
pip install numpy pandas scikit-learn tensorflow matplotlib seaborn xgboost lightgbm
```

Or create a `requirements.txt` with:

```
numpy>=1.19.0
pandas>=1.1.0
scikit-learn>=0.24.0
tensorflow>=2.4.0
matplotlib>=3.3.0
seaborn>=0.11.0
xgboost>=1.3.0
lightgbm>=3.1.0
jupyter>=1.0.0
```

Then install:

```bash
pip install -r requirements.txt
```

---

## How to Use

### Step 1: Prepare Data

Ensure `business.csv` and `economy.csv` are in the project directory or `data/` folder.

### Step 2: Open the Notebook

```bash
jupyter notebook notebook.ipynb
```

Or open directly in VS Code with Jupyter extension.

### Step 3: Run All Cells

Execute the notebook sequentially from top to bottom:
- **Cell 1-5:** Data loading and preprocessing
- **Cell 6-12:** Exploratory Data Analysis
- **Cell 13-25:** Regression modeling
- **Cell 26-35:** Classification modeling
- **Cell 36-40:** Model comparison and visualization

### Step 4: View Results

All visualizations (charts, heatmaps, model comparisons) are generated inline within the notebook.

---

## Methodology

### Preprocessing

- **Missing Values:** Handled via imputation (mean/median) or removal depending on data context
- **Standardization:** Numerical features scaled to mean=0, std=1 (StandardScaler)
- **Encoding:** Categorical variables encoded using one-hot or label encoding
- **Feature Scaling:** Applied before training tree-based and neural network models

### Exploratory Data Analysis (EDA)

Key visualizations include:
- **Price Distribution:** Histogram and KDE plots by class
- **Feature Relationships:** Scatter plots (e.g., days_left vs. price)
- **Correlation Heatmap:** Feature correlations with price and each other
- **Categorical Analysis:** Box plots of price by airline, destination, time of day
- **Temporal Trends:** Price patterns over booking window

### Regression Models (Price Prediction)

| Model | Type | Strengths | Use Case |
|-------|------|-----------|----------|
| Linear Regression | Baseline | Interpretable, fast | Baseline comparison |
| Decision Trees | Tree-based | Non-parametric, handles non-linearity | Captures feature interactions |
| Random Forests | Ensemble | Robust, feature importance | Production-ready |
| GBM/XGBoost/LightGBM | Gradient Boosting | High accuracy, handles complex patterns | Best performance |
| LSTM/GRU | Neural Networks | Sequential modeling, deep learning | Time-series patterns |

**Evaluation Metrics:**
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE) / Root Mean Squared Error (RMSE)
- R² Score
- Mean Absolute Percentage Error (MAPE)

### Classification Models (Flight Class Prediction)

| Model | Strengths |
|-------|-----------|
| Logistic Regression | Baseline, interpretable probabilities |
| Decision Trees | Non-linear decision boundaries |
| Gradient Boosted Classifiers | High accuracy, feature importance |
| Neural Networks | Complex pattern recognition |

**Evaluation Metrics:**
- Accuracy
- Precision, Recall, F1-Score
- ROC-AUC Score
- Confusion Matrix

---

## Model Evaluation

### Regression Performance Comparison

Models are compared using:
- RMSE (lower is better)
- R² Score (higher is better, 0-1 scale)
- MAE for interpretability

### Classification Performance Comparison

Models are compared using:
- Accuracy (overall correctness)
- F1-Score (balanced precision-recall)
- ROC-AUC (discrimination ability)

### Feature Importance

Generated from tree-based models (Random Forests, XGBoost) to identify which features most influence:
- Flight price (regression)
- Flight class (classification)

---

## Outputs & Visualizations

The notebook generates the following outputs:

### Charts & Plots
- Price distributions by class
- Feature vs. price scatter plots
- Correlation heatmaps
- Feature importance bar charts
- Model prediction error distributions
- ROC curves and confusion matrices

### Model Performance Tables
- Regression metrics (RMSE, MAE, R²) for all models
- Classification metrics (Accuracy, Precision, Recall, F1, AUC) for all models
- Hyperparameter tuning results

### Interpretability
- Feature importance rankings
- Coefficient analysis (Linear Regression)
- Partial dependence plots (if applicable)

---

## Key Findings

(To be populated after running analysis)

- Which features most strongly correlate with price?
- How does booking window (days_left) affect pricing?
- Are there significant price differences by airline or destination?
- Which model achieves best predictive performance?
- Are business and economy classes easily distinguishable?

---

## Requirements

See `requirements.txt` for full list. Core packages:

- **numpy** — Numerical computing
- **pandas** — Data manipulation and analysis
- **scikit-learn** — Machine learning algorithms
- **tensorflow** — Deep learning (LSTM, GRU, Neural Networks)
- **matplotlib** — Static visualizations
- **seaborn** — Statistical data visualization
- **xgboost** — Gradient boosted trees
- **lightgbm** — Fast gradient boosting
---

## References & Resources


- **scikit-learn Documentation:** https://scikit-learn.org/
- **TensorFlow/Keras:** https://www.tensorflow.org/
- **XGBoost:** https://xgboost.readthedocs.io/
- **LightGBM:** https://lightgbm.readthedocs.io/
- **Pandas Documentation:** https://pandas.pydata.org/

---

## Notes

- **Data Privacy:** Ensure all flight data complies with privacy regulations before publishing
- **Class Imbalance:** If business/economy classes are imbalanced, consider SMOTE or class weighting
- **Reproducibility:** Set random seeds (`np.random.seed()`, `tf.random.set_seed()`) for consistent results
- **Hyperparameter Tuning:** Use GridSearchCV or RandomizedSearchCV for comprehensive model optimization
- **Cross-Validation:** Apply k-fold cross-validation to avoid overfitting

---

## License

This project is for educational purposes as part of COMSW 4995 (Columbia University).

---

**Last Updated:** March 2026