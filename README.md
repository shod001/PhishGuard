# 🛡️ PhishGuard — Intelligent Phishing URL Detection System



---

## 📁 Project Structure

```
phishing_detector/
│
├── data/
│   ├── generate_dataset.py       # Dataset generator script
│   └── phishing_dataset.csv      # Generated/downloaded dataset
│
├── models/
│   ├── best_model.pkl            # Best trained model (auto-generated)
│   ├── scaler.pkl                # Feature scaler (auto-generated)
│   ├── logistic_regression.pkl   # Logistic Regression model
│   ├── decision_tree.pkl         # Decision Tree model
│   ├── random_forest.pkl         # Random Forest model
│   └── model_metadata.json       # Metrics & configuration
│
├── src/
│   ├── feature_engineering.py    # URL feature extraction (30 features)
│   ├── train.py                  # Model training pipeline
│   └── predict.py                # Inference module
│
├── app/
│   └── streamlit_app.py          # Streamlit web application
│
├── notebooks/
│   └── exploration.ipynb         # Jupyter notebook for EDA
│
├── reports/
│   └── plots/                    # Auto-generated visualisation plots
│       ├── confusion_matrices.png
│       ├── metrics_comparison.png
│       ├── feature_importance.png
│       ├── roc_curves.png
│       ├── class_distribution.png
│       ├── feature_distributions.png
│       └── correlation_heatmap.png
│
├── README.md
└── requirements.txt
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.9+
- pip

### Step 1: Clone the repository
```bash
git clone https://github.com/your-org/phishing-detector.git
cd phishing-detector
```

### Step 2: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Generate dataset
```bash
python data/generate_dataset.py
```
> **Note:** To use a real-world dataset, download the [UCI ML Phishing Websites Dataset](https://archive.ics.uci.edu/dataset/327/phishing+websites) or the [Kaggle Phishing URL Dataset](https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls) and place it as `data/phishing_dataset.csv` with columns `url` and `label` (0=legitimate, 1=phishing).

### Step 4: Train models
```bash
python src/train.py
```
This will:
- Extract 30 features from all URLs
- Train Logistic Regression, Decision Tree, and Random Forest
- Generate all evaluation plots in `reports/plots/`
- Save the best model to `models/`

### Step 5: Run the web application
```bash
streamlit run app/streamlit_app.py
```

Then open your browser at `http://localhost:8501`

---

## 🚀 Usage

### Web Application
1. Navigate to `http://localhost:8501`
2. Enter any URL in the input box
3. Click **Analyse URL**
4. View:
   - Prediction: Phishing / Legitimate
   - Confidence score (%)
   - Risk factors with explanations
   - All 30 extracted feature values

### Example URLs to test:
```
# Legitimate:
https://www.google.com/search?q=python
https://github.com/tensorflow/tensorflow

# Phishing:
http://192.168.1.1/bank/login
http://paypal-verify.account-secure.tk/login.php
http://amazon.com@phishing-site.ru/verify
```

### Command-line inference
```bash
python src/predict.py
```

---

## 📊 Features Extracted (30 total)

| Category | Features |
|----------|----------|
| **Length** | url_length, domain_length, path_length, query_length |
| **Characters** | num_dots, num_hyphens, num_at_symbols, num_percent, num_digits, digit_ratio |
| **Domain** | subdomain_count, has_ip, domain_has_hyphen |
| **Protocol** | uses_https, uses_http |
| **Keywords** | suspicious_keyword_count, has_suspicious_keyword, brand_in_subdomain |
| **Entropy** | domain_entropy, url_entropy |
| **TLD** | suspicious_tld |
| **Other** | num_params, consecutive_digits_in_domain, suspicious_extension |

---

## 🤖 Models Trained

| Model | Description |
|-------|-------------|
| **Logistic Regression** | Linear classifier, fast, interpretable |
| **Decision Tree** | Non-linear, visual decision rules |
| **Random Forest** | Ensemble of 200 trees, highest accuracy |

---

## 📈 Results Summary

The system achieves high performance across all models. See `reports/plots/` for full visualisations including confusion matrices, ROC curves, and feature importance plots.

---

## ⚠️ Disclaimer

This is an academic prototype. No automated phishing detection system is 100% accurate. Always verify suspicious URLs through multiple independent sources.

---


