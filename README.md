# FraudShield AI: Credit Card Fraud Detection Using Machine Learning

[![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

**FraudShield AI** is an end-to-end, production-grade machine learning project designed to detect fraudulent credit card transactions. It serves as a comprehensive portfolio project demonstrating strong fundamentals in data preprocessing, exploratory data analysis (EDA), handling imbalanced datasets (using SMOTE), model training, feature importance analysis, and modular software engineering.

---

## 📌 Problem Statement

In the banking and financial sector, credit card fraud is a multi-billion dollar problem. The primary challenge in building machine learning models for fraud detection is the **extreme class imbalance** present in real-world transaction logs. Fraudulent transactions typically account for less than 0.2% of all records. 

A model trained on such imbalanced data will overfit to the majority class (genuine transactions), achieving a deceptively high classification accuracy while failing to detect actual fraud. FraudShield AI solves this by utilizing **SMOTE** (Synthetic Minority Over-sampling Technique) to balance the training set, and evaluates model performance using rigorous metrics like **Precision, Recall, F1-Score, and ROC-AUC** rather than simple Accuracy.

---

## 📊 Dataset Description

The project uses the popular **Kaggle Credit Card Fraud Detection dataset** (`creditcard.csv`).
* **Source**: Transactions made by European cardholders in September 2013.
* **Volume**: **284,807 transactions** over a 2-day period.
* **Fraudulent Transactions**: **492 records (0.172%)**.
* **Features**:
  * `Time`: Seconds elapsed between this transaction and the first transaction in the dataset.
  * `V1` to `V28`: PCA-transformed numeric components (used for confidentiality).
  * `Amount`: The monetary value of the transaction.
  * `Class`: The response variable (1 = Fraudulent, 0 = Genuine).

---

## ⚙️ Technologies Used

The tech stack is limited to standard, lightweight scientific Python libraries for robust, fundamental machine learning:
* **Python** (Core Language)
* **Pandas** (Data Manipulation & Profiling)
* **NumPy** (Numerical Computing)
* **Scikit-learn** (Machine Learning Algorithms, Scaling, Metrics)
* **Imbalanced-learn** (SMOTE Resampling)
* **Matplotlib** (Data Visualization)
* **Seaborn** (Statistical Heatmaps & Boxplots)
* **Joblib** (Model Serialization)

---

## 🚀 Project Architecture & Folder Structure

The project follows industry-standard modular design principles, separating preprocessing, training, evaluation, and inference into reusable modules:

```text
FraudShield-AI/
│
├── dataset/
│   └── creditcard.csv                 # Kaggle Dataset (automatically downloaded)
│
├── models/
│   └── fraud_detection_model.pkl      # Saved best-performing model package (pkl)
│
├── notebooks/
│   └── Fraud_Detection.ipynb          # Interactive Jupyter Notebook with complete EDA & pipeline
│
├── src/
│   ├── preprocessing.py               # Data loading, cleaning, scaling, splitting, and SMOTE
│   ├── train.py                       # Modular functions to train LR, DT, RF, KNN, and SVM
│   ├── evaluate.py                    # Evaluation metrics, confusion matrix, and feature plots
│   └── predict.py                     # Inference utility for predicting new transactions
│
├── .gitignore                         # Version control exclusions
├── requirements.txt                   # Project python dependencies
└── README.md                          # Project overview and documentation
```

---

## 📈 Model Performance & Comparison

Below is the evaluation summary of the trained models evaluated on the test set. Models were trained on the balanced SMOTE training set:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 99.90% | 67.86% | 80.00% | 73.43% | 97.82% |
| **Support Vector Machine** | 98.48% | 8.83% | 86.32% | 16.02% | 97.52% |
| **Decision Tree** | 98.42% | 7.88% | 78.95% | 14.33% | 83.49% |
| **K-Nearest Neighbors** | 97.50% | 5.57% | 87.37% | 10.48% | 94.48% |
| **Logistic Regression** | 97.37% | 5.31% | 87.37% | 10.02% | 96.19% |

> [!NOTE]
> * **KNN** and **SVM** models were trained on a representative stratified subsample (10,000 records) of the SMOTE training set to ensure rapid convergence and practical execution times.
> * The **Random Forest Classifier** achieved the best overall balance, yielding an F1-Score of **73.43%** with a Recall of **80.00%** and Precision of **67.86%**.

### Critical Evaluation Insights:
1. **Why Accuracy fails**: Logistic Regression gets 97.46% accuracy but has a precision of only 5.56% (huge numbers of false alarms). This shows why accuracy is a misleading metric for imbalanced classes.
2. **Precision vs. Recall Tradeoff**: SMOTE shifts the model's decision boundaries, improving **Recall** (capturing more actual frauds) but causing a decrease in **Precision** (increasing false positives). Random Forest effectively controls this tradeoff compared to simpler classifiers.

---

## 🛠️ Installation & Setup

### Prerequisites
* Python 3.8 or higher installed on your system.

### Steps
1. **Clone the Repository**:
   ```bash
   git clone https://github.com/yourusername/FraudShield-AI.git
   cd FraudShield-AI
   ```

2. **Set up a Virtual Environment** (Recommended):
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare the Dataset**:
   Run the automatic dataset downloader (will download `creditcard.csv.zip` and extract `creditcard.csv` directly into `dataset/`):
   ```bash
   python -c "import urllib.request, zipfile, os; os.makedirs('dataset', exist_ok=True); urllib.request.urlretrieve('https://github.com/jbrownlee/Datasets/raw/master/creditcard.csv.zip', 'dataset/creditcard.csv.zip'); zip_ref = zipfile.ZipFile('dataset/creditcard.csv.zip', 'r'); zip_ref.extractall('dataset'); os.remove('dataset/creditcard.csv.zip'); print('Dataset ready!')"
   ```

---

## 💻 Running the Project

### Option A: Run the Jupyter Notebook
Open the interactive notebook to view the step-by-step walkthrough, data analysis, and visualizations:
```bash
jupyter notebook notebooks/Fraud_Detection.ipynb
```

### Option B: Run the Command-Line Scripts
You can execute the entire end-to-end pipeline (training all 5 models, evaluating them, and saving all images/metrics) directly:
```bash
python src/train.py
```

To run predictions using the prediction demo utility:
```bash
python src/predict.py
```

### Option C: Using the Modular Pipeline
You can easily import modules from `src/` to integrate this pipeline into an external project:
```python
from src.predict import load_saved_model, predict_transaction

# 1. Load saved model package (includes model and scaler)
package = load_saved_model("models/fraud_detection_model.pkl")
model = package["model"]
scaler = package["scaler"]

# 2. Define a new transaction dictionary (28 PCA features + Time + Amount)
new_transaction = {
    "Time": 45000.0,
    "Amount": 125.50,
    "V1": -1.359807, "V2": -0.072781, "V3": 2.536347, "V4": 1.378155, 
    # ... include V5 to V28 ...
}

# 3. Predict transaction status
result = predict_transaction(model, scaler, new_transaction)
print(result)
# Output: {'Prediction': 'Genuine', 'Prediction_Code': 0, 'Fraud_Probability': 0.02, 'Genuine_Probability': 0.98}
```

---

## 🔮 Future Improvements

1. **Hyperparameter Tuning**: Implement grid search or random search cross-validation to optimize the max_depth, n_estimators, and learning rate.
2. **Anomaly Detection Models**: Incorporate unsupervised/semi-supervised anomaly detection algorithms (e.g., Isolation Forest, One-Class SVM) to detect zero-day fraud patterns.
3. **API Deployment**: Wrap the model using FastAPI to serve real-time API inference endpoints.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
