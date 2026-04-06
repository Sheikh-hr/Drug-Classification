# Drug Classification using Machine Learning

A supervised machine learning project that predicts the most suitable drug based on patient medical attributes.

The system uses classification algorithms to recommend a drug based on:

* Age
* Sex
* Blood Pressure
* Cholesterol Level
* Sodium-to-Potassium Ratio (Na_to_K)

---

## Problem Statement

Given patient health attributes, predict which drug should be prescribed.

This is a multi-class classification problem solved using:

* Logistic Regression
* Decision Tree
* Support Vector Machine (SVM)

The final prediction is made using the trained SVM model.

---

## Dataset Features

| Feature     | Description                          |
| ----------- | ------------------------------------ |
| Age         | Patient age                          |
| Sex         | Male / Female                        |
| BP          | Blood Pressure (LOW / NORMAL / HIGH) |
| Cholesterol | NORMAL / HIGH                        |
| Na_to_K     | Sodium-to-Potassium ratio            |

Target Variable:

* Drug type (drugA, drugB, drugC, drugX, drugY)

---

## Machine Learning Pipeline

### 1. Data Preprocessing

* Label encoding for categorical features
* Feature scaling using StandardScaler
* Train-test split

### 2. Models Used

* Logistic Regression
* Decision Tree Classifier
* Support Vector Machine (SVC)

### 3. Evaluation Metrics

* Accuracy Score
* Confusion Matrix
* Classification Report
* ROC-AUC Score

---

## User Input Prediction Function

```python
def get_user_input():
    age = int(input("Age: "))
    sex = input("Sex (M/F): ")
    bp = input("BP (LOW/NORMAL/HIGH): ")
    chol = input("Cholesterol (NORMAL/HIGH): ")
    na_to_k = float(input("Na_to_K: "))

    sex = 1 if sex.upper() == 'M' else 0
    bp = {'LOW': 0, 'NORMAL': 1, 'HIGH': 2}.get(bp.upper(), 1)
    chol = {'NORMAL': 0, 'HIGH': 1}.get(chol.upper(), 1)

    user_data = pd.DataFrame(
        [[age, sex, bp, chol, na_to_k]],
        columns=['Age', 'Sex', 'BP', 'Cholesterol', 'Na_to_K']
    )

    user_data_scaled = scaler.transform(user_data)
    return user_data_scaled
```

---

## Installation

Clone repository:

```bash
git clone https://github.com/harisawan115/drug-classification.git
cd drug-classification
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run training:

```bash
python classification.py
```

Or open Jupyter notebook:

```bash
jupyter notebook
```

---

## Performance

* Multi-class classification
* Feature scaling improves SVM performance
* Clean preprocessing pipeline
* Suitable for medical decision-support prototype systems

---

## Limitations

* Small dataset size
* Not clinically validated
* Intended for academic purposes only

---

## Future Improvements

* Hyperparameter tuning with GridSearchCV
* Cross-validation
* Deployment using Flask or Streamlit
* Convert into REST API
* Add model persistence using joblib

---

## Author

Haris Awan
Portfolio: [https://haris-awan.vercel.app](https://haris-awan.vercel.app)
