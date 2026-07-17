# 💳 Credit Card Fraud Detection using Machine Learning

A Machine Learning project that detects fraudulent credit card transactions using the **Random Forest Classifier**.

---

## 📌 Project Overview

Credit card fraud is one of the biggest challenges faced by banks and financial institutions. Since millions of transactions occur every day, manually identifying fraudulent transactions is nearly impossible.

This project uses Machine Learning to automatically classify transactions as either:

- ✅ Normal Transaction (Class = 0)
- 🚨 Fraudulent Transaction (Class = 1)

The project covers the complete machine learning workflow from data preprocessing to model evaluation and model saving.

---

## 🚀 Features

- Load a real-world dataset
- Data exploration using Pandas
- Check missing values
- Remove duplicate records
- Analyze class distribution
- Visualize transaction classes
- Train a Random Forest Classifier
- Predict fraudulent transactions
- Evaluate model performance
- Save the trained model using Joblib

---

## 📂 Dataset

This project uses the **Credit Card Fraud Detection Dataset** from Kaggle.

**Dataset Link**

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

### Steps

1. Download the dataset from Kaggle.
2. Extract the ZIP file.
3. Copy `creditcard.csv` into the project folder.
4. Run the Python program.

---

## 🛠 Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Joblib

---

## 📁 Project Structure

```text
Credit_Card_Fraud_Detection/
│
├── credit_card_fraud_detection.py
├── fraud_detection_model.pkl
├── requirements.txt
├── README.md
└── screenshots/
```

> **Note:** Download `creditcard.csv` separately from Kaggle and place it in the project folder.

---

## 📊 Machine Learning Workflow

1. Import Libraries
2. Load Dataset
3. Data Cleaning
4. Remove Duplicate Records
5. Check Missing Values
6. Analyze Class Distribution
7. Data Visualization
8. Feature Selection
9. Train-Test Split
10. Train Random Forest Model
11. Make Predictions
12. Evaluate the Model
13. Save the Trained Model

---

## 📈 Model Performance

| Metric | Score |
|----------|--------|
| Accuracy | **99.95%** |
| Precision | **97.06%** |
| Recall | **73.33%** |
| F1 Score | **83.54%** |
| ROC-AUC | **86.66%** |

---

## 📷 Project Output

### Class Distribution

![Class Distribution](screenshots/class_distribution.png)


### Classification Report

![Classification Report](screenshots/classification_report.png)
---

## ▶️ Installation

Clone the repository

```bash
git clone https://github.com/praveenyampalla95/Credit_Card_Fraud_Detection.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

```bash
python credit_card_fraud_detection.py
```

---

## 💡 Future Improvements

- Improve Recall using SMOTE
- Hyperparameter Tuning
- Compare multiple machine learning models
- Deploy using Flask or Streamlit
- Build a web application

---

## 📚 Skills Demonstrated

- Data Cleaning
- Exploratory Data Analysis (EDA)
- Machine Learning
- Classification
- Model Evaluation
- Data Visualization
- Python Programming
- Model Serialization

---

## 👨‍💻 Author

Praveen Yampalla

B.Tech Student | Python Developer | Aspiring Data Scientist

---

## ⭐ If you found this project useful

Please consider giving this repository a ⭐ on GitHub.