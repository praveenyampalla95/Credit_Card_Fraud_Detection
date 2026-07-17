import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


print("Program Started...")

# Read the dataset
df = pd.read_csv("creditcard.csv")

print("Dataset Loaded Successfully!")

# Display first 5 rows
print(df.head())
print("\n" + "=" * 50)
print("Dataset Shape")
print("=" * 50)
print(df.shape)

print("\n" + "=" * 50)
print("Column Names")
print("=" * 50)
print(df.columns)

print("\n" + "=" * 50)
print("Dataset Information")
print("=" * 50)
df.info()
print("\n" + "=" * 50)
print("Missing Values")
print("=" * 50)

print(df.isnull().sum())
print("\n" + "=" * 50)
print("Duplicate Rows")
print("=" * 50)

duplicates = df.duplicated().sum()

print("Number of Duplicate Rows:", duplicates)
# Remove duplicate rows
df = df.drop_duplicates()

print("\n" + "=" * 50)
print("After Removing Duplicates")
print("=" * 50)

print("New Shape:", df.shape)
print("Duplicate Rows:", df.duplicated().sum())
print("\n" + "=" * 50)
print("Class Distribution")
print("=" * 50)

print(df["Class"].value_counts())
print("\nPercentage of Each Class")
print(df["Class"].value_counts(normalize=True) * 100)
plt.figure(figsize=(6,4))

df["Class"].value_counts().plot(kind="bar")

plt.title("Class Distribution")
plt.xlabel("Class")
plt.ylabel("Number of Transactions")

plt.show()
# Features (Input)
X = df.drop("Class", axis=1)

# Target (Output)
y = df["Class"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# Create the model
model = RandomForestClassifier(random_state=42)

print("Random Forest Model Created Successfully!")
print("\nTraining the Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")
print("\nMaking Predictions...")

y_pred = model.predict(X_test)

print("Predictions Completed!")

print("\nFirst 20 Predictions:")
print(y_pred[:20])
print("\n" + "=" * 50)
print("Model Evaluation")
print("=" * 50)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy :", accuracy)

# Precision
precision = precision_score(y_test, y_pred)
print("Precision:", precision)

# Recall
recall = recall_score(y_test, y_pred)
print("Recall   :", recall)

# F1 Score
f1 = f1_score(y_test, y_pred)
print("F1 Score :", f1)

# ROC-AUC Score
roc_auc = roc_auc_score(y_test, y_pred)
print("ROC-AUC  :", roc_auc)
print("\n" + "=" * 50)
print("Confusion Matrix")
print("=" * 50)

cm = confusion_matrix(y_test, y_pred)

print(cm)
print("\n" + "=" * 50)
print("Classification Report")
print("=" * 50)

print(classification_report(y_test, y_pred))
print("\nSaving the trained model...")

joblib.dump(model, "fraud_detection_model.pkl")

print("Model saved successfully!")
