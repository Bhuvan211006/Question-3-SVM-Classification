import matplotlib.pyplot as plt
import seaborn as sns
# ==============================================
# QUESTION 3
# SUPPORT VECTOR MACHINE (SVM) CLASSIFICATION
# ==============================================

import pandas as pd
import numpy as np

from sklearn.datasets import load_iris

# ==============================================
# STEP 1: IMPORT DATASET
# ==============================================

print("\n========== DATASET IMPORT ==========")

iris = load_iris()

# Convert dataset into DataFrame
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["target"] = iris.target
df["species"] = df["target"].map(
    dict(enumerate(iris.target_names))
)

print("Iris dataset imported successfully!")

print("\nDataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nTarget Classes:")
print(df["species"].value_counts())

# ==============================================
# STEP 2: IDENTIFY INPUT AND TARGET VARIABLES
# ==============================================

print("\n========== INPUT AND TARGET VARIABLES ==========")

X = df[iris.feature_names]
y = df["target"]

print("Input Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

print("\nNumber of Input Features:", X.shape[1])
print("Number of Target Classes:", y.nunique())

# ==============================================
# END OF INITIAL SECTION
# ==============================================

# ==============================================
# STEP 3: TRAIN-TEST SPLIT
# ==============================================

print("\n========== TRAIN-TEST SPLIT ==========")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# ==============================================
# STEP 4: FEATURE SCALING
# ==============================================

print("\n========== FEATURE SCALING ==========")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Feature scaling completed successfully!")

# ==============================================
# STEP 5: SVM CLASSIFIER
# ==============================================

print("\n========== SUPPORT VECTOR MACHINE ==========")

from sklearn.svm import SVC

# Create SVM model
svm_model = SVC(kernel="linear")

# Train the model
svm_model.fit(X_train_scaled, y_train)

print("SVM model trained successfully!")

# Generate predictions
svm_predictions = svm_model.predict(X_test_scaled)

print("\nPredicted Class Labels:")
print(svm_predictions)

print("\nActual Class Labels:")
print(y_test.values)

# ==============================================
# STEP 6: MODEL EVALUATION
# ==============================================

print("\n========== MODEL EVALUATION ==========")

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Calculate accuracy
accuracy = accuracy_score(y_test, svm_predictions)

print("SVM Accuracy Score:", round(accuracy * 100, 2), "%")

# Generate confusion matrix
cm = confusion_matrix(y_test, svm_predictions)

print("\nConfusion Matrix:")
print(cm)

# Classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        svm_predictions,
        target_names=iris.target_names
    )
)

# ==============================================
# STEP 7: ACTUAL VS PREDICTED RESULTS
# ==============================================

results = pd.DataFrame({
    "Actual Species": iris.target_names[y_test.values],
    "Predicted Species": iris.target_names[svm_predictions]
})

print("\nActual vs Predicted Results:")
print(results.to_string(index=False))

# ==============================================
# STEP 8: CONFUSION MATRIX VISUALISATION
# ==============================================

print("\n========== DATA VISUALISATION ==========")

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.title("SVM Classification - Confusion Matrix")

plt.tight_layout()
plt.savefig("SVM_Confusion_Matrix.png")
plt.show()
plt.close()

print("Confusion matrix visualisation saved successfully!")

# ==============================================
# STEP 9: EXPORT PREDICTION RESULTS
# ==============================================

print("\n========== DATA EXPORT ==========")

# Export actual and predicted results
results.to_csv("SVM_Prediction_Results.csv", index=False)

# Export confusion matrix
cm_df = pd.DataFrame(
    cm,
    index=iris.target_names,
    columns=iris.target_names
)

cm_df.to_csv("SVM_Confusion_Matrix.csv")

# Export performance metrics
metrics = pd.DataFrame({
    "Metric": ["Accuracy"],
    "Score": [round(accuracy * 100, 2)]
})

metrics.to_csv("SVM_Performance_Metrics.csv", index=False)

print("Prediction results exported successfully!")
print("Confusion matrix exported successfully!")
print("Performance metrics exported successfully!")

print("\n========== QUESTION 3 COMPLETED ==========")
print("Dataset Import: SUCCESS")
print("SVM Training: SUCCESS")
print("Prediction: SUCCESS")
print("Accuracy Evaluation: SUCCESS")
print("Confusion Matrix: SUCCESS")
print("Data Export: SUCCESS")
