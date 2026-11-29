# Question 3 – Support Vector Machine (SVM) Classification

## 📌 Project Overview

This project demonstrates the implementation of a Support Vector Machine (SVM) classifier using Python and Scikit-learn.

The Iris dataset is used to classify flowers into three species: Setosa, Versicolor and Virginica based on their numerical features.

## 🎯 Aim

To implement and train a Support Vector Machine classifier using a suitable classification dataset, generate class predictions, and evaluate the model using Accuracy Score and Confusion Matrix.

## 📊 Dataset Information

- **Dataset:** Iris Flower Dataset
- **Domain:** Machine Learning / Botany
- **Source:** Scikit-learn built-in dataset
- **Total Records:** 150
- **Input Features:** 4
- **Target Classes:** 3

### Input Features

| Feature | Description |
|---|---|
| Sepal Length | Length of the sepal in cm |
| Sepal Width | Width of the sepal in cm |
| Petal Length | Length of the petal in cm |
| Petal Width | Width of the petal in cm |

### Target Classes

- Setosa
- Versicolor
- Virginica

Each flower species contains 50 records.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## ⚙️ Algorithm Used

**Support Vector Machine (SVM)**

The SVM classifier is implemented using Scikit-learn's `SVC` class with a linear kernel.

## 🔄 Data Preprocessing

1. Imported the Iris dataset using Scikit-learn.
2. Identified four numerical input features and the target variable.
3. Split the dataset into training and testing sets.
4. Applied StandardScaler for feature scaling.
5. Trained the SVM classifier using the scaled training data.

### Training and Testing Split

- Training Data: 80% (120 records)
- Testing Data: 20% (30 records)
- Random State: 42
- Stratification: Enabled

## 🤖 Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Support Vector Machine |
| Classifier | SVC |
| Kernel | Linear |
| Test Size | 20% |
| Random State | 42 |

## 📈 Model Performance

| Evaluation Metric | Result |
|---|---:|
| Accuracy Score | 100% |
| Correct Predictions | 30 |
| Incorrect Predictions | 0 |
| Testing Records | 30 |

### Confusion Matrix

| Actual / Predicted | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Setosa | 10 | 0 | 0 |
| Versicolor | 0 | 10 | 0 |
| Virginica | 0 | 0 | 10 |

### Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Setosa | 1.00 | 1.00 | 1.00 |
| Versicolor | 1.00 | 1.00 | 1.00 |
| Virginica | 1.00 | 1.00 | 1.00 |

## 📊 Visualisation

The project generates a confusion matrix heatmap to display the actual and predicted flower classifications.

**Output Image:** `SVM_Confusion_Matrix.png`

## 📁 Project Structure

```text
Question_3_SVM_Classification/
│
├── question3.py
├── README.md
│
├── SVM_Confusion_Matrix.png
├── SVM_Confusion_Matrix.csv
├── SVM_Prediction_Results.csv
└── SVM_Performance_Metrics.csv
```

## 🚀 Installation

Install the required Python libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## ▶️ How to Run

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Navigate to the project directory:

```bash
cd Question_3_SVM_Classification
```

Run the Python program:

```bash
python question3.py
```

## 📤 Output Files

- `SVM_Confusion_Matrix.png` – Confusion matrix visualisation.
- `SVM_Confusion_Matrix.csv` – Confusion matrix data.
- `SVM_Prediction_Results.csv` – Actual and predicted flower species.
- `SVM_Performance_Metrics.csv` – Model accuracy results.

## 🏁 Conclusion

The Support Vector Machine classifier was successfully implemented using Python and Scikit-learn.

The model achieved 100% accuracy on the 30-record test dataset, correctly classifying all three flower species in this test run.

Thus, the implementation, training, prediction and evaluation of the SVM classification model were completed successfully.

---

**Project:** Python and Machine Learning Practical – Question 3

**Language:** Python
