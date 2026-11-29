# Question 3 – Support Vector Machine (SVM) Classification

## Project Overview

This project demonstrates the implementation of a Support Vector Machine (SVM) classifier using Python and Scikit-learn.

The Iris dataset is used to classify flowers into three species: Setosa, Versicolor and Virginica.

## Aim

To implement and train a Support Vector Machine classifier using a suitable classification dataset and evaluate its performance using Accuracy Score and Confusion Matrix.

## Dataset Details

- Dataset: Iris Flower Dataset
- Domain: Machine Learning / Botany
- Source: Scikit-learn built-in dataset
- Total Records: 150
- Input Features: 4
- Target Classes: 3

### Input Features

1. Sepal Length
2. Sepal Width
3. Petal Length
4. Petal Width

### Target Classes

- Setosa
- Versicolor
- Virginica

Each species contains 50 records.

## Algorithm Used

**Support Vector Machine (SVM)**

The SVM classifier is implemented using Scikit-learn's `SVC` class with a linear kernel.

## Data Preprocessing

1. Imported the Iris dataset.
2. Identified four input features and one target variable.
3. Split the dataset into 80% training and 20% testing data.
4. Applied StandardScaler for feature scaling.
5. Trained the SVM classifier using scaled training data.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Model Configuration

- Algorithm: Support Vector Machine
- Classifier: SVC
- Kernel: Linear
- Test Size: 20%
- Random State: 42
- Stratification: Enabled

## Model Performance

| Metric | Result |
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

## Project Structure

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

## Installation

Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Execution

Run the following command:

```bash
python question3.py
```

## Output Files

- `SVM_Confusion_Matrix.png` – Confusion matrix visualisation.
- `SVM_Confusion_Matrix.csv` – Confusion matrix data.
- `SVM_Prediction_Results.csv` – Actual and predicted flower species.
- `SVM_Performance_Metrics.csv` – Model accuracy.

## Conclusion

The Support Vector Machine classifier was successfully implemented using Python and Scikit-learn.

The model achieved 100% accuracy on the 30-record test dataset. All three flower species were classified correctly in this test run.

Thus, the implementation, training, prediction and evaluation of the SVM classification model were completed successfully.