# Iris Flower Classification

A beginner-friendly machine learning project that classifies Iris flower species using physical measurements.

## Project Overview

This project demonstrates a classic **multi-class classification** problem in machine learning. Using measurements of Iris flowers, we train multiple models to predict the species:

- **Iris-setosa**
- **Iris-versicolor**
- **Iris-virginica**

## Dataset

The dataset (`Iris.csv`) contains 150 samples with 5 features:

| Feature | Description |
|---------|-------------|
| `Id` | Sample identifier (dropped during training) |
| `SepalLengthCm` | Sepal length in centimeters |
| `SepalWidthCm` | Sepal width in centimeters |
| `PetalLengthCm` | Petal length in centimeters |
| `PetalWidthCm` | Petal width in centimeters |
| `Species` | Target class: Iris-setosa, Iris-versicolor, Iris-virginica |

## File Structure

```
.
├── Iris.csv              # Dataset file
├── iris_classifier.py    # Main Python script
└── README.md             # Project documentation
```

## Requirements

- Python 3.7+
- `scikit-learn`
- `pandas`
- `numpy`

Install dependencies:

```bash
pip install scikit-learn pandas
```

## Usage

Run the classifier script:

```bash
python3 iris_classifier.py
```

The script will:
1. Load and display the dataset
2. Preprocess the data (drop `Id`, encode labels)
3. Split into 80% training / 20% test sets
4. Train three classifiers
5. Print accuracy, classification report, and confusion matrix for each model

## Models Used

| Model | Description |
|-------|-------------|
| Logistic Regression | Linear model for classification |
| Random Forest | Ensemble of decision trees |
| Support Vector Machine (SVM) | Finds optimal separating hyperplane |

## Sample Output

```
==================================================
Model: Logistic Regression
==================================================
Accuracy: 0.9667

Classification Report:
                 precision    recall  f1-score   support
    Iris-setosa       1.00      1.00      1.00        10
Iris-versicolor       1.00      0.90      0.95        10
 Iris-virginica       0.91      1.00      0.95        10

Confusion Matrix:
[[10  0  0]
 [ 0  9  1]
 [ 0  0 10]]
```

## Key Concepts Demonstrated

- **Classification**: Predicting a categorical label from input features
- **Train/Test Split**: Evaluating model performance on unseen data
- **Label Encoding**: Converting text labels to numeric values
- **Model Comparison**: Testing multiple algorithms on the same dataset
- **Confusion Matrix**: Visualizing prediction accuracy per class
- **Precision & Recall**: Metrics for evaluating classification performance

## Author

Created as part of a machine learning learning exercise using scikit-learn.
