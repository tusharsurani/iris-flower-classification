import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def load_data(filepath):
    """Load and return the Iris dataset."""
    df = pd.read_csv(filepath)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nClass distribution:")
    print(df["Species"].value_counts())
    return df


def preprocess(df):
    """Drop Id column, encode labels, and split features/target."""
    df = df.drop(columns=["Id"], errors="ignore")
    X = df.drop(columns=["Species"])
    y = df["Species"]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    return X, y_encoded, le


def train_and_evaluate(X_train, X_test, y_train, y_test, le):
    """Train multiple classifiers and print evaluation metrics."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=200),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Support Vector Machine": SVC(kernel="rbf", random_state=42),
    }

    results = {}

    for name, model in models.items():
        print(f"\n{'=' * 50}")
        print(f"Model: {name}")
        print(f"{'=' * 50}")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {acc:.4f}")

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=le.classes_))

        print("Confusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)

        results[name] = {"model": model, "accuracy": acc, "predictions": y_pred}

    print(f"\n{'=' * 50}")
    print("Summary: Model Accuracies")
    print(f"{'=' * 50}")
    for name, res in results.items():
        print(f"{name:<25} {res['accuracy']:.4f}")

    return results


def main():
    filepath = os.path.join(os.path.dirname(__file__), "Iris.csv")
    df = load_data(filepath)

    X, y, le = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTraining set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")

    train_and_evaluate(X_train, X_test, y_train, y_test, le)

    print("\nDone!")


if __name__ == "__main__":
    main()
