
import pandas as pd
import numpy as np

def prepare_data():
    df = pd.read_csv("dataset/student_scores.csv")

    # Clean the dataset
    df = df.drop_duplicates()
    df = df.dropna()

    X = df["Study_Hours"].to_numpy(dtype=float)
    y = df["Exam_Score"].to_numpy(dtype=float)

    # Reproducible 80:20 train-test split
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(X))

    split_index = int(len(X) * 0.8)

    train_indices = indices[:split_index]
    test_indices = indices[split_index:]

    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]

    print("DATA PREPROCESSING COMPLETED")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    prepare_data()
