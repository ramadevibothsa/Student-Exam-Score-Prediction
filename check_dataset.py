
import pandas as pd

file_path = "dataset/student_performance.csv"

df = pd.read_csv(file_path, sep=";")

print("DATASET LOADED SUCCESSFULLY")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nFinal Grade Statistics:")
print(df["G3"].describe())
