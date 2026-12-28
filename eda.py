
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the dataset
df = pd.read_csv("dataset/student_scores.csv")

# 2. Display first five records
print("\nFIRST FIVE RECORDS")
print(df.head())

# 3. Display dataset information
print("\nDATASET INFORMATION")
print(df.info())

# 4. Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())

# 5. Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# 6. Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# 7. Calculate correlation
print("\nCORRELATION")
print(df.corr())

# 8. Create output folder
import os
os.makedirs("outputs", exist_ok=True)

# 9. Scatter plot
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Study_Hours",
    y="Exam_Score"
)

plt.title("Study Hours vs Exam Score")
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")

plt.savefig("outputs/study_hours_vs_score.png")
plt.show()

# 10. Distribution plot
plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Exam_Score",
    bins=8,
    kde=True
)

plt.title("Distribution of Exam Scores")

plt.savefig("outputs/score_distribution.png")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
