
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load real dataset
df = pd.read_csv(
    "dataset/student_performance.csv",
    sep=";"
)

print("=" * 50)
print("STUDENT PERFORMANCE - EXPLORATORY DATA ANALYSIS")
print("=" * 50)

# 1. Dataset information
print("\n1. DATASET INFORMATION")
print("Dataset shape:", df.shape)
print("\nColumn information:")
print(df.info())

# 2. Missing values
print("\n2. MISSING VALUES")
print(df.isnull().sum())

# 3. Duplicate records
print("\n3. DUPLICATE RECORDS")
print("Duplicates:", df.duplicated().sum())

# 4. Statistical summary
print("\n4. STATISTICAL SUMMARY")
print(df[["studytime", "failures", "absences",
          "G1", "G2", "G3"]].describe())

# 5. Final grade distribution
plt.figure(figsize=(8, 5))
plt.hist(df["G3"], bins=11, edgecolor="black")
plt.title("Distribution of Final Grades")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("outputs/final_grade_distribution.png")
plt.show()

# 6. Study time distribution
study_labels = {
    1: "Less than 2 hours",
    2: "2 to 5 hours",
    3: "5 to 10 hours",
    4: "10+ hours"
}

study_counts = df["studytime"].value_counts().sort_index()

plt.figure(figsize=(8, 5))
plt.bar(
    [study_labels[i] for i in study_counts.index],
    study_counts.values
)
plt.title("Weekly Study Time Distribution")
plt.xlabel("Study Time")
plt.ylabel("Number of Students")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("outputs/study_time_distribution.png")
plt.show()

# 7. Study time vs final grade
plt.figure(figsize=(8, 5))
plt.scatter(
    df["studytime"],
    df["G3"],
    alpha=0.6
)
plt.title("Study Time vs Final Grade")
plt.xlabel("Study Time Category")
plt.ylabel("Final Grade (G3)")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("outputs/study_time_vs_grade.png")
plt.show()

# 8. Previous grades vs final grade
plt.figure(figsize=(8, 5))
plt.scatter(df["G1"], df["G3"], alpha=0.6, label="G1 vs G3")
plt.scatter(df["G2"], df["G3"], alpha=0.6, label="G2 vs G3")
plt.title("Previous Grades vs Final Grade")
plt.xlabel("Previous Grade")
plt.ylabel("Final Grade")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("outputs/previous_grades_vs_final.png")
plt.show()

# 9. Correlation analysis
numeric_columns = [
    "studytime", "failures", "absences", "G1", "G2", "G3"
]

correlation = df[numeric_columns].corr()

print("\n9. CORRELATION WITH FINAL GRADE")
print(correlation["G3"].sort_values(ascending=False))

plt.figure(figsize=(8, 6))
plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(numeric_columns)), numeric_columns)
plt.yticks(range(len(numeric_columns)), numeric_columns)

for i in range(len(numeric_columns)):
    for j in range(len(numeric_columns)):
        plt.text(
            j, i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Charts saved inside the outputs folder.")
