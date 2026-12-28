# 🎓 Student Exam Score Prediction

An interactive Machine Learning application that analyzes student academic performance and predicts final examination scores using historical student data.

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-green)
![SQLite](https://img.shields.io/badge/Database-SQLite-blue?logo=sqlite)

## 📌 Project Overview

Student Exam Score Prediction is a machine learning-based application developed to estimate students' final mathematics grades using selected academic performance features.

The application provides predictions, visual analytics, academic performance insights and prediction history.

## 🎯 Objectives

- Analyze student academic performance.
- Explore relationships between academic features and final grades.
- Compare different machine learning regression models.
- Predict final examination scores.
- Visualize student performance through an interactive dashboard.
- Maintain prediction history using SQLite.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical computations |
| Pandas | Data processing |
| Matplotlib | Data visualization |
| Streamlit | Interactive web application |
| SQLite | Prediction history storage |
| Machine Learning | Score prediction |

## 📂 Dataset

**UCI Student Performance Dataset**

Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student+performance)

- Records: 395
- Features: 33 original dataset columns
- Target variable: G3 (final mathematics grade)
- Grade range: 0–20

Selected model features:
- Study time
- Previous failures
- Absences
- First-period grade (G1)
- Second-period grade (G2)

Note: G1 and G2 are previous-period grades. Therefore, the model estimates G3 when these earlier grades are already available.

## 🤖 Machine Learning Models

Three regression algorithms were compared:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

### Five-Fold Cross-Validation Results

| Model | Mean MAE | Mean RMSE | Mean R² |
|---|---:|---:|---:|
| Linear Regression | 1.1828 | 1.9278 | 0.8181 |
| Decision Tree | 1.0056 | 1.7051 | 0.8524 |
| Random Forest | **0.9837** | **1.6244** | **0.8668** |

Random Forest was selected as the overall candidate based on these cross-validation results.

## ✨ Key Features

- Interactive student score prediction.
- Random Forest prediction model.
- Student performance dashboard.
- Grade distribution visualization.
- Study-time analysis.
- Academic performance insights.
- Grade progression analysis.
- Prediction history.
- SQLite database integration.
- Model comparison and evaluation.

## 📁 Project Structure

```text
Student-Score-Prediction/
│
├── app.py
├── database.py
├── requirements.txt
├── README.md
│
├── dataset/
│   └── student_performance.csv
│
├── models/
│   ├── real_student_model.json
│   └── random_forest_model.json
│
├── src/
│   ├── predict.py
│   └── data_preprocessing.py
│
└── outputs/
    ├── final_grade_distribution.png
    ├── study_time_distribution.png
    ├── study_time_vs_grade.png
    ├── previous_grades_vs_final.png
    └── correlation_heatmap.png
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ramadevibothsa/Student-Exam-Score-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Student-Exam-Score-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```bash
venv\Scripts\Activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📊 Model Evaluation

The models were evaluated using MAE, MSE, RMSE and R² on a held-out test set, with additional five-fold cross-validation.

Random Forest achieved:
- Test MAE: 1.1209
- Test RMSE: 1.9875
- Test R²: 0.7806

These results are specific to the dataset and evaluation split. They do not guarantee the same performance on other student populations.

## 🔮 Future Enhancements

- Add more student performance datasets.
- Improve model evaluation on independent datasets.
- Add more interactive visualizations.
- Develop additional academic performance insights.
- Explore model explainability.

## 👩‍💻 Developer

**Bothsa Ramadevi**

B.Tech – Computer Science Engineering (AI & ML)

GitHub: [@ramadevibothsa](https://github.com/ramadevibothsa)

---

⭐ If you find this project interesting, consider giving the repository a star!
