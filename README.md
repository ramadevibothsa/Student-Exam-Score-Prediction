# 🎓 Student Exam Score Prediction

### Machine Learning-Based Student Academic Performance Prediction

An interactive Machine Learning application that analyzes student academic performance and predicts final mathematics examination grades using historical academic data.

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.14-blue?logo=python](https://img.shields.io/badge/Python-3.14-blue?logo=python)" alt="Python"/>   \<img src="[https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit)" alt="Streamlit"/>   \<img src="[https://img.shields.io/badge/Machine-Learning-green](https://img.shields.io/badge/Machine-Learning-green)" alt="Machine Learning"/>   \<img src="[https://img.shields.io/badge/Database-SQLite-blue?logo=sqlite](https://img.shields.io/badge/Database-SQLite-blue?logo=sqlite)" alt="SQLite"/> \</p>

---

## 📌 Project Overview

Student Exam Score Prediction is a Machine Learning-based application developed to estimate students' final mathematics grades using selected academic performance features.

The application provides score predictions, interactive visualizations, academic performance insights, model comparisons and prediction history.

The project uses the UCI Student Performance Dataset and implements multiple regression algorithms to identify a suitable prediction model.

## 🎯 Project Objectives

- Analyze student academic performance using real-world data.
- Explore relationships between academic features and final examination grades.
- Perform data preprocessing and exploratory data analysis.
- Compare different Machine Learning regression algorithms.
- Predict students' final examination grades.
- Visualize academic performance through an interactive dashboard.
- Maintain prediction history using an SQLite database.

## 🛠️ Technologies Used

| Technology   | Purpose                                        |
| ------------ | ---------------------------------------------- |
| Python       | Core programming language                      |
| NumPy        | Numerical computations                         |
| Pandas       | Data processing and analysis                   |
| Matplotlib   | Data visualization                             |
| Streamlit    | Interactive web application                    |
| SQLite       | Prediction history storage                     |
| Scikit-learn | Machine Learning model training and evaluation |

## 📂 Dataset

**UCI Student Performance Dataset**

Source: [UCI Machine Learning Repository – Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance)

### Dataset Information

- Dataset used: Student Mathematics (`student-mat.csv`)
- Total records: 395
- Original dataset columns: 33
- Target variable: `G3`
- Grade range: 0–20
- Missing values: None in the selected dataset

### Selected Features

| Feature     | Description                   |
| ----------- | ----------------------------- |
| `studytime` | Weekly study-time category    |
| `failures`  | Number of past class failures |
| `absences`  | Number of school absences     |
| `G1`        | First-period grade            |
| `G2`        | Second-period grade           |
| `G3`        | Final-period grade (target)   |

**Important:** G1 and G2 are previous-period grades. Therefore, this model estimates the final grade when earlier-period grades are already available. It is not a prediction based only on study habits.

## 🔍 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset and identify relationships between academic features and final grades.

### Analysis Performed

- Dataset structure and information analysis.
- Missing-value and duplicate-record checks.
- Descriptive statistical analysis.
- Final grade distribution.
- Study-time distribution.
- Study-time versus final-grade analysis.
- Previous grades versus final grades.
- Correlation analysis.

### Visualizations Generated

- Final Grade Distribution
- Study Time Distribution
- Study Time vs Final Grade
- Previous Grades vs Final Grade
- Correlation Heatmap

## 🖥️ Application Screenshots

### 📊 Dashboard

![Dashboard](screenshots/dashboard.png)

![Dashboard Overview](screenshots/dashboard1.png)

![Dashboard Insights](screenshots/dashboard2.png)

### 🎯 Student Score Prediction

![Student Score Prediction](screenshots/prediction.png)

### 📈 Data Analysis

![Data Analysis](screenshots/data_analysis.png)

![Data Analysis Visualization](screenshots/data_analysis1.png)

### 📋 Prediction History

![Prediction History](screenshots/prediction_history.png)

## 🤖 Machine Learning Models

Three regression algorithms were implemented and compared.

### 1. Linear Regression

A regression algorithm used to estimate the relationship between selected academic features and final grades.

### 2. Decision Tree Regressor

A tree-based regression algorithm that learns decision rules from the training dataset.

### 3. Random Forest Regressor

An ensemble learning algorithm that combines predictions from multiple decision trees to generate a final prediction.

### Model Training Configuration

- Training data: 80%
- Testing data: 20%
- Random state: 42
- Training records: 316
- Testing records: 79

### Five-Fold Cross-Validation Results

| Model             |   Mean MAE |  Mean RMSE |    Mean R² |
| ----------------- | ---------: | ---------: | ---------: |
| Linear Regression |     1.1828 |     1.9278 |     0.8181 |
| Decision Tree     |     1.0056 |     1.7051 |     0.8524 |
| **Random Forest** | **0.9837** | **1.6244** | **0.8668** |

Random Forest was selected as the overall candidate because it achieved the lowest mean MAE and RMSE and the highest mean R² in five-fold cross-validation.

## 📊 Model Evaluation

The models were evaluated using the following performance metrics:

| Metric   | Description                  |
| -------- | ---------------------------- |
| MAE      | Mean Absolute Error          |
| MSE      | Mean Squared Error           |
| RMSE     | Root Mean Squared Error      |
| R² Score | Coefficient of Determination |

### Random Forest Test Results

| Metric   | Result |
| -------- | -----: |
| MAE      | 1.1209 |
| MSE      | 3.9501 |
| RMSE     | 1.9875 |
| R² Score | 0.7806 |

These are held-out test results. Cross-validation results shown above are averages across five folds and are reported separately.

The results apply to this dataset and evaluation setup and do not guarantee equivalent performance on other student populations.

## ✨ Key Features

### 1. Student Score Prediction

- Accepts selected academic information.
- Uses the trained Random Forest model.
- Estimates the student's final mathematics grade.
- Displays the predicted result.

### 2. Interactive Dashboard

- Displays total student records.
- Shows average final grade.
- Presents grade distribution.
- Displays academic performance statistics.

### 3. Data Analysis

- Visualizes study-time patterns.
- Displays grade distributions.
- Shows correlations between academic features.
- Compares previous grades with final grades.

### 4. Academic Performance Insights

- Excellent, Good, Average and Needs Improvement grade categories.
- Study-time category comparisons.
- Grade progression analysis.
- Academic performance summaries.

### 5. Prediction History

- Stores predictions using SQLite.
- Displays previously saved predictions.
- Provides prediction history visualization.
- Supports clearing saved prediction records.

### 6. Model Comparison

- Compares Linear Regression, Decision Tree and Random Forest.
- Displays model evaluation metrics.
- Presents five-fold cross-validation results.

## 📁 Project Structure

```text
## 📁 Project Structure

```text
Student-Score-Prediction/
│
├── app.py
├── database.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   └── student_performance.csv
│
├── models/
│   ├── random_forest_model.json
│   ├── real_student_model.json
│   └── student_score_model.json
│
├── notebooks/
│    └──analysis.ipynb
├── outputs/
│   ├──correlation_heatmap
|   ├──final_grade_distribution
|   ├──previous_grades_vs_final
|   ├──score_distribution
|   ├──study_hours_vs_score
|   ├──study_time_distribution
|   └──study_time_vs_grade
|
├── screenshots/
│   ├── dashboard.png
│   ├── dashboard1.png
│   ├── dashboard2.png
│   ├── prediction.png
│   ├── data_analysis.png
│   ├── data_analysis1.png
│   └── prediction_history.png
│
└── src/
    ├── data_preprocessing.py
    ├── predict.py
    └── train_model.py
```
```

## ⚙️ Installation and Setup

Follow these steps to run the project on your local system.

### Step 1: Clone the Repository

```bash
git clone https://github.com/ramadevibothsa/Student-Exam-Score-Prediction.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Student-Exam-Score-Prediction
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 6: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will automatically open in your default web browser.

## 🔮 Future Enhancements

- Evaluate the model using additional independent student datasets.
- Explore additional Machine Learning algorithms.
- Improve model explainability.
- Add more interactive performance visualizations.
- Develop additional academic performance insights.
- Explore deployment through a cloud hosting platform.

## 👩‍💻 Developer

**Bothsa Ramadevi**

B.Tech – Computer Science Engineering
Specialization: Artificial Intelligence and Machine Learning

GitHub: [@ramadevibothsa](https://github.com/ramadevibothsa)

**Project:** Student Exam Score Prediction

---

⭐ If you find this project interesting, consider giving this repository a star!

