import database
from datetime import datetime
import streamlit as st
import pandas as pd
import json
import numpy as np
import matplotlib.pyplot as plt
import os

from src.predict import predict_score

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Student Score Prediction",
    page_icon="🎓",
    layout="wide"
)
database.create_table()
# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    return pd.read_csv(
        "dataset/student_performance.csv",
        sep=";"
    )

@st.cache_data
def load_model():
    with open("models/real_student_model.json", "r") as file:
        return json.load(file)

df = load_data()
model = load_model()

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background-color: #F1F5F9;
    color: #0F172A;
}

[data-testid="stSidebar"] {
    background-color: #172554;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

h1, h2, h3 {
    color: #172554;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #CBD5E1;
}

div.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

st.sidebar.title("🎓 Student Predictor")
st.sidebar.write("Student Performance Analysis")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Prediction",
        "Prediction History",
        "Data Analysis",
        "About Project"
    ]
)
# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.title("Student Exam Score Prediction")
    st.write(
        "An ML-based application that predicts student "
        "final grades using academic performance data."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Students", len(df))
    col2.metric("Average Final Grade", round(df["G3"].mean(), 2))
    col3.metric("Selected Model", "Random Forest")


    st.subheader("Machine Learning Model Comparison")

    comparison_data = pd.DataFrame({
        "Model": [
            "Random Forest",
            "Linear Regression",
            "Decision Tree"
        ],
        "MAE": [1.120899, 1.158666, 1.059262],
        "RMSE": [1.987478, 2.007023, 2.035922],
        "R2 Score": [0.780645, 0.776310, 0.769822]
    })

    st.dataframe(
        comparison_data,
        use_container_width=True,
        hide_index=True
    )
    st.subheader("Selected Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Mean MAE", "0.9837")
    col2.metric("Mean RMSE", "1.6244")
    col3.metric("Mean R²", "0.8668")

    st.subheader("Cross-Validation Results")

    cv_data = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Decision Tree",
            "Random Forest"
        ],
        "Mean MAE": [1.1828, 1.0056, 0.9837],
        "Mean RMSE": [1.9278, 1.7051, 1.6244],
        "Mean R2": [0.8181, 0.8524, 0.8668]
    })

    st.dataframe(
        cv_data,
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        cv_data["Model"],
        cv_data["Mean RMSE"]
    )

    ax.set_title("Cross-Validation RMSE Comparison")
    ax.set_ylabel("Mean RMSE")
    ax.set_xlabel("Machine Learning Model")

    plt.tight_layout()

    st.pyplot(fig)

    st.success(
        "Random Forest selected based on its strongest "
        "five-fold cross-validation results."
    )



    # Grade Performance Analysis

    st.subheader("Student Grade Performance")

    # Categorize final grades
    def categorize_grade(grade):

        if grade >= 16:
            return "Excellent"
        elif grade >= 12:
            return "Good"
        elif grade >= 10:
            return "Average"
        else:
            return "Needs Improvement"

    df["Performance"] = df["G3"].apply(categorize_grade)

    # Count students in each category
    performance_counts = (
        df["Performance"]
        .value_counts()
        .reindex(
            ["Excellent", "Good", "Average", "Needs Improvement"],
            fill_value=0
        )
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Excellent",
        int(performance_counts["Excellent"])
    )

    col2.metric(
        "Good",
        int(performance_counts["Good"])
    )

    col3.metric(
        "Average",
        int(performance_counts["Average"])
    )

    col4.metric(
        "Needs Improvement",
        int(performance_counts["Needs Improvement"])
    )

    # Display category chart
    st.subheader("Performance Category Distribution")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.bar(
        performance_counts.index,
        performance_counts.values,
        edgecolor="black"
    )
    

    ax.set_xlabel("Performance Category")
    ax.set_ylabel("Number of Students")
    ax.set_title("Student Performance Categories")

    plt.xticks(rotation=20,ha="right")
    plt.tight_layout()

    st.pyplot(fig)

     
    st.subheader("Study Time vs Average Final Grade")

    study_analysis = (
        df.groupby("studytime")["G3"]
        .mean()
        .reset_index()
    )

    study_labels = {
        1: "Less than 2 hours",
        2: "2 to 5 hours",
        3: "5 to 10 hours",
        4: "More than 10 hours"
    }

    study_analysis["Study Category"] = (
        study_analysis["studytime"].map(study_labels)
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.bar(
        study_analysis["Study Category"],
        study_analysis["G3"],
        edgecolor="black"
    )

    ax.set_xlabel("Weekly Study Time")
    ax.set_ylabel("Average Final Grade")
    ax.set_title("Average Grade by Study Time")

    ax.set_ylim(0, 20)
    plt.xticks(rotation=20,ha="right")
    plt.tight_layout()

    st.pyplot(fig)


    # Student Grade Progression

    st.subheader("Student Grade Progression")

    grade_averages = df[["G1", "G2", "G3"]].mean()

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        ["First Period (G1)", "Second Period (G2)", "Final Grade (G3)"],
        grade_averages.values,
        edgecolor="black"
    )

    ax.set_ylabel("Average Grade")
    ax.set_title("Average Grade Progression")
    ax.set_ylim(0, 20)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3)

    plt.xticks(rotation=10)
    plt.tight_layout()

    st.pyplot(fig)

    # Grade relationship

    st.subheader("Previous Grades vs Final Grades")

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.scatter(
        df["G1"],
        df["G3"],
        alpha=0.6,
        label="G1 vs G3"
    )

    ax.scatter(
        df["G2"],
        df["G3"],
        alpha=0.6,
        label="G2 vs G3"
    )

    ax.set_xlabel("Previous Grade")
    ax.set_ylabel("Final Grade")
    ax.set_title("Relationship Between Previous and Final Grades")
    ax.legend()
    ax.grid(alpha=0.3)

    st.pyplot(fig)



    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Final Grade Distribution")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(df["G3"], bins=11, edgecolor="black")
    ax.set_xlabel("Final Grade")
    ax.set_ylabel("Number of Students")
    ax.set_title("Distribution of Final Grades")

    st.pyplot(fig)


    # Academic Performance Insights

    st.subheader("Academic Performance Insights")

    average_grade = df["G3"].mean()
    highest_grade = df["G3"].max()
    lowest_grade = df["G3"].min()

    best_study_category = (
        df.groupby("studytime")["G3"]
        .mean()
        .idxmax()
    )

    study_labels = {
        1: "Less than 2 hours",
        2: "2 to 5 hours",
        3: "5 to 10 hours",
        4: "More than 10 hours"
    }

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Grade",
        f"{average_grade:.2f}/20"
    )

    col2.metric(
        "Highest Grade",
        f"{highest_grade:.0f}/20"
    )

    col3.metric(
        "Lowest Grade",
        f"{lowest_grade:.0f}/20"
    )

    st.info(
        f"The highest average final grade among the "
        f"study-time categories was recorded for students "
        f"in the '{study_labels[best_study_category]}' category."
    )

    st.caption(
        "Insights are descriptive statistics from the UCI dataset, "
        "not evidence of cause and effect."
    )



# ---------------- PREDICTION ----------------

elif page == "Prediction":

    st.title("Predict Student Final Grade")

    st.write(
        "Enter the student's academic information "
        "to estimate their final grade."
    )

    col1, col2 = st.columns(2)

    with col1:

        studytime = st.selectbox(
            "Weekly Study Time",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "Less than 2 hours",
                2: "2 to 5 hours",
                3: "5 to 10 hours",
                4: "More than 10 hours"
            }[x]
        )

        failures = st.number_input(
            "Previous Class Failures",
            min_value=0,
            max_value=4,
            value=0,
            step=1
        )

        absences = st.number_input(
            "Number of Absences",
            min_value=0,
            max_value=93,
            value=4,
            step=1
        )

    with col2:

        g1 = st.slider(
            "First Period Grade (G1)",
            0, 20, 12
        )

        g2 = st.slider(
            "Second Period Grade (G2)",
            0, 20, 13
        )

    if st.button("Predict Final Grade"):

        result = predict_score(
            studytime,
            failures,
            absences,
            g1,
            g2
        )

        database.save_prediction(
            studytime,
            failures,
            absences,
            g1,
            g2,
            result
        )

        st.session_state["last_prediction"] = result

        st.success("Prediction saved successfully!")

    # Display the last prediction, if available
    if "last_prediction" in st.session_state:

        result = st.session_state["last_prediction"]

        st.metric(
            "Predicted Final Grade",
            f"{result} / 20"
        )

        st.progress(result / 20)

        st.info(
            "This is an estimated grade based on the trained model."
        )



# ---------------- PREDICTION HISTORY ----------------

elif page == "Prediction History":

    st.title("Prediction History")

    st.write(
        "View all previously saved student predictions."
    )

    records = database.get_predictions()

    if records:

        columns = [
            "ID",
            "Study Time",
            "Failures",
            "Absences",
            "G1",
            "G2",
            "Predicted Grade",
            "Date & Time"
        ]

        history_df = pd.DataFrame(
            records,
            columns=columns
        )

        st.metric(
            "Total Predictions",
            len(history_df)
        )

        st.subheader("Saved Predictions")

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Prediction Overview")

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.plot(
            history_df["ID"],
            history_df["Predicted Grade"],
            marker="o"
        )

        ax.set_xlabel("Prediction ID")
        ax.set_ylabel("Predicted Grade")
        ax.set_title("Prediction History Trend")
        ax.set_ylim(0, 20)
        ax.grid(alpha=0.3)

        st.pyplot(fig)

        st.divider()

        st.subheader("Delete History")

        confirm = st.checkbox(
            "I understand that deleting history is permanent."
        )

        if st.button(
            "Delete All Predictions",
            disabled=not confirm
        ):

            database.delete_all_predictions()

            st.success("Prediction history deleted.")

            st.rerun()

    else:

        st.info(
            "No prediction records found. "
            "Go to Prediction and make your first prediction."
        )


# ---------------- DATA ANALYSIS ----------------

elif page == "Data Analysis":

    st.title("Student Data Analysis")

    st.subheader("Statistical Summary")
    st.dataframe(
        df[["studytime", "failures", "absences",
            "G1", "G2", "G3"]].describe(),
        use_container_width=True
    )

    st.subheader("Correlation Heatmap")

    columns = [
        "studytime", "failures", "absences",
        "G1", "G2", "G3"
    ]

    corr = df[columns].corr()

    fig, ax = plt.subplots(figsize=(9, 6))

    image = ax.imshow(
        corr,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(range(len(columns)))
    ax.set_yticks(range(len(columns)))

    ax.set_xticklabels(columns)
    ax.set_yticklabels(columns)

    for i in range(len(columns)):
        for j in range(len(columns)):
            ax.text(
                j, i,
                f"{corr.iloc[i, j]:.2f}",
                ha="center",
                va="center"
            )

    fig.colorbar(image, ax=ax)
    ax.set_title("Student Performance Correlation")

    st.pyplot(fig)

    st.subheader("Previous Grades vs Final Grade")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(df["G1"], df["G3"], alpha=0.6, label="G1")
    ax.scatter(df["G2"], df["G3"], alpha=0.6, label="G2")
    ax.set_xlabel("Previous Grade")
    ax.set_ylabel("Final Grade")
    ax.legend()

    st.pyplot(fig)

# ---------------- ABOUT PROJECT ----------------

elif page == "About Project":

    st.title("About This Project")

    st.write("""
    ### Student Exam Score Prediction

    **Project Type:** Machine Learning

    **Dataset:** UCI Student Performance Dataset

    **Dataset Size:** 395 student records

    **Algorithm:** Multiple Linear Regression

    **Programming Language:** Python

    **Libraries:**
    - NumPy
    - Pandas
    - Matplotlib
    - Streamlit

    ### Model Performance

    - MAE: 1.1587
    - MSE: 4.0281
    - RMSE: 2.007
    - R² Score: 0.7763

    ### Prediction Inputs

    - Study time
    - Previous failures
    - Absences
    - First period grade
    - Second period grade

    ### Target

    Final grade (G3), on a scale of 0 to 20.

    **Note:** The model uses G1 and G2, so it estimates
    G3 after the earlier grades are available.
    """)
