
import sqlite3
from datetime import datetime

DATABASE_NAME = "student_predictions.db"


# 1. Create database and table
def create_table():
    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            studytime INTEGER,
            failures INTEGER,
            absences INTEGER,
            g1 INTEGER,
            g2 INTEGER,
            predicted_grade REAL,
            prediction_date TEXT
        )
    """)

    connection.commit()
    connection.close()


# 2. Save prediction
def save_prediction(studytime, failures, absences, g1, g2, predicted_grade):

    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO predictions
        (studytime, failures, absences, g1, g2,
         predicted_grade, prediction_date)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        studytime,
        failures,
        absences,
        g1,
        g2,
        predicted_grade,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    connection.commit()
    connection.close()


# 3. Retrieve prediction history
def get_predictions():

    connection = sqlite3.connect(DATABASE_NAME)

    cursor = connection.cursor()

    cursor.execute("""
        SELECT * FROM predictions
        ORDER BY id DESC
    """)

    records = cursor.fetchall()

    connection.close()

    return records


# 4. Delete all prediction records
def delete_all_predictions():

    connection = sqlite3.connect(DATABASE_NAME)

    cursor = connection.cursor()

    cursor.execute("DELETE FROM predictions")

    connection.commit()
    connection.close()
