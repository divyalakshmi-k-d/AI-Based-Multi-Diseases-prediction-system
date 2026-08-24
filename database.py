import sqlite3

conn = sqlite3.connect("patients.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS patient_history(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_name TEXT,
    disease TEXT,
    prediction TEXT,
    confidence REAL,
    date_time TEXT
)
""")

conn.commit()


def save_prediction(patient_name, disease, prediction, confidence, date_time):
    cursor.execute("""
    INSERT INTO patient_history
    (patient_name,disease,prediction,confidence,date_time)
    VALUES(?,?,?,?,?)
    """,
    (
        patient_name,
        disease,
        prediction,
        confidence,
        date_time
    ))
    conn.commit()


def get_all_predictions():
    cursor.execute("""
    SELECT * FROM patient_history
    ORDER BY id DESC
    """)
    return cursor.fetchall()


def delete_prediction(record_id):
    cursor.execute(
        "DELETE FROM patient_history WHERE id=?",
        (record_id,)
    )
    conn.commit()