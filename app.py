import streamlit as st
import numpy as np
import pandas as pd
import joblib
from report_generator import generate_report
from database import save_prediction
from database import get_all_predictions
from database import delete_prediction
from datetime import datetime
from risk import get_risk_level
from Explainable_AI import *

st.set_page_config(
    page_title="AI Multi Disease Prediction",
    page_icon="🩺",
    layout="wide"
)

# -------------------------------
# Load Models
# -------------------------------

try:
    diabetes_model = joblib.load("model/diabetes_model.pkl")
    heart_model = joblib.load("model/heart_model.pkl")
    lung_model = joblib.load("model/lung_model.pkl")
    stroke_model = joblib.load("model/stroke_model.pkl")
    parkinsons_model = joblib.load("model/parkinsons_model.pkl")
    liver_model = joblib.load("model/liver_model.pkl")
except Exception as e:
    st.error(f"Model Loading Error : {e}")
    st.stop()

# -------------------------------
# Sidebar
# -------------------------------

st.title("🩺 AI Based Multi Disease Prediction System")

patient_name = st.text_input("Patient Name")

selected = st.sidebar.selectbox(
    "Select Menu",
    (
        "Diabetes",
        "Heart Disease",
        "Lung Cancer",
        "Stroke",
        "Parkinson's",
        "Liver Disease",
        "Patient History"
    )
)
# ===========================================
# Diabetes
# ===========================================
if selected=="Diabetes":

    st.header("Diabetes Prediction")

    c1,c2=st.columns(2)

    with c1:
        pregnancies=st.number_input("Pregnancies",0,20)
        glucose=st.number_input("Glucose",0,300)
        bp=st.number_input("Blood Pressure",0,200)
        skin=st.number_input("Skin Thickness",0,100)

    with c2:
        insulin=st.number_input("Insulin",0,900)
        bmi=st.number_input("BMI",0.0,70.0)
        dpf=st.number_input("Diabetes Pedigree Function",0.0,3.0)
        age=st.number_input("Age",1,120)

    if st.button("Predict Diabetes"):

        x=np.array([[
            pregnancies,
            glucose,
            bp,
            skin,
            insulin,
            bmi,
            dpf,
            age
        ]])

        pred = diabetes_model.predict(x)[0]

        prob = diabetes_model.predict_proba(x)[0]

        conf = prob[1] * 100          # Disease probability
        healthy = prob[0] * 100       # Healthy probability

        if pred == 1:
            st.error("⚠ High Risk of Diabetes")
            result = "High Risk"
        else:
            st.success("✅ Low Risk of Diabetes")
            result = "Low Risk"
            risk_level, recommendation = get_risk_level(conf)
            save_prediction(
                patient_name,
                "Diabetes",
                result,
                conf,
                datetime.now().strftime("%d-%m-%Y %H:%M:%S")
                )
            st.markdown("---")
            st.metric("Risk Score", f"{conf:.2f}%")
            st.info(f"Risk Level: {risk_level}")
            st.metric("Disease Probability", f"{conf:.2f}%")
            st.metric("Healthy Probability", f"{healthy:.2f}%")
            st.progress(int(conf))
            st.subheader("Recommendation")
            st.write(recommendation)
            explain_diabetes(
            glucose,
            bmi,
            age,
            bp
            )

        st.subheader("Recommendation")

        if pred==1:
            st.warning("Consult an Endocrinologist.")
        else:
            st.success("Maintain healthy lifestyle.")

        inputs={
            "Pregnancies":pregnancies,
            "Glucose":glucose,
            "Blood Pressure":bp,
            "Skin Thickness":skin,
            "Insulin":insulin,
            "BMI":bmi,
            "DPF":dpf,
            "Age":age
        }

        path=generate_report(
            patient_name,
            "Diabetes",
            result,
            conf,
            inputs,
        )

        with open(path,"rb") as f:
            st.download_button(
                "Download Report",
                f,
                "Diabetes_Report.pdf"
            )
# ===========================================
#Heart Disease
# ===========================================
elif selected == "Heart Disease":

    st.header("Heart Disease Prediction")

    c1, c2 = st.columns(2)

    with c1:

        age = st.number_input("Age", 1, 120)

        sex = st.selectbox(
            "Sex",
            [0, 1],
            format_func=lambda x: "Female" if x == 0 else "Male"
        )

        cp = st.selectbox(
            "Chest Pain Type",
            [0, 1, 2, 3]
        )

        trestbps = st.number_input(
            "Resting Blood Pressure",
            50,
            250
        )

        chol = st.number_input(
            "Serum Cholesterol",
            50,
            600
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar >120 mg/dl",
            [0, 1]
        )

        restecg = st.selectbox(
            "Resting ECG",
            [0, 1, 2]
        )

    with c2:

        thalach = st.number_input(
            "Maximum Heart Rate",
            50,
            250
        )

        exang = st.selectbox(
            "Exercise Induced Angina",
            [0, 1]
        )

        oldpeak = st.number_input(
            "Old Peak",
            0.0,
            10.0
        )

        slope = st.selectbox(
            "Slope",
            [0, 1, 2]
        )

        ca = st.selectbox(
            "Major Vessels",
            [0, 1, 2, 3, 4]
        )

        thal = st.selectbox(
            "Thal",
            [0, 1, 2, 3]
        )

    if st.button("Predict Heart Disease"):

        x = np.array([[
            age,
            sex,
            cp,
            trestbps,
            chol,
            fbs,
            restecg,
            thalach,
            exang,
            oldpeak,
            slope,
            ca,
            thal
        ]])

        # Prediction
        pred = heart_model.predict(x)[0]

        # Probability
        prob = heart_model.predict_proba(x)[0]

        conf = prob[1] * 100
        healthy = prob[0] * 100

        # Prediction Result
        if pred == 1:
            st.error("⚠ High Risk of Heart Disease")
            result = "High Risk"
        else:
            st.success("✅ Low Risk of Heart Disease")
            result = "Low Risk"

        # Risk Level
        risk_level, recommendation = get_risk_level(conf)

        # Save Prediction
        save_prediction(
            patient_name,
            "Heart Disease",
            result,
            conf,
            datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        )

        st.markdown("---")

        # Risk Score
        st.metric(
            "Risk Score",
            f"{conf:.2f}%"
        )

        # Risk Level
        st.info(f"Risk Level : {risk_level}")

        # Disease & Healthy Probability
        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Disease Probability",
                f"{conf:.2f}%"
            )

        with col2:
            st.metric(
                "Healthy Probability",
                f"{healthy:.2f}%"
            )

        # Progress Bar
        st.progress(int(conf))

        # Recommendation
        st.subheader("Recommendation")

        st.write(recommendation)
        explain_heart(
        age,
        chol,
        trestbps,
        thalach
        )

        # Input Values
        inputs = {
            "Age": age,
            "Sex": "Male" if sex == 1 else "Female",
            "Chest Pain": cp,
            "Rest BP": trestbps,
            "Cholesterol": chol,
            "FBS": fbs,
            "Rest ECG": restecg,
            "Heart Rate": thalach,
            "Exercise Angina": exang,
            "Old Peak": oldpeak,
            "Slope": slope,
            "CA": ca,
            "Thal": thal,
            "Risk Level": risk_level,
            "Disease Probability": f"{conf:.2f}%",
            "Healthy Probability": f"{healthy:.2f}%"
        }

        path = generate_report(
            patient_name,
            "Heart Disease",
            result,
            conf,
            inputs
        )

        with open(path, "rb") as f:
            st.download_button(
                "Download Report",
                f,
                "Heart_Disease_Report.pdf"
            )
# ===========================================
# Lung Cancer
# ===========================================
elif selected == "Lung Cancer":

    st.header("Lung Cancer Prediction")

    c1, c2 = st.columns(2)

    with c1:
        age = st.number_input("Age", 1, 120)

        gender = st.selectbox(
            "Gender",
            [0, 1],
            format_func=lambda x: "Female" if x == 0 else "Male"
        )

        smoking = st.selectbox(
            "Smoking",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        finger = st.selectbox(
            "Finger Discoloration",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        stress = st.selectbox(
            "Mental Stress",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        pollution = st.selectbox(
            "Exposure To Pollution",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        illness = st.selectbox(
            "Long Term Illness",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        energy = st.slider(
            "Energy Level",
            0,
            10
        )

    with c2:

        immune = st.selectbox(
            "Immune Weakness",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        breathing = st.selectbox(
            "Breathing Issue",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        alcohol = st.selectbox(
            "Alcohol Consumption",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        throat = st.selectbox(
            "Throat Discomfort",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        oxygen = st.number_input(
            "Oxygen Saturation",
            50,
            100,
            98
        )

        chest = st.selectbox(
            "Chest Tightness",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        family = st.selectbox(
            "Family History",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        smoke_family = st.selectbox(
            "Smoking Family History",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        stress_immune = st.selectbox(
            "Stress Immune",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

    if st.button("Predict Lung Cancer"):

        x = np.array([[
            age,
            gender,
            smoking,
            finger,
            stress,
            pollution,
            illness,
            energy,
            immune,
            breathing,
            alcohol,
            throat,
            oxygen,
            chest,
            family,
            smoke_family,
            stress_immune
        ]])

        # Prediction
        pred = lung_model.predict(x)[0]

        # Probability
        prob = lung_model.predict_proba(x)[0]

        conf = prob[1] * 100
        healthy = prob[0] * 100

        # Prediction Result
        if pred == 1:
            st.error("⚠ High Risk of Lung Cancer")
            result = "High Risk"
        else:
            st.success("✅ Low Risk of Lung Cancer")
            result = "Low Risk"

        # Risk Level
        risk_level, recommendation = get_risk_level(conf)

        # Save Prediction
        save_prediction(
            patient_name,
            "Lung Cancer",
            result,
            conf,
            datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        )

        st.markdown("---")

        # Risk Score
        st.metric(
            "Risk Score",
            f"{conf:.2f}%"
        )

        # Risk Level
        st.info(f"Risk Level : {risk_level}")

        # Disease & Healthy Probability
        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Disease Probability",
                f"{conf:.2f}%"
            )

        with col2:
            st.metric(
                "Healthy Probability",
                f"{healthy:.2f}%"
            )

        # Progress Bar
        st.progress(int(conf))

        # Recommendation
        st.subheader("Recommendation")
        st.write(recommendation)
        explain_lung(
        smoking,
        pollution,
        family,
        oxygen
        )

        # Inputs
        inputs = {

            "Age": age,

            "Gender": "Male" if gender else "Female",

            "Smoking": "Yes" if smoking else "No",

            "Finger Discoloration": "Yes" if finger else "No",

            "Mental Stress": "Yes" if stress else "No",

            "Exposure To Pollution": "Yes" if pollution else "No",

            "Long Term Illness": "Yes" if illness else "No",

            "Energy Level": energy,

            "Immune Weakness": "Yes" if immune else "No",

            "Breathing Issue": "Yes" if breathing else "No",

            "Alcohol Consumption": "Yes" if alcohol else "No",

            "Throat Discomfort": "Yes" if throat else "No",

            "Oxygen Saturation": oxygen,

            "Chest Tightness": "Yes" if chest else "No",

            "Family History": "Yes" if family else "No",

            "Smoking Family History": "Yes" if smoke_family else "No",

            "Stress Immune": "Yes" if stress_immune else "No",

            "Risk Level": risk_level,

            "Disease Probability": f"{conf:.2f}%",

            "Healthy Probability": f"{healthy:.2f}%"
        }

        path = generate_report(
            patient_name,
            "Lung Cancer",
            result,
            conf,
            inputs
        )

        with open(path, "rb") as f:

            st.download_button(
                "📄 Download Report",
                f,
                "Lung_Cancer_Report.pdf"
            )
# ===========================================
# Stroke
# ===========================================
elif selected == "Stroke":

    st.header("Stroke Prediction")

    c1, c2 = st.columns(2)

    with c1:

        gender = st.selectbox(
            "Gender",
            ["Male", "Female", "Other"]
        )

        age = st.number_input(
            "Age",
            1,
            120
        )

        hypertension = st.selectbox(
            "Hypertension",
            [0, 1]
        )

        heart = st.selectbox(
            "Heart Disease",
            [0, 1]
        )

        married = st.selectbox(
            "Ever Married",
            ["Yes", "No"]
        )

    with c2:

        work = st.selectbox(
            "Work Type",
            [
                "Private",
                "Self-employed",
                "Govt_job",
                "children",
                "Never_worked"
            ]
        )

        residence = st.selectbox(
            "Residence Type",
            [
                "Urban",
                "Rural"
            ]
        )

        glucose = st.number_input(
            "Average Glucose Level",
            40.0,
            300.0
        )

        bmi = st.number_input(
            "BMI",
            10.0,
            70.0
        )

        smoking = st.selectbox(
            "Smoking Status",
            [
                "formerly smoked",
                "never smoked",
                "smokes",
                "Unknown"
            ]
        )

    if st.button("Predict Stroke"):

        sample = pd.DataFrame({

            "gender": [gender],

            "ever_married": [married],

            "work_type": [work],

            "Residence_type": [residence],

            "smoking_status": [smoking],

            "age": [age],

            "hypertension": [hypertension],

            "heart_disease": [heart],

            "avg_glucose_level": [glucose],

            "bmi": [bmi]

        })

        # Prediction
        pred = stroke_model.predict(sample)[0]

        # Probability
        prob = stroke_model.predict_proba(sample)[0]

        conf = prob[1] * 100
        healthy = prob[0] * 100

        # Prediction Result
        if pred == 1:
            st.error("⚠ High Risk of Stroke")
            result = "High Risk"
        else:
            st.success("✅ Low Risk of Stroke")
            result = "Low Risk"

        # Risk Level
        risk_level, recommendation = get_risk_level(conf)

        # Save Prediction
        save_prediction(
            patient_name,
            "Stroke",
            result,
            conf,
            datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        )

        st.markdown("---")

        # Risk Score
        st.metric(
            "Risk Score",
            f"{conf:.2f}%"
        )

        # Risk Level
        st.info(f"Risk Level : {risk_level}")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Disease Probability",
                f"{conf:.2f}%"
            )

        with col2:
            st.metric(
                "Healthy Probability",
                f"{healthy:.2f}%"
            )

        st.progress(int(conf))

        st.subheader("Recommendation")
        st.write(recommendation)
        explain_stroke(
        age,
        hypertension,
        glucose,
        bmi
        )
        # Report Inputs
        inputs = {

            "Gender": gender,

            "Age": age,

            "Hypertension": "Yes" if hypertension else "No",

            "Heart Disease": "Yes" if heart else "No",

            "Ever Married": married,

            "Work Type": work,

            "Residence": residence,

            "Average Glucose": glucose,

            "BMI": bmi,

            "Smoking Status": smoking,

            "Risk Level": risk_level,

            "Disease Probability": f"{conf:.2f}%",

            "Healthy Probability": f"{healthy:.2f}%"

        }

        path = generate_report(
            patient_name,
            "Stroke",
            result,
            conf,
            inputs
        )

        with open(path, "rb") as f:

            st.download_button(
                "📄 Download Report",
                f,
                "Stroke_Report.pdf"
            )
# ===========================================
# Parkinson's
# ===========================================
elif selected == "Parkinson's":

    st.header("Parkinson's Disease Prediction")

    st.info("Enter the voice measurement values.")

    feature_names = [

        "MDVP:Fo(Hz)",
        "MDVP:Fhi(Hz)",
        "MDVP:Flo(Hz)",
        "MDVP:Jitter(%)",
        "MDVP:Jitter(Abs)",
        "MDVP:RAP",
        "MDVP:PPQ",
        "Jitter:DDP",
        "MDVP:Shimmer",
        "MDVP:Shimmer(dB)",
        "Shimmer:APQ3",
        "Shimmer:APQ5",
        "MDVP:APQ",
        "Shimmer:DDA",
        "NHR",
        "HNR",
        "RPDE",
        "DFA",
        "spread1",
        "spread2",
        "D2",
        "PPE"

    ]

    values = []

    col1, col2 = st.columns(2)

    for i, feature in enumerate(feature_names):

        if i % 2 == 0:

            with col1:

                values.append(
                    st.number_input(
                        feature,
                        value=0.0,
                        format="%.6f"
                    )
                )

        else:

            with col2:

                values.append(
                    st.number_input(
                        feature,
                        value=0.0,
                        format="%.6f"
                    )
                )

    if st.button("Predict Parkinson's"):

        x = np.array([values])

        # Prediction
        pred = parkinsons_model.predict(x)[0]

        # Probability
        prob = parkinsons_model.predict_proba(x)[0]

        conf = prob[1] * 100
        healthy = prob[0] * 100

        # Prediction Result
        if pred == 1:
            st.error("⚠ High Risk of Parkinson's Disease")
            result = "High Risk"
        else:
            st.success("✅ Low Risk of Parkinson's Disease")
            result = "Low Risk"

        # Risk Level
        risk_level, recommendation = get_risk_level(conf)

        # Save Prediction
        save_prediction(
            patient_name,
            "Parkinson's Disease",
            result,
            conf,
            datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        )

        st.markdown("---")

        # Risk Score
        st.metric(
            "Risk Score",
            f"{conf:.2f}%"
        )

        # Risk Level
        st.info(f"Risk Level : {risk_level}")

        # Disease & Healthy Probability
        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Disease Probability",
                f"{conf:.2f}%"
            )

        with col2:

            st.metric(
                "Healthy Probability",
                f"{healthy:.2f}%"
            )

        # Progress Bar
        st.progress(int(conf))

        # Recommendation
        st.subheader("Recommendation")

        st.write(recommendation)
        explain_parkinsons(
        values[3],   # MDVP:Jitter(%)
        values[8],   # MDVP:Shimmer
        values[15]   # HNR
        )
        # Input Values
        inputs = dict(zip(feature_names, values))

        inputs["Risk Level"] = risk_level
        inputs["Disease Probability"] = f"{conf:.2f}%"
        inputs["Healthy Probability"] = f"{healthy:.2f}%"

        # Generate Report
        path = generate_report(
            patient_name,
            "Parkinson's Disease",
            result,
            conf,
            inputs
        )

        with open(path, "rb") as f:

            st.download_button(
                "📄 Download Report",
                f,
                "Parkinson_Report.pdf"
            )
# ===========================================
# Liver Disease
# ===========================================
elif selected == "Liver Disease":

    st.header("Liver Disease Prediction")

    c1, c2 = st.columns(2)

    with c1:

        age = st.number_input("Age", 1, 120)

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        total_bilirubin = st.number_input(
            "Total Bilirubin",
            0.0,
            100.0
        )

        direct_bilirubin = st.number_input(
            "Direct Bilirubin",
            0.0,
            50.0
        )

        alk = st.number_input(
            "Alkaline Phosphotase",
            0,
            2500
        )

    with c2:

        alt = st.number_input(
            "Alamine Aminotransferase (ALT)",
            0,
            2500
        )

        ast = st.number_input(
            "Aspartate Aminotransferase (AST)",
            0,
            2500
        )

        protein = st.number_input(
            "Total Proteins",
            0.0,
            20.0
        )

        albumin = st.number_input(
            "Albumin",
            0.0,
            10.0
        )

        ratio = st.number_input(
            "Albumin Globulin Ratio",
            0.0,
            5.0
        )

    if st.button("Predict Liver Disease"):

        gender_value = 1 if gender == "Male" else 0

        x = np.array([[
            age,
            gender_value,
            total_bilirubin,
            direct_bilirubin,
            alk,
            alt,
            ast,
            protein,
            albumin,
            ratio
        ]])

        # Prediction
        pred = liver_model.predict(x)[0]

        # Probability
        prob = liver_model.predict_proba(x)[0]

        conf = prob[1] * 100
        healthy = prob[0] * 100

        # Prediction Result
        if pred == 1:
            st.error("⚠ High Risk of Liver Disease")
            result = "High Risk"
        else:
            st.success("✅ Low Risk of Liver Disease")
            result = "Low Risk"

        # Risk Level
        risk_level, recommendation = get_risk_level(conf)

        # Save Prediction
        save_prediction(
            patient_name,
            "Liver Disease",
            result,
            conf,
            datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        )

        st.markdown("---")

        # Risk Score
        st.metric(
            "Risk Score",
            f"{conf:.2f}%"
        )

        # Risk Level
        st.info(f"Risk Level : {risk_level}")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Disease Probability",
                f"{conf:.2f}%"
            )

        with col2:

            st.metric(
                "Healthy Probability",
                f"{healthy:.2f}%"
            )

        # Progress Bar
        st.progress(int(conf))

        # Recommendation
        st.subheader("Recommendation")
        st.write(recommendation)
        explain_liver(
        total_bilirubin,
        alt,
        ast,
        albumin
        )
        # Report Inputs
        inputs = {

            "Age": age,

            "Gender": gender,

            "Total Bilirubin": total_bilirubin,

            "Direct Bilirubin": direct_bilirubin,

            "Alkaline Phosphotase": alk,

            "ALT": alt,

            "AST": ast,

            "Total Proteins": protein,

            "Albumin": albumin,

            "Albumin/Globulin Ratio": ratio,

            "Risk Level": risk_level,

            "Disease Probability": f"{conf:.2f}%",

            "Healthy Probability": f"{healthy:.2f}%"

        }

        path = generate_report(
            patient_name,
            "Liver Disease",
            result,
            conf,
            inputs,
            
        )

        with open(path, "rb") as f:

            st.download_button(
                "Download Report",
                f,
                "Liver_Disease_Report.pdf"
            )
# ===========================================
# Patient History
# ===========================================
elif selected == "Patient History":

    st.header("Patient History")

    data = get_all_predictions()

    if not data:
        st.info("No patient records available.")

    else:
        import pandas as pd

        df = pd.DataFrame(
            data,
            columns=[
                "ID",
                "Patient",
                "Disease",
                "Prediction",
                "Confidence",
                "Date & Time"
            ]
        )

        search = st.text_input("Search Patient")

        if search:
            df = df[
                df["Patient"].str.contains(
                    search,
                    case=False,
                    na=False
                )
            ]

        st.dataframe(df, use_container_width=True)

        csv = df.to_csv(index=False)

        st.download_button(
            "Download CSV",
            csv,
            "patient_history.csv",
            "text/csv"
        )

        record = st.number_input(
            "Delete Record ID",
            min_value=1,
            step=1
        )

        if st.button("Delete Record"):
            delete_prediction(record)
            st.success("Record deleted successfully.")
            st.rerun()
st.markdown("---")
# ===========================================
# Footer
# ===========================================
st.markdown(
    """
    <center>
        <h4>🩺 AI Multi Disease Prediction System</h4>
        <p>
            Diabetes | Heart Disease | Lung Cancer |
            Stroke | Parkinson's | Liver Disease
        </p>
    </center>
    """,
    unsafe_allow_html=True
)           