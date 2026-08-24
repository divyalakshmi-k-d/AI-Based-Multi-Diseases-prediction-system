import streamlit as st

# ---------------- Diabetes ----------------

def explain_diabetes(glucose, bmi, age, bp):

    st.subheader("🧠 AI Explanation")

    if glucose > 140:
        st.warning(f"🔸 High Glucose Level ({glucose}) increases diabetes risk.")

    if bmi > 30:
        st.warning(f"🔸 High BMI ({bmi}) indicates obesity.")

    if age > 50:
        st.warning(f"🔸 Age ({age}) is an important risk factor.")

    if bp > 90:
        st.warning(f"🔸 Blood Pressure ({bp}) is above the normal range.")


# ---------------- Heart Disease ----------------

def explain_heart(age, chol, trestbps, thalach):

    st.subheader("🧠 AI Explanation")

    if age > 50:
        st.warning(f"🔸 Age ({age}) increases heart disease risk.")

    if chol > 240:
        st.warning(f"🔸 High Cholesterol ({chol}) increases heart disease risk.")

    if trestbps > 140:
        st.warning(f"🔸 High Blood Pressure ({trestbps}) is a major risk factor.")

    if thalach < 120:
        st.warning(f"🔸 Low Maximum Heart Rate ({thalach}) may indicate heart problems.")


# ---------------- Lung Cancer ----------------

def explain_lung(smoking, pollution, family, oxygen):

    st.subheader("🧠 AI Explanation")

    if smoking == 1:
        st.warning("🔸 Smoking is the biggest risk factor for lung cancer.")

    if pollution == 1:
        st.warning("🔸 Exposure to pollution increases lung cancer risk.")

    if family == 1:
        st.warning("🔸 Family history contributes to lung cancer risk.")

    if oxygen < 95:
        st.warning(f"🔸 Oxygen Saturation ({oxygen}%) is below normal.")


# ---------------- Stroke ----------------

def explain_stroke(age, hypertension, glucose, bmi):

    st.subheader("🧠 AI Explanation")

    if age > 60:
        st.warning(f"🔸 Age ({age}) increases stroke risk.")

    if hypertension == 1:
        st.warning("🔸 Hypertension is a major cause of stroke.")

    if glucose > 140:
        st.warning(f"🔸 High Glucose ({glucose}) increases stroke risk.")

    if bmi > 30:
        st.warning(f"🔸 High BMI ({bmi}) increases stroke risk.")


# ---------------- Parkinson's ----------------

def explain_parkinsons(jitter, shimmer, hnr):

    st.subheader("🧠 AI Explanation")

    if jitter > 0.01:
        st.warning(f"🔸 High Jitter ({jitter}) indicates voice instability.")

    if shimmer > 0.05:
        st.warning(f"🔸 High Shimmer ({shimmer}) indicates abnormal voice amplitude.")

    if hnr < 20:
        st.warning(f"🔸 Low Harmonic-to-Noise Ratio ({hnr}) may indicate Parkinson's disease.")


# ---------------- Liver Disease ----------------

def explain_liver(total_bilirubin, alt, ast, albumin):

    st.subheader("🧠 AI Explanation")

    if total_bilirubin > 1.2:
        st.warning(f"🔸 High Bilirubin ({total_bilirubin}) indicates possible liver dysfunction.")

    if alt > 56:
        st.warning(f"🔸 ALT ({alt}) is above the normal range.")

    if ast > 40:
        st.warning(f"🔸 AST ({ast}) is above the normal range.")

    if albumin < 3.5:
        st.warning(f"🔸 Low Albumin ({albumin}) may indicate poor liver function.")