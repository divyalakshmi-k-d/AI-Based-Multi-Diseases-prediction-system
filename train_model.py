import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

os.makedirs("model", exist_ok=True)

# ===========================================
# Generic Training Function
# ===========================================

def train_numeric_model(df, features, target, model_name):

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ))
    ])

    pipeline.fit(X_train, y_train)

    pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, pred)

    print(f"{model_name} Accuracy : {acc:.4f}")

    joblib.dump(pipeline, f"model/{model_name}.pkl")


# ===========================================
# Diabetes
# ===========================================

print("\nTraining Diabetes...")

diabetes = pd.read_csv("dataset/diabetes.csv")

features = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "Age"
]

train_numeric_model(
    diabetes,
    features,
    "Outcome",
    "diabetes_model"
)

# ===========================================
# Heart Disease
# ===========================================

print("\nTraining Heart Disease...")

heart = pd.read_csv("dataset/heart.csv")

features = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal"
]

train_numeric_model(
    heart,
    features,
    "target",
    "heart_model"
)

# ===========================================
# Lung Cancer
# ===========================================

print("\nTraining Lung Cancer...")

lung = pd.read_csv("dataset/Lung_Cancer.csv")

lung["PULMONARY_DISEASE"] = lung["PULMONARY_DISEASE"].map({
    "NO":0,
    "YES":1
})

features = [
    "AGE",
    "GENDER",
    "SMOKING",
    "FINGER_DISCOLORATION",
    "MENTAL_STRESS",
    "EXPOSURE_TO_POLLUTION",
    "LONG_TERM_ILLNESS",
    "ENERGY_LEVEL",
    "IMMUNE_WEAKNESS",
    "BREATHING_ISSUE",
    "ALCOHOL_CONSUMPTION",
    "THROAT_DISCOMFORT",
    "OXYGEN_SATURATION",
    "CHEST_TIGHTNESS",
    "FAMILY_HISTORY",
    "SMOKING_FAMILY_HISTORY",
    "STRESS_IMMUNE"
]

train_numeric_model(
    lung,
    features,
    "PULMONARY_DISEASE",
    "lung_model"
)

# ===========================================
# Stroke
# ===========================================

print("\nTraining Stroke...")

stroke = pd.read_csv("dataset/stroke.csv")

stroke = stroke.drop(columns=["id"], errors="ignore")

stroke["bmi"] = stroke["bmi"].fillna(stroke["bmi"].median())

categorical = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status"
]

numeric = [
    "age",
    "hypertension",
    "heart_disease",
    "avg_glucose_level",
    "bmi"
]

X = stroke[categorical + numeric]
y = stroke["stroke"]

preprocessor = ColumnTransformer([
    (
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]),
        categorical
    ),
    (
        "num",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]),
        numeric
    )
])

pipeline = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

pipeline.fit(X_train, y_train)

pred = pipeline.predict(X_test)

acc = accuracy_score(y_test, pred)

print("Stroke Accuracy :", acc)

joblib.dump(
    pipeline,
    "model/stroke_model.pkl"
)

# ===========================================
# Parkinson's
# ===========================================

print("\nTraining Parkinson's...")

parkinson = pd.read_csv("dataset/parkinsons.csv")

parkinson = parkinson.drop(columns=["name"], errors="ignore")

X = parkinson.drop("status", axis=1)
y = parkinson["status"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))
])

pipeline.fit(X_train, y_train)

pred = pipeline.predict(X_test)

acc = accuracy_score(y_test, pred)

print("Parkinson Accuracy :", acc)

joblib.dump(
    pipeline,
    "model/parkinsons_model.pkl"
)

# ===========================================
# Liver Disease
# ===========================================

print("\nTraining Liver Disease...")

liver = pd.read_csv("dataset/liver.csv")

liver["Gender"] = liver["Gender"].map({
    "Male":1,
    "Female":0
})

liver["Dataset"] = liver["Dataset"].replace({
    2:0
})

X = liver.drop("Dataset", axis=1)
y = liver["Dataset"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))
])

pipeline.fit(X_train, y_train)

pred = pipeline.predict(X_test)

acc = accuracy_score(y_test, pred)

print("Liver Accuracy :", acc)

joblib.dump(
    pipeline,
    "model/liver_model.pkl"
)

print("\n===================================")
print("All Models Trained Successfully")
print("===================================")