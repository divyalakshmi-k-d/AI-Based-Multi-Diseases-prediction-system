# 🩺 AI-Based Multi-Disease Prediction System

An AI-powered healthcare application built with **Python**, **Streamlit**, and **Machine Learning** that predicts the likelihood of multiple diseases. The system provides real-time predictions, risk assessment, explainable AI insights, PDF report generation, and patient data management.

The application currently predicts:

- 🩸 Diabetes
- ❤️ Heart Disease
- 🫀 Stroke
- 🫁 Lung Cancer
- 🧬 Liver Disease
- 🧠 Parkinson's Disease

## ✨ Features

- Multi-disease prediction
- Real-time predictions using trained ML models
- Interactive Streamlit dashboard
- Risk assessment module
- Explainable AI support
- PDF report generation
- Patient database management
- Fast and user-friendly interface
- Pre-trained machine learning models

## 🛠️ Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Joblib
- SQLite
- ReportLab (PDF Generation)

---

## 📁 Project Structure

```
MULTI_DISEASE_PREDICTION/
│
├── dataset/
│   ├── diabetes.csv
│   ├── heart.csv
│   ├── liver.csv
│   ├── Lung_Cancer.csv
│   ├── parkinsons.csv
│   └── stroke.csv
│
├── model/
│   ├── diabetes_model.pkl
│   ├── heart_model.pkl
│   ├── liver_model.pkl
│   ├── lung_model.pkl
│   ├── parkinsons_model.pkl
│   └── stroke_model.pkl
│
├── reports/
│   └── report.pdf
│
├── app.py
├── train_model.py
├── Explainable_AI.py
├── risk.py
├── database.py
├── report_generator.py
├── patients.db
├── requirements.txt
└── README.md
```

---

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/MULTI_DISEASE_PREDICTION.git
```

### 2. Navigate to the Project Folder

```bash
cd MULTI_DISEASE_PREDICTION
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📊 Dataset

The datasets are stored inside the **dataset/** folder.

```
dataset/
├── diabetes.csv
├── heart.csv
├── liver.csv
├── Lung_Cancer.csv
├── parkinsons.csv
└── stroke.csv
```

Datasets can be obtained from:

- Kaggle
- UCI Machine Learning Repository

---

## 🤖 Train Machine Learning Models

To retrain all disease prediction models, run:

```bash
python train_model.py
```

The trained models will be saved inside the **model/** directory.

---

## ▶️ Run the Application

Launch the Streamlit application:

```bash
streamlit run app.py
```

Open your browser and navigate to:

```
http://localhost:8501
```

---

## 📄 Reports

The system can generate downloadable PDF medical reports.

Generated reports are stored in:

```
reports/
```

---

## 🧠 Explainable AI

The application includes an Explainable AI module (`Explainable_AI.py`) that helps users understand how the prediction model arrived at its results, improving transparency and trust.

---

## ⚠️ Risk Assessment

The `risk.py` module evaluates the predicted disease risk level and provides additional insights to support interpretation of the prediction results.

---

## 🗄️ Database

Patient records and prediction history are stored using an SQLite database:

```
patients.db
```

---

## 📦 Dependencies

Install all required packages using:

```bash
pip install -r requirements.txt
```
```bash
python -m streamlit run app.py
```
---

## 🔮 Future Enhancements

- User authentication and login
- Cloud deployment
- Additional disease prediction models
- Prediction history dashboard
- Model performance analytics
- REST API integration
- Email report delivery

---

## 🤝 Contributing

Contributions are welcome.

1. Fork the repository.
2. Create a new feature branch.
3. Commit your changes.
4. Push the branch.
5. Open a Pull Request.

---

## 📄 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

Developed as a Machine Learning and Streamlit-based healthcare prediction system for early disease detection and risk assessment.
