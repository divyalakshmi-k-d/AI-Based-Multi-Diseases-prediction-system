# risk.py

def get_risk_level(confidence):

    if confidence < 30:
        return "🟢 Low Risk", "Maintain a healthy lifestyle."

    elif confidence < 60:
        return "🟡 Moderate Risk", "Monitor your health regularly."

    elif confidence < 80:
        return "🟠 High Risk", "Consult a doctor for further evaluation."

    else:
        return "🔴 Very High Risk", "Immediate medical consultation is recommended."