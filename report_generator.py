from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
import os

def generate_report(
    patient_name,
    disease,
    prediction,
    confidence,
    inputs,
    filename="reports/report.pdf"
):
    # Create reports folder if it doesn't exist
    os.makedirs("reports", exist_ok=True)

    styles = getSampleStyleSheet()

    doc = SimpleDocTemplate(filename)

    elements = []

    # Title
    elements.append(Paragraph("<b>AI Disease Prediction Report</b>", styles['Title']))
    elements.append(Spacer(1, 20))

    # Patient Details
    elements.append(Paragraph(f"<b>Patient Name:</b> {patient_name}", styles['Normal']))
    elements.append(Paragraph(f"<b>Disease:</b> {disease}", styles['Normal']))
    elements.append(Paragraph(f"<b>Prediction:</b> {prediction}", styles['Normal']))
    elements.append(Paragraph(f"<b>Confidence:</b> {confidence:.2f}%", styles['Normal']))
    elements.append(Spacer(1, 15))

    # Input Values
    elements.append(Paragraph("<b>Patient Parameters</b>", styles['Heading2']))

    for key, value in inputs.items():
        elements.append(Paragraph(f"{key}: {value}", styles['Normal']))

    elements.append(Spacer(1, 15))

    # Recommendation
    elements.append(Paragraph("<b>Recommendation</b>", styles['Heading2']))

    if prediction == "High Risk":
        recommendation = """
        • Consult a doctor immediately.<br/>
        • Maintain a healthy diet.<br/>
        • Exercise regularly.<br/>
        • Take medicines only as prescribed by a doctor.
        """
    else:
        recommendation = """
        • Continue a healthy lifestyle.<br/>
        • Exercise regularly.<br/>
        • Get routine health check-ups.
        """

    elements.append(Paragraph(recommendation, styles['Normal']))
    elements.append(Spacer(1, 20))

    # Disclaimer
    elements.append(Paragraph("<b>Disclaimer</b>", styles['Heading2']))
    elements.append(
        Paragraph(
            "This report is generated using a Machine Learning model. "
            "It is only for educational purposes and should not replace professional medical advice.",
            styles['Normal']
        )
    )

    doc.build(elements)

    return filename