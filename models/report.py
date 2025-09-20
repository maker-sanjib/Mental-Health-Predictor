# models/report.py

from fpdf import FPDF
import os
from datetime import datetime
from gemini_recommender import get_gemini_recommendation


def generate_report(text_input, text_result, sleep_input, sleep_result, filename="mental_health_report.pdf"):
    pdf = FPDF()
    pdf.add_page()

    # Title
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "MindTrack AI - Mental Health Report", ln=True, align='C')
    pdf.ln(10)

    # Timestamp
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(5)

    # Text Analysis
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, "Text Analysis", ln=True)
    pdf.set_font("Arial", '', 12)
    pdf.multi_cell(0, 10, f"Input Statement: {text_input}")
    pdf.cell(0, 10, f"Prediction: {text_result}", ln=True)
    pdf.ln(5)

    # Sleep & Lifestyle Analysis
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, "Sleep & Lifestyle Analysis", ln=True)
    pdf.set_font("Arial", '', 12)
    for key, value in sleep_input.items():
        pdf.cell(0, 10, f"{key}: {value}", ln=True)
    pdf.cell(0, 10, f"Prediction: {sleep_result}", ln=True)
    pdf.ln(10)

    # Gemini Recommendation
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, "Personalized Recommendation (Gemini)", ln=True)
    pdf.set_font("Arial", '', 12)

    try:
        recommendation = get_gemini_recommendation(text_input, text_result, sleep_input, sleep_result)
    except Exception as e:
        recommendation = f"Error fetching recommendation from Gemini API: {e}"

    pdf.multi_cell(0, 10, recommendation)

    # Save PDF
    os.makedirs("reports", exist_ok=True)
    filepath = os.path.join("reports", filename)
    pdf.output(filepath)
    print(f"\n📄 Report saved to: {filepath}")
