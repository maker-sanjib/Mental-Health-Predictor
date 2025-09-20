import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()  # Load key from .env file

def get_gemini_recommendation(text_input, text_result, sleep_input, sleep_result):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Please set your GEMINI_API_KEY in the environment or .env file.")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('models/gemini-1.5-pro-latest')

    prompt = f"""
You are a mental health assistant. Given this input, provide a short and supportive recommendation.

Text: "{text_input}" → {text_result}
Sleep & Lifestyle → {sleep_result}
Sleep Input: {sleep_input}

Return a brief message (3–4 lines).
"""
    response = model.generate_content(prompt)
    return response.text.strip()
