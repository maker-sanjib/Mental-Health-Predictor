import tkinter as tk
from tkinter import filedialog, messagebox
import joblib
from voice_features import extract_features

# Load model once
model = joblib.load("models/saved/voice_model.pkl")

def predict_emotion(file_path):
    try:
        features = extract_features(file_path)
        if features is None:
            return "❌ Could not extract features."
        prediction = model.predict([features])[0]
        return f"🎙️ Predicted Emotion: {prediction}"
    except Exception as e:
        return f"❌ Error: {e}"

def browse_file():
    file_path = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
    if file_path:
        result = predict_emotion(file_path)
        result_label.config(text=result)

# GUI setup
root = tk.Tk()
root.title("Voice Emotion Predictor - MindTrack AI")
root.geometry("400x200")

title = tk.Label(root, text="🎧 Voice Emotion Prediction", font=("Arial", 16, "bold"))
title.pack(pady=10)

browse_btn = tk.Button(root, text="Choose Audio File", command=browse_file, font=("Arial", 12))
browse_btn.pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 12), wraplength=380, justify="center")
result_label.pack(pady=10)

root.mainloop()
