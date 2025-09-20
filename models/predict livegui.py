import tkinter as tk
from tkinter import filedialog, messagebox
import sounddevice as sd
from scipy.io.wavfile import write
import numpy as np
import os
import joblib
from voice_features import extract_features

# Load trained model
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

def record_voice():
    fs = 22050  # Sampling rate
    duration = 5  # seconds

    try:
        result_label.config(text="🎤 Recording...")
        root.update()

        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
        sd.wait()  # Wait until recording is finished

        os.makedirs("temp", exist_ok=True)
        file_path = "temp/recorded.wav"
        write(file_path, fs, recording)

        result = predict_emotion(file_path)
        result_label.config(text=result)

    except Exception as e:
        result_label.config(text=f"Recording error: {e}")

# GUI setup
root = tk.Tk()
root.title("MindTrack AI - Voice Emotion Detector")
root.geometry("420x280")

tk.Label(root, text="🎧 Voice Emotion Detection", font=("Arial", 16, "bold")).pack(pady=10)

tk.Button(root, text="🎙️ Record Live Voice (5 sec)", font=("Arial", 12), command=record_voice).pack(pady=10)

tk.Button(root, text="📂 Choose Audio File", font=("Arial", 12), command=browse_file).pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 13), wraplength=380, justify="center", fg="blue")
result_label.pack(pady=20)

root.mainloop()
