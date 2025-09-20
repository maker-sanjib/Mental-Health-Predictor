# models/predict_voice.py
import joblib
from voice_features import extract_features

def predict_emotion(file_path):
    try:
        model = joblib.load("models/saved/voice_model.pkl")
        features = extract_features(file_path)
        if features is not None:
            prediction = model.predict([features])[0]
            return prediction
        else:
            return "❌ Could not extract features from the audio file."
    except Exception as e:
        return f"❌ Error: {e}"
