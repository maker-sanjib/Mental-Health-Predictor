import os
import librosa
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

DATA_PATH = r"D:\MentalHealthPredictor\data\audio_speech_actors_01-24"

# Emotion label mapping based on RAVDESS naming convention
EMOTIONS = {
    '01': 'Neutral',
    '02': 'Calm',
    '03': 'Happy',
    '04': 'Sad',
    '05': 'Angry',
    '06': 'Fearful',
    '07': 'Disgust',
    '08': 'Surprised'
}

def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=None)
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        return np.mean(mfccs.T, axis=0)
    except Exception as e:
        print(f"Error extracting features from {file_path}: {e}")
        return None

def get_data():
    X, y = [], []

    for root, _, files in os.walk(DATA_PATH):
        for file in files:
            if file.endswith(".wav"):
                emotion_code = file.split("-")[2]
                label = EMOTIONS.get(emotion_code)
                if not label:
                    continue
                file_path = os.path.join(root, file)
                features = extract_features(file_path)
                if features is not None:
                    X.append(features)
                    y.append(label)

    return np.array(X), np.array(y)

if __name__ == "__main__":
    print("Extracting features...")
    X, y = get_data()
    print(f"Total samples: {len(X)}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    # Save model
    os.makedirs("models/saved", exist_ok=True)
    joblib.dump(model, "models/saved/voice_model.pkl")
    print("\n✅ Voice emotion model saved to models/saved/voice_model.pkl")
