# models/predicts.py
import joblib
import pandas as pd

def predict_text(input_text):
    model = joblib.load('models/saved/text_model.pkl')
    vectorizer = joblib.load('models/saved/text_vectorizer.pkl')
    X = vectorizer.transform([input_text])
    return model.predict(X)[0]

def predict_sleep(input_dict):
    model = joblib.load('models/saved/sleep_model.pkl')
    scaler = joblib.load('models/saved/sleep_scaler.pkl')
    expected_cols = joblib.load('models/saved/sleep_columns.pkl')

    df = pd.DataFrame([input_dict])
    df = pd.get_dummies(df)

    # Add missing columns and sort
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0
    df = df[expected_cols]

    # Scale
    df_scaled = scaler.transform(df)

    return model.predict(df_scaled)[0]
