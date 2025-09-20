# models/train_models.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
import os

def train_text_model():
    df = pd.read_csv(r"D:\MentalHealthPredictor\data\Socialmedia depression.csv")
    df.dropna(inplace=True)

    vectorizer = TfidfVectorizer(stop_words='english', max_features=500)
    X = vectorizer.fit_transform(df['statement'])
    y = df['status'].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression()
    model.fit(X_train, y_train)

    os.makedirs('models/saved', exist_ok=True)
    joblib.dump(model, 'models/saved/text_model.pkl')
    joblib.dump(vectorizer, 'models/saved/text_vectorizer.pkl')
    print("Text model trained and saved.")

def train_sleep_model():
    df = pd.read_csv(r"D:\MentalHealthPredictor\data\Sleep_health_and_lifestyle_dataset.csv")
    df.dropna(inplace=True)
    df.columns = df.columns.str.strip()

    X = df.drop(columns=['Sleep Disorder'])
    y = df['Sleep Disorder']

    # One-hot encoding
    X = pd.get_dummies(X, drop_first=True)

    # Save the column names
    feature_columns = X.columns.tolist()

    # Scale
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Train model
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter=2000)
    model.fit(X, y)

    # Save everything
    os.makedirs('models/saved', exist_ok=True)
    joblib.dump(model, 'models/saved/sleep_model.pkl')
    joblib.dump(scaler, 'models/saved/sleep_scaler.pkl')
    joblib.dump(feature_columns, 'models/saved/sleep_columns.pkl')

    print("Sleep model trained and saved.")

if __name__ == '__main__':
    train_text_model()
    train_sleep_model()
