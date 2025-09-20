from predicts import predict_text, predict_sleep
from report import generate_report



def main():
    print("Welcome to MindTrack AI")
    
    # Text Analysis
    text = input("Enter your current thoughts or statements: ")
    text_result = predict_text(text)
    print(f"\n🧠 Text Model Prediction: {text_result}")

    # Sleep Prediction
    print("\nPlease enter your sleep and lifestyle details:")
    sleep_input = {
        "Age": int(input("Age: ")),
        "Gender": input("Gender (Male/Female): "),
        "Occupation": input("Occupation: "),
        "Sleep Duration": float(input("Sleep Duration (hours): ")),
        "Quality of Sleep": int(input("Quality of Sleep (scale 1-10): ")),
        "Physical Activity Level": int(input("Activity Level (1-10): ")),
        "Stress Level": int(input("Stress Level (1-10): ")),
        "BMI Category": input("BMI Category (Normal/Overweight/etc): "),
        "Heart Rate": int(input("Heart Rate: ")),
        "Daily Steps": int(input("Daily Steps: ")),
        "Blood Pressure": input("Blood Pressure (e.g., 120/80): ")
    }

    sleep_result = predict_sleep(sleep_input)
    print(f"\n🛌 Sleep Model Prediction: {sleep_result}")

if __name__ == '__main__':
    main()
