# gui_app.py

import tkinter as tk
from tkinter import messagebox
from predicts import predict_text, predict_sleep
from report import generate_report

def generate():
    text_input = text_box.get("1.0", tk.END).strip()
    if not text_input:
        messagebox.showwarning("Input Error", "Please enter your mental health thoughts.")
        return

    sleep_input = {
        "Age": int(age_var.get()),
        "Gender": gender_var.get(),
        "Occupation": occupation_var.get(),
        "Sleep Duration": float(sleep_duration_var.get()),
        "Quality of Sleep": int(quality_var.get()),
        "Physical Activity Level": int(activity_var.get()),
        "Stress Level": int(stress_var.get()),
        "BMI Category": bmi_var.get(),
        "Heart Rate": int(heart_var.get()),
        "Daily Steps": int(steps_var.get()),
        "Blood Pressure": bp_var.get()
    }

    # Run predictions
    text_result = predict_text(text_input)
    sleep_result = predict_sleep(sleep_input)

    # Generate report
    generate_report(text_input, text_result, sleep_input, sleep_result)
    messagebox.showinfo("Success", "Mental Health Report Generated!")

root = tk.Tk()
root.title("MindTrack AI - GUI")
root.geometry("600x700")

# --- Mental Health Text ---
tk.Label(root, text="🧠 Enter Your Current Thoughts:").pack()
text_box = tk.Text(root, height=4, width=70)
text_box.pack()

# --- Sleep Info ---
def add_entry(label, var_type):
    frame = tk.Frame(root)
    frame.pack()
    tk.Label(frame, text=label + ": ", width=25, anchor='w').pack(side=tk.LEFT)
    var = var_type()
    entry = tk.Entry(frame, textvariable=var, width=30)
    entry.pack(side=tk.LEFT)
    return var

age_var = add_entry("Age", tk.IntVar)
gender_var = add_entry("Gender (Male/Female)", tk.StringVar)
occupation_var = add_entry("Occupation", tk.StringVar)
sleep_duration_var = add_entry("Sleep Duration (hrs)", tk.DoubleVar)
quality_var = add_entry("Quality of Sleep (1–10)", tk.IntVar)
activity_var = add_entry("Activity Level (1–10)", tk.IntVar)
stress_var = add_entry("Stress Level (1–10)", tk.IntVar)
bmi_var = add_entry("BMI Category", tk.StringVar)
heart_var = add_entry("Heart Rate", tk.IntVar)
steps_var = add_entry("Daily Steps", tk.IntVar)
bp_var = add_entry("Blood Pressure (e.g., 120/80)", tk.StringVar)

# --- Generate Button ---
tk.Button(root, text="Generate Report", command=generate, bg="green", fg="white", width=30, height=2).pack(pady=20)

root.mainloop()
