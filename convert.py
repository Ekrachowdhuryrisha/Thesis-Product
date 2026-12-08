import pandas as pd

df = pd.read_csv("heart.csv")
out = pd.DataFrame({
    "Age": df["age"],
    "Sex": df["sex"].map({1: "M", 0: "F"}),
    "ChestPainType": df["cp"].map({0: "TA", 1: "ATA", 2: "NAP", 3: "ASY"}),
    "RestingBP": df["trestbps"],
    "Cholesterol": df["chol"],
    "FastingBS": df["fbs"],
    "RestingECG": df["restecg"].map({0: "Normal", 1: "ST", 2: "LVH"}),
    "MaxHR": df["thalach"],
    "ExerciseAngina": df["exang"].map({1: "Y", 0: "N"}),
    "Oldpeak": df["oldpeak"],
    "ST_Slope": df["slope"].map({0: "Up", 1: "Flat", 2: "Down"}),
    "HeartDisease": df["target"],
})
out.to_csv("heart_converted.csv", index=False)
print(out.shape)
print(out.groupby("ChestPainType")["HeartDisease"].mean())