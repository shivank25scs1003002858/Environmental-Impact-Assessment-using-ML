import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt

df = pd.read_csv("eia_sample_dataset.csv")

df = df.drop_duplicates()
df.fillna(df.median(numeric_only=True), inplace=True)

def label_row(r):
    high = (
        r["noise_db"] > 75 or
        r["air_pm25_ug_per_m3"] > 90 or
        r["water_pollutants_mg_per_m3"] > 120 or
        r["deforestation_m3"] > 5000
    )
    moderate = (
        r["noise_db"] > 60 or
        r["air_pm25_ug_per_m3"] > 60 or
        r["water_pollutants_mg_per_m3"] > 80 or
        r["water_usage_m3"] > 2000
    )

    if high: return "High"
    elif moderate: return "Moderate"
    else: return "Low"

df["impact_label"] = df.apply(label_row, axis=1)

feature_cols = [
    "noise_db",
    "water_pollutants_mg_per_m3",
    "air_pm25_ug_per_m3",
    "deforestation_m3",
    "agri_land_m2",
    "water_usage_m3"
]

X = df[feature_cols]
y = df["impact_label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train_scaled, y_train)

print(classification_report(y_test, clf.predict(X_test_scaled)))
cm = confusion_matrix(y_test, clf.predict(X_test_scaled))
print(cm)

joblib.dump(clf, "eia_rf_model.joblib")
joblib.dump(scaler, "eia_scaler.joblib")

# ---- Feature importance chart ----
fi = pd.Series(clf.feature_importances_, index=feature_cols).sort_values()
fi.plot(kind="barh")
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.show()


df["impact_label"].value_counts().plot(kind="bar")
plt.title("Impact Class Distribution")
plt.xlabel("Impact Class")
plt.ylabel("Count")
plt.show()

import gradio as gr
import joblib
import numpy as np

clf = joblib.load("eia_rf_model.joblib")
scaler = joblib.load("eia_scaler.joblib")

def predict(noise, water_poll, air_pm, defor, agri, water_use):
    X = np.array([[noise, water_poll, air_pm, defor, agri, water_use]])
    X_scaled = scaler.transform(X)
    pred = clf.predict(X_scaled)[0]
    return f"Predicted Impact: **{pred}**"

ui = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Noise (dB)"),
        gr.Number(label="Water Pollutants (mg/m³)"),
        gr.Number(label="Air PM2.5 (µg/m³)"),
        gr.Number(label="Deforestation (m³)"),
        gr.Number(label="Agricultural Land (m²)"),
        gr.Number(label="Water Usage (m³)")
    ],
    outputs=gr.Markdown(),
    title="Environmental Impact Assessment Classifier",
    description="Enter project parameters to classify environmental impact."
)

ui.launch()

