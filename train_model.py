import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

# Load dataset
df = pd.read_csv("Bolt_CAD_Dataset_60_Records.csv")

pairs = []

for i in range(len(df)):
    for j in range(i+1, len(df)):
        row1 = df.iloc[i]
        row2 = df.iloc[j]
        
        length_diff = abs(row1["Length_mm"] - row2["Length_mm"])
        diameter_diff = abs(row1["Diameter_mm"] - row2["Diameter_mm"])
        material_match = 1 if row1["Material"] == row2["Material"] else 0
        weight_diff = abs(row1["Weight_g"] - row2["Weight_g"])
        tolerance_diff = abs(row1["Tolerance_mm"] - row2["Tolerance_mm"])
        process_match = 1 if row1["Manufacturing_Process"] == row2["Manufacturing_Process"] else 0
        
        label = 1 if (
            length_diff == 0 and
            diameter_diff == 0 and
            material_match == 1
        ) else 0
        
        pairs.append([
            length_diff,
            diameter_diff,
            material_match,
            weight_diff,
            tolerance_diff,
            process_match,
            label
        ])

pair_df = pd.DataFrame(pairs, columns=[
    "length_diff",
    "diameter_diff",
    "material_match",
    "weight_diff",
    "tolerance_diff",
    "process_match",
    "label"
])

X = pair_df.drop("label", axis=1)
y = pair_df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Model Evaluation:")
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "bolt_duplicate_model.pkl")

print("Model saved successfully!")