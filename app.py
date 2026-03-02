from flask import Flask, render_template, request
import pandas as pd
import joblib

# Load trained model
model = joblib.load("bolt_duplicate_model.pkl")

# Load existing bolt dataset
df = pd.read_csv("Bolt_CAD_Dataset_60_Records.csv")

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        # Get user inputs
        new_bolt = {
            "Length_mm": float(request.form["length"]),
            "Diameter_mm": float(request.form["diameter"]),
            "Material": request.form["material"],
            "Weight_g": float(request.form["weight"]),
            "Tolerance_mm": float(request.form["tolerance"]),
            "Manufacturing_Process": request.form["process"]
        }

        duplicate_found = False

        # Compare with existing bolts
        for _, row in df.iterrows():
            features = pd.DataFrame([{
                "length_diff": abs(new_bolt["Length_mm"] - row["Length_mm"]),
                "diameter_diff": abs(new_bolt["Diameter_mm"] - row["Diameter_mm"]),
                "material_match": 1 if new_bolt["Material"] == row["Material"] else 0,
                "weight_diff": abs(new_bolt["Weight_g"] - row["Weight_g"]),
                "tolerance_diff": abs(new_bolt["Tolerance_mm"] - row["Tolerance_mm"]),
                "process_match": 1 if new_bolt["Manufacturing_Process"] == row["Manufacturing_Process"] else 0
            }])

            prediction = model.predict(features)

            if prediction[0] == 1:
                duplicate_found = True
                break

        if duplicate_found:
            result = "❌ Duplicate Bolt Found!"
        else:
            result = "✅ No Duplicate Found. Safe to Create."

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)