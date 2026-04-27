import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib

# ✅ Load with header, skip bad rows
data = pd.read_csv("posture_data.csv", on_bad_lines='skip')

# 🔥 Keep only expected columns (safety)
expected_cols = [
    "nose_x","nose_y",
    "l_sh_x","l_sh_y",
    "r_sh_x","r_sh_y",
    "l_hip_x","l_hip_y",
    "r_hip_x","r_hip_y",
    "shoulder_slope",
    "head_tilt",
    "body_tilt",
    "label"
]

# Keep only columns that exist
data = data[[col for col in expected_cols if col in data.columns]]

# Drop rows with missing values
data = data.dropna()

# Convert numeric columns safely
for col in data.columns[:-1]:
    data[col] = pd.to_numeric(data[col], errors='coerce')

data = data.dropna()

# Split
X = data.drop("label", axis=1)
y = data["label"].astype(str).str.capitalize()

# Model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier(n_estimators=150, max_depth=10))
])

model.fit(X, y)

joblib.dump(model, "posture_model.pkl")

print("✅ Model trained successfully!")