# ==============================
# 1. IMPORT
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import ast
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report, ConfusionMatrixDisplay

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


# ==============================
# 2. PATH
# ==============================
base_path = "E:/movieds"
model_dir = os.path.join(base_path, "models")
os.makedirs(model_dir, exist_ok=True)

print("Model folder ready:", model_dir)

# ==============================
# 3. LOAD DATA
# ==============================
print("\nLoading dataset...")
df = pd.read_csv(os.path.join(base_path, "movies_metadata.csv"), low_memory=False)

print("Raw shape:", df.shape)

# ==============================
# 4. SELECT COLUMN
# ==============================
print("\nSelecting columns...")
df = df[["title", "vote_average", "vote_count", "runtime", "genres"]]

# ==============================
# 5. CLEANING
# ==============================
print("\n🧹 Cleaning data...")

df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce")
df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce")
df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce")

print("Missing before:\n", df.isnull().sum())
df = df.dropna()
print("Missing after:\n", df.isnull().sum())

df = df[df["vote_count"] > 100]

print("Creating label...")
df["label"] = (df["vote_average"] >= 7).astype(int)

print("After cleaning:", df.shape)

# ==============================
# 6. FEATURE ENGINEERING
# ==============================

def get_main_genre(x):
    try:
        genres = ast.literal_eval(x)
        return genres[0]["name"]
    except:
        return "unknown"

df["main_genre"] = df["genres"].apply(get_main_genre)

df = pd.get_dummies(df, columns=["main_genre"])

# ==============================
# 7. PREPARE DATA
# ==============================

X = df.drop(["title", "genres", "label"], axis=1)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================
# 8. TRAIN MODELS
# ==============================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "Gradient Boosting": GradientBoostingClassifier()
}

results = {}
trained_models = {}

for name, model in models.items():
    print(f"\n===== Training {name} =====")
    
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
    
    f1 = f1_score(y_test, preds)
    results[name] = f1
    trained_models[name] = model
    
    print("F1-score:", f1)
    print(classification_report(y_test, preds))

    ConfusionMatrixDisplay.from_predictions(y_test, preds)
    plt.title(name)
    plt.show()

# ==============================
# 9. COMPARE
# ==============================
print("\n Comparing models...")
for name, score in results.items():
    print(f"{name}: {score}")

plt.figure()
plt.bar(results.keys(), results.values())
plt.title("Model Comparison (F1-score)")
plt.xlabel("Model")
plt.ylabel("F1-score")
plt.show()

# ==============================
# 10. SAVE BEST MODEL
# ==============================
best_model_name = max(results, key=results.get)
best_model = trained_models[best_model_name]

print("\n Best Model:", best_model_name)

joblib.dump(best_model, os.path.join(model_dir, "best_model.pkl"))
joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))

with open(os.path.join(model_dir, "model_name.txt"), "w") as f:
    f.write(best_model_name)

print("Model saved successfully!")
print(f"Path: {model_dir}")