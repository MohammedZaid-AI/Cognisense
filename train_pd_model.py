# train_pd_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from joblib import dump
import os

# Load your dataset
DATA_FILE = "parkinsons_data.csv"  # replace with your CSV path
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"{DATA_FILE} not found!")

df = pd.read_csv(DATA_FILE)

# Assuming the target column is 'status'
if df['status'].isna().any():
    raise ValueError("Target column 'status' contains NaN values!")

X = df.drop(columns=['status'])
y = df['status']

# Check for NaNs in features
if X.isna().any().any():
    print("Warning: Some features contain NaN. Filling with 0.")
    X = X.fillna(0)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Save the model
MODEL_FILE = "pd_model.joblib"
dump(model, MODEL_FILE)
print(f"Model saved as {MODEL_FILE}")
