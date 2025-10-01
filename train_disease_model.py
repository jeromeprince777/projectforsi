import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import pickle

# Load the NEW preprocessed dataset
try:
    df = pd.read_csv("disease_dataset_processed.csv")
    print("✅ Successfully loaded 'disease_dataset_processed.csv'")
except FileNotFoundError:
    print("❌ Error: 'disease_dataset_processed.csv' not found.")
    print("   -> Please run 'data_preprocessor.py' first.")
    exit()

# Features (X) are all columns except 'Disease'
X = df.drop(columns=["Disease"])
# Target (y) is the 'Disease' column
y = df["Disease"]

# Encode the disease names into numbers for the model
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Split the data for training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Define the XGBoost model with optimized parameters
model = xgb.XGBClassifier(
    objective="multi:softprob",
    eval_metric="mlogloss",
    use_label_encoder=False, # Suppress deprecation warning
    random_state=42
)

# Train the model on your data
print("⏳ Training the new, more intelligent model...")
model.fit(X_train, y_train)

# Check the model's accuracy on the test data
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"🎯 Model training complete! Accuracy: {accuracy*100:.2f}%")

# Save the trained model and the label encoder to a single file
# This is the file our app will load.
with open("disease_predictor_v2.pkl", "wb") as f:
    pickle.dump((model, label_encoder), f)

print("✅ Model saved to 'disease_predictor_v2.pkl'. You are ready to launch the app!")