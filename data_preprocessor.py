import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import MultiLabelBinarizer
import pickle

print("Starting data preprocessing for the new model...")

# Load the raw, unified dataset
try:
    df = pd.read_csv("unified_disease_dataset.csv")
    print(f"✅ Initial dataset loaded with {df.shape[0]} rows.")
except FileNotFoundError:
    print("❌ Error: unified_disease_dataset.csv not found. Make sure it's in the same directory.")
    exit()

# --- 1. Column Selection and Renaming ---
# We select only the columns we need and rename 'predicted disease' for clarity
df = df[['symptoms', 'predicted disease', 'age', 'gender']].copy()
df.rename(columns={'symptoms': 'Symptoms', 'predicted disease': 'Disease'}, inplace=True)

# --- 2. Data Cleaning ---
# Drop rows ONLY if the essential 'Symptoms' or 'Disease' columns are empty
df.dropna(subset=['Symptoms', 'Disease'], inplace=True)
print(f"   - {df.shape[0]} rows remaining after dropping essential nulls.")

# This function cleans the symptom strings (e.g., "Fever, Cough" -> ['fever', 'cough'])
def clean_symptoms(symptom_string):
    if not isinstance(symptom_string, str):
        return []
    symptoms = re.split(r'[,\n]', symptom_string)
    cleaned = [s.strip().lower() for s in symptoms if s.strip()]
    return list(set(cleaned)) # Use set to remove duplicates

df['Cleaned_Symptoms'] = df['Symptoms'].apply(clean_symptoms)

# Filter out rows that might have had empty symptom strings after cleaning
df = df[df['Cleaned_Symptoms'].apply(len) > 0]
print(f"   - {df.shape[0]} rows remaining after cleaning symptom strings.")

# Handle missing age/gender by filling with median/mode to prevent data loss
df['age'].fillna(df['age'].median(), inplace=True)
df['gender'].fillna('Male', inplace=True) # Fill with the most common value

# --- 3. Feature Engineering ---
# One-Hot Encode the cleaned list of symptoms
mlb = MultiLabelBinarizer()
symptom_encoded = mlb.fit_transform(df['Cleaned_Symptoms'])
symptom_df = pd.DataFrame(symptom_encoded, columns=mlb.classes_, index=df.index)

# One-Hot Encode the 'gender' column
gender_df = pd.get_dummies(df['gender'], prefix='gender', drop_first=True)

# Combine all our features (symptoms, age, gender) into one dataframe
features_df = pd.concat([symptom_df, df['age'], gender_df], axis=1)
features_df.columns = features_df.columns.astype(str)

# --- 4. Save Processed Data ---
# Combine the final features with the target (Disease) column
final_df = pd.concat([features_df.reset_index(drop=True), df['Disease'].reset_index(drop=True)], axis=1)

# Save the clean, ready-to-use dataset
final_df.to_csv("disease_dataset_processed.csv", index=False)

# Save the 'MultiLabelBinarizer' and feature column order for our app to use later
processed_data_info = {
    'mlb': mlb,
    'feature_columns': features_df.columns.tolist()
}
with open("processed_data_info.pkl", "wb") as f:
    pickle.dump(processed_data_info, f)

print("\n🎉 Data preprocessing complete!")
print(f"   - Created 'disease_dataset_processed.csv' with {final_df.shape[0]} rows.")
print(f"   - Saved helper file 'processed_data_info.pkl'.")