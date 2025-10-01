import pickle
import numpy as np
import pandas as pd
import re

# Load trained model + label encoder
with open("disease_predictor.pkl", "rb") as f:
    model, label_encoder = pickle.load(f)

# Load the dataset again to get symptom columns
df = pd.read_csv("disease_dataset_clean.csv")
symptom_columns = [col for col in df.columns if col != "disease"]

# Define serious diseases
serious_diseases = [
    "Cancer", "Heart Attack", "Stroke", "Diabetes",
    "Hypertension", "Tuberculosis", "Pneumonia"
]

# Symptom mapping dictionary for common phrases & synonyms
symptom_map = {
    "very tired": "fatigue",
    "tired": "fatigue",
    "fatigued": "fatigue",
    "headache": "headache",
    "pain in body": "body_pain",
    "body pain": "body_pain",
    "throat pain": "sore_throat",
    "runny nose": "runny_nose",
    "shortness of breath": "shortness_of_breath",
    "breathlessness": "shortness_of_breath",
    "chest pain": "chest_pain",
    "nausea": "nausea",
    "vomiting": "vomiting",
    "diarrhea": "diarrhea",
    "loss of appetite": "loss_of_appetite",
    "dizzy": "dizziness",
    "dizziness": "dizziness",
    "rash": "rash",
    "chills": "chills",
    "sweating": "sweating",
    "joint pain": "joint_pain",
    "muscle pain": "muscle_pain",
    "abdominal pain": "abdominal_pain",
    "confusion": "confusion",
    "weakness": "weakness",
    "frequent urination": "frequent_urination",
    "weight loss": "weight_loss",
    "sensitivity to light": "sensitivity_to_light",
    "pain": "pain",
    "thirst": "thirst",
    "blurred vision": "blurred_vision",
    "vision problems": "vision_problems"
}

def normalize_symptoms(user_input):
    user_input = user_input.lower()
    symptoms_found = []
    # Find mapped symptoms by checking for phrases in input
    for phrase in symptom_map:
        if phrase in user_input:
            # Avoid duplicates
            if symptom_map[phrase] not in symptoms_found:
                symptoms_found.append(symptom_map[phrase])
    # Also search for exact symptom words (with underscore replaced by space)
    for symptom in symptom_columns:
        pattern = r"\b" + re.escape(symptom.replace("_", " ")) + r"\b"
        if re.search(pattern, user_input):
            if symptom not in symptoms_found:
                symptoms_found.append(symptom)
    return symptoms_found

# Function to predict diseases
def predict_disease(symptoms):
    # Create input vector
    input_vector = np.zeros(len(symptom_columns))
    for symptom in symptoms:
        symptom = symptom.strip().lower()
        for i, col in enumerate(symptom_columns):
            if col.lower() == symptom:
                input_vector[i] = 1
    # Predict probabilities
    probs = model.predict_proba([input_vector])[0]
    top_indices = probs.argsort()[-3:][::-1]  # top 3
    top_diseases = [(label_encoder.inverse_transform([i])[0], probs[i]) for i in top_indices]
    return top_diseases

# Health tips
def get_health_tip(disease):
    tips = {
        "Common Cold": "Drink warm fluids, rest, and avoid cold environments.",
        "Flu": "Stay hydrated, take rest, and consult doctor if severe.",
        "Fever": "Stay hydrated, rest, and monitor your temperature.",
        "Migraine": "Reduce stress, avoid bright lights, and stay hydrated.",
        "Diabetes": "Maintain a balanced diet, exercise, and monitor sugar.",
        "Hypertension": "Reduce salt, exercise, and monitor blood pressure.",
        "Heart Attack": "⚠️ Seek emergency medical help immediately.",
        "Stroke": "⚠️ Call emergency services immediately.",
        "Cancer": "Consult an oncologist immediately for proper treatment.",
        "Asthma": "Use prescribed inhalers and avoid triggers.",
        "Malaria": "Seek medical care, take prescribed antimalarials.",
        "Dengue": "Drink fluids, rest, and avoid aspirin/ibuprofen.",
        "Stomach Infection": "Stay hydrated, eat light foods, and take rest.",
        "Covid-19": "Isolate, wear a mask, and consult a doctor if severe."
    }
    return tips.get(disease, "Please consult a doctor for proper guidance.")

# Chatbot loop
if __name__ == "__main__":
    print("💬 Aarogya Sahayak Chatbot")
    print("Type 'exit' to quit.\n")
    while True:
        user_input = input("👉 Please enter your symptoms or description: ")
        if user_input.lower() in ["exit", "quit"]:
            print("👋 Take care! Stay healthy.")
            break
        symptoms = normalize_symptoms(user_input)
        if not symptoms:
            print("⚠️ Couldn't understand symptoms clearly. Please rephrase or specify symptoms.")
            continue
        predictions = predict_disease(symptoms)
        print("\n🔮 Top Possible Diseases:")
        for disease, prob in predictions:
            print(f" - {disease} ({prob*100:.2f}%)")
        top_disease = predictions[0][0]
        print(f"\n💡 Health Tip for {top_disease}: {get_health_tip(top_disease)}")
        if top_disease in serious_diseases:
            print("⚠️ This seems serious. Please consult a doctor immediately.\n")
        else:
            print("✅ This looks manageable at home, but see a doctor if it persists.\n")
