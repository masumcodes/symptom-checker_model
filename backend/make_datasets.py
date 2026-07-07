"""
Generates synthetic-but-medically-sensible datasets that match the schema
expected by the original notebook:

  data/symptom-checker/Training.csv
  data/symptom-checker/Testing.csv
  data/chatbot-symptom-description/symptom_Description.csv
  data/chatbot-symptom-description/Symptom_severity.csv
  data/chatbot-symptom-description/symptom_precaution.csv

Each disease is defined by a set of "core" symptoms (always present) and
"maybe" symptoms (present in some rows), so the resulting decision tree
has real signal instead of pure noise.
"""
import csv
import random
import pandas as pd

random.seed(42)

# ---------------------------------------------------------------------
# 1. Disease -> symptom profile
# ---------------------------------------------------------------------
DISEASE_PROFILES = {
    "Fungal infection": {
        "core": ["itching", "skin_rash", "nodal_skin_eruptions"],
        "maybe": ["dischromic_patches"],
    },
    "Allergy": {
        "core": ["continuous_sneezing", "shivering", "chills"],
        "maybe": ["watering_from_eyes", "skin_rash"],
    },
    "GERD": {
        "core": ["stomach_pain", "acidity", "vomiting"],
        "maybe": ["chest_pain", "cough"],
    },
    "Common Cold": {
        "core": ["continuous_sneezing", "chills", "cough", "runny_nose"],
        "maybe": ["headache", "fatigue", "high_fever"],
    },
    "Migraine": {
        "core": ["headache", "nausea", "blurred_and_distorted_vision"],
        "maybe": ["fatigue", "irritability"],
    },
    "Pneumonia": {
        "core": ["high_fever", "cough", "breathlessness", "chest_pain"],
        "maybe": ["fatigue", "rusty_sputum", "chills"],
    },
    "Typhoid": {
        "core": ["high_fever", "headache", "abdominal_pain", "fatigue"],
        "maybe": ["nausea", "vomiting", "chills"],
    },
    "Diabetes": {
        "core": ["fatigue", "excessive_hunger", "increased_appetite", "irregular_sugar_level"],
        "maybe": ["weight_loss", "blurred_and_distorted_vision"],
    },
    "Hypertension": {
        "core": ["headache", "chest_pain", "dizziness"],
        "maybe": ["fatigue", "breathlessness"],
    },
    "Arthritis": {
        "core": ["joint_pain", "muscle_weakness", "stiff_neck"],
        "maybe": ["swelling_joints", "movement_stiffness"],
    },
    "Varicose veins": {
        "core": ["swollen_legs", "prominent_veins_on_calf", "fatigue"],
        "maybe": ["cramps", "obesity"],
    },
    "(vertigo) Paroymsal  Positional Vertigo": {
        "core": ["dizziness", "loss_of_balance", "unsteadiness"],
        "maybe": ["nausea", "vomiting", "headache"],
    },
}

ALL_SYMPTOMS = sorted({s for prof in DISEASE_PROFILES.values() for s in prof["core"] + prof["maybe"]})
DISEASES = list(DISEASE_PROFILES.keys())


def make_row(disease):
    prof = DISEASE_PROFILES[disease]
    row = {s: 0 for s in ALL_SYMPTOMS}
    for s in prof["core"]:
        row[s] = 1
    for s in prof["maybe"]:
        row[s] = 1 if random.random() < 0.5 else 0
    # small chance of an unrelated noise symptom, keeps the tree honest
    for s in random.sample(ALL_SYMPTOMS, k=2):
        if random.random() < 0.05:
            row[s] = 1
    row["prognosis"] = disease
    return row


def build_dataset(rows_per_disease):
    rows = [
        make_row(disease)
        for disease in DISEASES
        for _ in range(rows_per_disease)
    ]
    df = pd.DataFrame(rows, columns=ALL_SYMPTOMS + ["prognosis"])
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


train_df = build_dataset(rows_per_disease=40)
test_df = build_dataset(rows_per_disease=5)

train_df.to_csv("data/symptom-checker/Training.csv", index=False)
test_df.to_csv("data/symptom-checker/Testing.csv", index=False)

# ---------------------------------------------------------------------
# 2. Reference tables: description / severity / precaution
# ---------------------------------------------------------------------
DESCRIPTIONS = {
    "Fungal infection": "A fungal infection, also called mycosis, is a skin disease caused by a fungus. It is often itchy and can appear as a rash.",
    "Allergy": "An allergy is an immune system reaction to a substance that is not normally harmful, causing sneezing, itching, or rashes.",
    "GERD": "Gastroesophageal reflux disease (GERD) occurs when stomach acid frequently flows back into the tube connecting the mouth and stomach.",
    "Common Cold": "The common cold is a viral infection of the nose and throat, usually causing sneezing, coughing, and a runny nose.",
    "Migraine": "A migraine is a headache disorder marked by recurrent attacks of moderate to severe throbbing pain, often with nausea and light sensitivity.",
    "Pneumonia": "Pneumonia is an infection that inflames the air sacs in one or both lungs, which may fill with fluid, causing cough and breathlessness.",
    "Typhoid": "Typhoid fever is a bacterial infection caused by Salmonella typhi, leading to prolonged high fever, weakness, and abdominal pain.",
    "Diabetes": "Diabetes is a chronic condition affecting how the body turns food into energy, marked by high blood sugar levels.",
    "Hypertension": "Hypertension, or high blood pressure, is a condition in which the force of blood against artery walls is consistently too high.",
    "Arthritis": "Arthritis is inflammation of one or more joints, causing pain, stiffness, and swelling that typically worsens with age.",
    "Varicose veins": "Varicose veins are enlarged, twisted veins usually appearing on the legs, caused by weakened vein walls and valves.",
    "(vertigo) Paroymsal  Positional Vertigo": "Benign paroxysmal positional vertigo (BPPV) is a common cause of vertigo, producing brief episodes of dizziness triggered by head movement.",
}

SEVERITY = {
    "itching": 1, "skin_rash": 3, "nodal_skin_eruptions": 4, "dischromic_patches": 3,
    "continuous_sneezing": 2, "shivering": 3, "chills": 3, "watering_from_eyes": 2,
    "stomach_pain": 5, "acidity": 3, "vomiting": 5, "chest_pain": 7, "cough": 4,
    "runny_nose": 2, "headache": 3, "fatigue": 4, "high_fever": 7,
    "nausea": 5, "blurred_and_distorted_vision": 5, "irritability": 2,
    "breathlessness": 4, "rusty_sputum": 5, "abdominal_pain": 4,
    "excessive_hunger": 4, "increased_appetite": 5, "irregular_sugar_level": 5,
    "weight_loss": 3, "dizziness": 4, "joint_pain": 3, "muscle_weakness": 2,
    "stiff_neck": 4, "swelling_joints": 5, "movement_stiffness": 5,
    "swollen_legs": 5, "prominent_veins_on_calf": 6, "cramps": 4, "obesity": 4,
    "loss_of_balance": 4, "unsteadiness": 4,
}

PRECAUTIONS = {
    "Fungal infection": ["bath twice", "use detol or neem in bathing water", "keep infected area dry", "use clean cloths"],
    "Allergy": ["apply calamine", "cover area with bandage", "", "use ice to compress itching"],
    "GERD": ["avoid fatty spicy food", "avoid lying down after eating", "maintain healthy weight", "exercise"],
    "Common Cold": ["drink vitamin c rich drinks", "take vapour", "avoid cold food", "keep fever in check"],
    "Migraine": ["meditation", "reduce stress", "use poloroid glasses in sun", "consult doctor"],
    "Pneumonia": ["consult doctor", "medication", "rest", "follow up"],
    "Typhoid": ["eat high calorie vegetables", "antiboitic therapy", "consult doctor", "medication"],
    "Diabetes": ["have balanced diet", "exercise", "consult doctor", "follow up"],
    "Hypertension": ["meditation", "salt baths", "reduce stress", "get proper sleep"],
    "Arthritis": ["exercise", "use hot and cold therapy", "try acupuncture", "massage"],
    "Varicose veins": ["lie down flat and raise the leg high", "use oinments", "use vein compression", "dont stand still for long"],
    "(vertigo) Paroymsal  Positional Vertigo": ["lie down", "avoid sudden change in body", "avoid abrupt head movment", "relax"],
}

with open("data/chatbot-symptom-description/symptom_Description.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    for disease, desc in DESCRIPTIONS.items():
        w.writerow([disease, desc])

with open("data/chatbot-symptom-description/Symptom_severity.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["Symptom", "weight"])
    for symptom, weight in SEVERITY.items():
        w.writerow([symptom, weight])

with open("data/chatbot-symptom-description/symptom_precaution.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    for disease, precs in PRECAUTIONS.items():
        w.writerow([disease] + precs)

print("Datasets created.")
print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)
print("Symptoms:", len(ALL_SYMPTOMS))
print("Diseases:", len(DISEASES))
