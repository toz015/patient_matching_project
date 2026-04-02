#!/usr/bin/env python3
"""
Generate synthetic neuro-oncology EHR encounter records.

Each patient gets 2-8 visit records with clinical notes.
Structured data (age, sex, diagnosis, meds) is embedded in NoteText.

Usage:
    python patient_record_generation.py [--n_patients 50] [--seed 42]
"""

import json
import random
import argparse
from datetime import datetime, timedelta
import os

# Diagnosis groups with weights for realistic trial filtering
GLIOMA_DIAGNOSES = [
    "low grade glioma",
    "anaplastic astrocytoma",
    "oligodendroglioma",
    "glioblastoma",
]
NON_GLIOMA_DIAGNOSES = [
    "meningioma",
    "brain metastasis",
]
# Weights: 60% glioma (15% each), 20% meningioma, 20% brain metastasis
ALL_DIAGNOSES = GLIOMA_DIAGNOSES + NON_GLIOMA_DIAGNOSES
DIAGNOSIS_WEIGHTS = [0.15, 0.15, 0.15, 0.15, 0.20, 0.20]

PROVIDER_NAMES = [
    "SMITH, JOHN M.D.",
    "LEE, SARAH M.D.",
    "PATEL, AMIT M.D.",
    "CHEN, EMILY M.D.",
    "JOHNSON, DAVID M.D.",
]

ENCOUNTER_TYPES = [
    "Office Visit",
    "Follow-up Visit",
    "Telemedicine",
    "Consultation",
]

SYMPTOMS = [
    "headache",
    "seizure",
    "mild left-sided weakness",
    "memory difficulty",
    "visual disturbance",
    "fatigue",
    "nausea",
    "balance difficulty",
]

MEDICATIONS = [
    "levetiracetam",
    "dexamethasone",
    "temozolomide",
    "ondansetron",
    "bevacizumab",
    "lacosamide",
    "none",
]

PLANS = [
    "continue surveillance MRI",
    "continue temozolomide",
    "refer to radiation oncology",
    "repeat labs in 4 weeks",
    "follow up in 8 weeks",
    "start bevacizumab",
    "adjust anticonvulsant dose",
    "refer to neurosurgery for evaluation",
]

# Extra note variations to add clinical nuance for LLM screening
EXTRA_NOTES = [
    "",
    "Patient reports seizures are well controlled on current medication.",
    "Patient reports breakthrough seizures despite current anticonvulsant therapy.",
    "KPS assessed at 80.",
    "KPS assessed at 50, declining functional status.",
    "ECOG performance status 1.",
    "ECOG performance status 3.",
    "Patient is currently enrolled in a separate immunotherapy trial.",
    "Patient is pregnant, discussed treatment options.",
    "Labs reviewed: CBC and CMP within normal limits.",
    "Labs show elevated liver enzymes, monitoring closely.",
    "MRI shows stable residual enhancing mass measuring 2.3 cm.",
    "MRI shows no measurable residual disease.",
]


def random_date(start, end):
    delta = end - start
    return start + timedelta(
        days=random.randint(0, delta.days),
        minutes=random.randint(0, 24 * 60 - 1),
    )


def make_id(digits=8):
    return int("".join(random.choices("0123456789", k=digits)))


def make_note_text(patient_id, age, sex, diagnosis, symptom, medication, plan, visit_date, provider, extra_note):
    text = (
        f"Neuro-Oncology Clinic Progress Note. "
        f"Date of Service: {visit_date.strftime('%m/%d/%Y')}. "
        f"Attending Physician: {provider}. "
        f"Patient is a synthetic {age}-year-old {sex} with history of {diagnosis}. "
        f"Chief complaint: follow-up evaluation. "
        f"Interval history notable for {symptom}. "
        f"Medication: {medication}. "
        f"Assessment: clinically stable at this visit. "
        f"Plan: {plan}. "
    )
    if extra_note:
        text += f"{extra_note} "
    text += (
        f"This is synthetic test data for development only. "
        f"Patient synthetic ID: {patient_id}."
    )
    return text


def generate_records(n_patients, seed):
    random.seed(seed)

    records = []
    start_date = datetime(2018, 1, 1)
    end_date = datetime(2025, 12, 31)

    for i in range(n_patients):
        patient_id = f"Z{2000000 + i}"
        age = random.randint(18, 85)
        sex = random.choice(["male", "female"])
        diagnosis = random.choices(ALL_DIAGNOSES, weights=DIAGNOSIS_WEIGHTS, k=1)[0]

        n_records = random.randint(2, 8)
        visit_dates = sorted(random_date(start_date, end_date) for _ in range(n_records))

        for visit_date in visit_dates:
            provider = random.choice(PROVIDER_NAMES)
            encounter_type = random.choice(ENCOUNTER_TYPES)
            symptom = random.choice(SYMPTOMS)
            medication = random.choice(MEDICATIONS)
            plan = random.choice(PLANS)
            extra_note = random.choice(EXTRA_NOTES)

            record = {
                "PatientID": patient_id,
                "PatientEncounterCSNID": make_id(digits=10),
                "EncounterEffectiveDate": visit_date.strftime("%Y-%m-%d 00:00:00"),
                "ProviderName": provider,
                "CheckinTime": visit_date.strftime("%Y-%m-%d %H:%M:%S"),
                "EncounterType": encounter_type,
                "NoteID": make_id(digits=9),
                "NoteCSNID": make_id(digits=10),
                "NoteText": make_note_text(
                    patient_id=patient_id,
                    age=age,
                    sex=sex,
                    diagnosis=diagnosis,
                    symptom=symptom,
                    medication=medication,
                    plan=plan,
                    visit_date=visit_date,
                    provider=provider,
                    extra_note=extra_note,
                ),
            }
            records.append(record)

    return records


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic neuro-oncology EHR records.")
    parser.add_argument("--n_patients", type=int, default=50, help="Number of unique patients (default: 50)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    records = generate_records(args.n_patients, args.seed)

    os.makedirs("output", exist_ok=True)
    output_path = os.path.join("output", "synthetic_records.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    n_patients = len(set(r["PatientID"] for r in records))
    print(f"Wrote {len(records)} records for {n_patients} patients to {output_path}")


if __name__ == "__main__":
    main()
