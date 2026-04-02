import json
import random
from datetime import datetime, timedelta

random.seed(42)

N_PATIENTS = 200
MIN_RECORDS_PER_PATIENT = 2
MAX_RECORDS_PER_PATIENT = 8
OUTPUT_FILE = "synthetic_NeuroOncNotes.json"

provider_names = [
    "SMITH, JOHN M.D.",
    "LEE, SARAH M.D.",
    "PATEL, AMIT M.D.",
    "CHEN, EMILY M.D.",
    "JOHNSON, DAVID M.D."
]

encounter_types = [
    "Office Visit",
    "Follow-up Visit",
    "Telemedicine",
    "Consultation"
]

diagnoses = [
    "low grade glioma",
    "anaplastic astrocytoma",
    "oligodendroglioma",
    "meningioma",
    "brain metastasis"
]

symptoms = [
    "headache",
    "seizure",
    "mild left-sided weakness",
    "memory difficulty",
    "visual disturbance",
    "fatigue"
]

plans = [
    "continue surveillance MRI",
    "continue temozolomide",
    "refer to radiation oncology",
    "repeat labs in 4 weeks",
    "follow up in 8 weeks"
]

medications = [
    "levetiracetam",
    "dexamethasone",
    "temozolomide",
    "ondansetron",
    "none"
]

def random_date(start, end):
    delta = end - start
    return start + timedelta(days=random.randint(0, delta.days),
                             minutes=random.randint(0, 24*60-1))

def make_id(prefix="", digits=8):
    return prefix + "".join(random.choices("0123456789", k=digits))

def make_note_text(patient_id, age, sex, diagnosis, symptom, medication, plan, visit_date, provider):
    return (
        f"Neuro-Oncology Clinic Progress Note. "
        f"Date of Service: {visit_date.strftime('%m/%d/%Y')}. "
        f"Attending Physician: {provider}. "
        f"Patient is a synthetic {age}-year-old {sex} with history of {diagnosis}. "
        f"Chief complaint: follow-up evaluation. "
        f"Interval history notable for {symptom}. "
        f"Medication: {medication}. "
        f"Assessment: clinically stable at this visit. "
        f"Plan: {plan}. "
        f"This is synthetic test data for development only. "
        f"Patient synthetic ID: {patient_id}."
    )

records = []
start_date = datetime(2018, 1, 1)
end_date = datetime(2025, 12, 31)

for i in range(N_PATIENTS):
    patient_id = f"Z{2000000 + i}"
    age = random.randint(18, 85)
    sex = random.choice(["male", "female"])
    diagnosis = random.choice(diagnoses)

    n_records = random.randint(MIN_RECORDS_PER_PATIENT, MAX_RECORDS_PER_PATIENT)
    visit_dates = sorted(random_date(start_date, end_date) for _ in range(n_records))

    for visit_date in visit_dates:
        provider = random.choice(provider_names)
        encounter_type = random.choice(encounter_types)
        symptom = random.choice(symptoms)
        medication = random.choice(medications)
        plan = random.choice(plans)

        record = {
            "PatientID": patient_id,
            "PatientEncounterCSNID": int(make_id(digits=10)),
            "EncounterEffectiveDate": visit_date.strftime("%Y-%m-%d 00:00:00"),
            "ProviderName": provider,
            "CheckinTime": visit_date.strftime("%Y-%m-%d %H:%M:%S"),
            "EncounterType": encounter_type,
            "NoteID": int(make_id(digits=9)),
            "NoteCSNID": int(make_id(digits=10)),
            "NoteText": make_note_text(
                patient_id=patient_id,
                age=age,
                sex=sex,
                diagnosis=diagnosis,
                symptom=symptom,
                medication=medication,
                plan=plan,
                visit_date=visit_date,
                provider=provider
            )
        }
        records.append(record)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(records, f, indent=2)

print(f"Wrote {len(records)} synthetic records to {OUTPUT_FILE}")
print(f"Unique patients: {N_PATIENTS}")