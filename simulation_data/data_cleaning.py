#!/usr/bin/env python3
"""
Data Cleaning & Consolidation (Step 1).

Parses structured fields from unstructured NoteText and consolidates
multiple encounter records into one profile per unique patient.

Input:  output/synthetic_records.json
Output: output/cleaned_patients.json
"""

import json
import re
import argparse
import os
from collections import Counter


def parse_note(note_text):
    """Extract structured fields from a single NoteText string."""
    fields = {}

    # Age: "54-year-old"
    m = re.search(r"(\d+)-year-old", note_text)
    fields["age"] = int(m.group(1)) if m else None

    # Sex: "year-old male/female"
    m = re.search(r"year-old (male|female)", note_text)
    fields["sex"] = m.group(1) if m else None

    # Diagnosis: "history of <diagnosis>."
    m = re.search(r"history of (.+?)\.", note_text)
    fields["diagnosis"] = m.group(1).strip() if m else None

    # Medication: "Medication: <med>."
    m = re.search(r"Medication: (.+?)\.", note_text)
    fields["medication"] = m.group(1).strip() if m else None

    # Symptom: "notable for <symptom>."
    m = re.search(r"notable for (.+?)\.", note_text)
    fields["symptom"] = m.group(1).strip() if m else None

    # Plan: "Plan: <plan>."
    m = re.search(r"Plan: (.+?)\.", note_text)
    fields["plan"] = m.group(1).strip() if m else None

    return fields


def consolidate_patients(records):
    """Group records by PatientID and merge into one profile per patient."""
    # Group by PatientID
    patient_records = {}
    for record in records:
        pid = record["PatientID"]
        if pid not in patient_records:
            patient_records[pid] = []
        patient_records[pid].append(record)

    patients = []
    for pid, recs in patient_records.items():
        # Sort by encounter date
        recs.sort(key=lambda r: r["EncounterEffectiveDate"])

        # Parse all notes
        parsed = [parse_note(r["NoteText"]) for r in recs]

        # Age: from most recent encounter
        ages = [p["age"] for p in parsed if p["age"] is not None]
        age = ages[-1] if ages else None

        # Sex: take any (should be consistent)
        sexes = [p["sex"] for p in parsed if p["sex"] is not None]
        sex = sexes[0] if sexes else None

        # Diagnosis: most frequent across encounters
        diagnoses = [p["diagnosis"] for p in parsed if p["diagnosis"] is not None]
        if diagnoses:
            diagnosis_counts = Counter(diagnoses)
            primary_diagnosis = diagnosis_counts.most_common(1)[0][0]
        else:
            primary_diagnosis = None

        # Medications: union (exclude "none")
        meds = set()
        for p in parsed:
            if p["medication"] and p["medication"].lower() != "none":
                meds.add(p["medication"])
        all_medications = sorted(meds)

        # Symptoms: union
        symptoms = set()
        for p in parsed:
            if p["symptom"]:
                symptoms.add(p["symptom"])
        all_symptoms = sorted(symptoms)

        # Plans: union
        plans = set()
        for p in parsed:
            if p["plan"]:
                plans.add(p["plan"])
        all_plans = sorted(plans)

        # Combined notes: chronological concatenation
        combined_notes = "\n\n".join(r["NoteText"] for r in recs)

        # Visit dates
        dates = [r["EncounterEffectiveDate"].split(" ")[0] for r in recs]

        patient = {
            "patient_id": pid,
            "age": age,
            "sex": sex,
            "primary_diagnosis": primary_diagnosis,
            "all_medications": all_medications,
            "all_symptoms": all_symptoms,
            "all_plans": all_plans,
            "visit_count": len(recs),
            "first_visit": dates[0],
            "last_visit": dates[-1],
            "combined_notes": combined_notes,
        }
        patients.append(patient)

    # Sort by patient_id for deterministic output
    patients.sort(key=lambda p: p["patient_id"])
    return patients


def main():
    parser = argparse.ArgumentParser(description="Clean and consolidate EHR records.")
    parser.add_argument("--input", default=os.path.join("output", "synthetic_records.json"),
                        help="Input records JSON (default: output/synthetic_records.json)")
    parser.add_argument("--output", default=os.path.join("output", "cleaned_patients.json"),
                        help="Output cleaned patients JSON (default: output/cleaned_patients.json)")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        records = json.load(f)

    patients = consolidate_patients(records)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(patients, f, indent=2, ensure_ascii=False)

    print(f"Consolidated {len(records)} records into {len(patients)} patient profiles")
    print(f"Output: {args.output}")

    # Quick summary
    diag_counts = Counter(p["primary_diagnosis"] for p in patients)
    print("\nDiagnosis distribution:")
    for diag, count in diag_counts.most_common():
        print(f"  {diag}: {count}")


if __name__ == "__main__":
    main()
