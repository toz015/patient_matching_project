#!/usr/bin/env python3
"""
Generate synthetic cancer patient data for matching demos.

Creates:
- patients.json      (list of historical patients)
- new_patient.json   (a single new patient)

Usage:
  python gen_patient_data.py --n 20 --seed 42 --out patients.json --new new_patient.json
"""

import json
import random
import argparse
from datetime import datetime
from typing import List, Dict, Any

CANCER_TYPES = [
    "lung adenocarcinoma", "breast cancer", "colorectal cancer",
    "pancreatic cancer", "melanoma"
]
STAGES = ["I", "IIA", "IIB", "IIIA", "IIIB", "IV"]
MUTATIONS = ["EGFR", "KRAS", "ALK", "BRAF", "TP53", "PIK3CA", "HER2", "NRAS"]
TREATMENTS = ["osimertinib", "chemotherapy", "immunotherapy", "radiation", "targeted therapy"]
RESPONSES = ["complete response", "partial response", "stable disease", "progressive disease"]
SMOKING = ["non-smoker", "former smoker", "current smoker"]
SITES = ["lung", "liver", "bone", "brain", "lymph nodes", "adrenal gland", "pleura"]

def rand_year(a=2014, b=datetime.now().year) -> int:
    return random.randint(a, b)

def random_mutations() -> List[str]:
    k = random.choice([0, 1, 1, 2])  # skew toward 0–1 mutations
    return random.sample(MUTATIONS, k=k)

def random_sites() -> List[str]:
    k = random.choice([0, 1, 1, 2])  # none or a few
    return random.sample(SITES, k=k)

def random_treatments() -> List[Dict[str, Any]]:
    n = random.choice([1, 1, 2, 3])  # 1–3 prior lines
    lines = []
    start_year = rand_year()
    for i in range(n):
        tx = random.choice(TREATMENTS)
        resp = random.choice(RESPONSES)
        year = min(start_year + i, datetime.now().year)
        lines.append({
            "line": i + 1,
            "regimen": tx,
            "start_year": year,
            "best_response": resp,
        })
    return lines

def random_history_text(pt: Dict[str, Any]) -> str:
    mut = ", ".join(pt["mutations"]) if pt["mutations"] else "no actionable mutations"
    mets = ", ".join(pt["metastatic_sites"]) if pt["metastatic_sites"] else "no metastasis on imaging"
    last_tx = pt["prior_treatments"][-1]["regimen"] if pt["prior_treatments"] else "no systemic therapy"
    last_resp = pt["prior_treatments"][-1]["best_response"] if pt["prior_treatments"] else "N/A"
    return (
        f"Diagnosed in {pt['diagnosis_year']} with {pt['cancer_type']} (stage {pt['stage']}). "
        f"Molecular profile: {mut}. Metastatic involvement: {mets}. "
        f"Recent therapy: {last_tx} with {last_resp}. ECOG {pt['ecog']}. "
        f"Smoking status: {pt['smoking_status']}. Family history: {pt['family_history']}."
    )

def make_patient(pid: int) -> Dict[str, Any]:
    age = random.randint(40, 85)
    sex = random.choice(["male", "female"])
    cancer = random.choice(CANCER_TYPES)
    stage = random.choice(STAGES)
    dx_year = rand_year()
    muts = random_mutations()
    mets = random_sites()
    prior = random_treatments()
    ecog = random.choice([0, 0, 1, 1, 2])  # skew toward 0–1
    bmi = round(random.uniform(18.0, 32.0), 1)
    smoking = random.choice(SMOKING)
    famhx = random.choice(["none", "lung cancer", "breast cancer", "colorectal cancer", "unspecified"])

    pt = {
        "patient_id": f"P{pid:04d}",
        "age": age,
        "sex": sex,
        "cancer_type": cancer,
        "stage": stage,
        "diagnosis_year": dx_year,
        "mutations": muts,
        "metastatic_sites": mets,
        "prior_treatments": prior,
        "ecog": ecog,  # performance status 0–5
        "bmi": bmi,
        "smoking_status": smoking,
        "family_history": famhx,
        # Free-text fields you can embed later
        "history": "",   # filled after we compose text
        "notes": random.choice([
            "No major comorbidities.",
            "Hypertension controlled with medication.",
            "Type 2 diabetes; HbA1c around 7.2.",
            "Prior VTE on anticoagulation.",
            "Allergic to penicillin."
        ])
    }
    pt["history"] = random_history_text(pt)
    return pt

def make_new_patient() -> Dict[str, Any]:
    # A lung adeno + EGFR example to make matching interesting
    pt = {
        "patient_id": "NEW001",
        "age": 66,
        "sex": "male",
        "cancer_type": "lung adenocarcinoma",
        "stage": "IIIA",
        "diagnosis_year": datetime.now().year - 1,
        "mutations": ["EGFR"],
        "metastatic_sites": ["lymph nodes"],
        "prior_treatments": [
            {"line": 1, "regimen": "osimertinib", "start_year": datetime.now().year - 1, "best_response": "partial response"}
        ],
        "ecog": 1,
        "bmi": 24.3,
        "smoking_status": "non-smoker",
        "family_history": "lung cancer",
        "notes": "No significant comorbidities; mild rash on TKI.",
    }
    pt["history"] = random_history_text(pt)
    return pt

def main():
    ap = argparse.ArgumentParser(description="Generate synthetic oncology patient data.")
    ap.add_argument("--n", type=int, default=20, help="Number of historical patients to generate (default: 20)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    ap.add_argument("--out", type=str, default="patients.json", help="Output JSON for historical patients")
    ap.add_argument("--new", type=str, default="new_patient.json", help="Output JSON for the new patient")
    args = ap.parse_args()

    random.seed(args.seed)

    patients = [make_patient(i) for i in range(args.n)]
    new_pt = make_new_patient()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(patients, f, ensure_ascii=False, indent=2)

    with open(args.new, "w", encoding="utf-8") as f:
        json.dump(new_pt, f, ensure_ascii=False, indent=2)

    print(f"✅ Wrote {args.n} historical patients to {args.out}")
    print(f"✅ Wrote new patient to {args.new}")

if __name__ == "__main__":
    main()
