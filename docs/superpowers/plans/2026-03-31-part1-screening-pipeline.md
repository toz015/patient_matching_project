# Part I: Historical Patient Screening Pipeline — Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a pipeline that generates simulated neuro-oncology EHR data, cleans/consolidates it, filters patients by structured rules, then screens survivors with LLM-based Reverse TrialGPT — producing auditable rationales at every stage.

**Architecture:** Four sequential scripts (generate → clean → filter → LLM screen) orchestrated by a runner. Each step reads JSON from `output/` and writes JSON to `output/`. The LLM screening step reuses the prompt templates and scoring logic from `Demo/patient_matching.ipynb`. The LLM client supports both OpenAI and Azure OpenAI.

**Tech Stack:** Python 3.9+, `openai>=1.0.0`, stdlib only (no NLTK, no torch, no ML deps)

**Spec:** `docs/superpowers/specs/2026-03-31-part1-historical-patient-screening-pipeline-design.md`

---

### Task 1: Trial Criteria File (`trial_criteria.json`)

**Files:**
- Create: `simulation_data/trial_criteria.json`

- [ ] **Step 1: Create trial_criteria.json**

```json
{
  "trial_id": "SIM-GLIOMA-001",
  "title": "A Simulated Phase II Trial of Adjuvant Temozolomide in Recurrent Glioma",
  "disease": "Recurrent Glioma",
  "brief_summary": "This simulated clinical trial evaluates the efficacy of continued adjuvant temozolomide in patients with recurrent glioma (WHO grade II-IV) who have previously received temozolomide-based chemotherapy.",
  "diseases_list": ["recurrent glioma", "anaplastic astrocytoma", "glioblastoma", "oligodendroglioma", "low grade glioma"],
  "drugs_list": ["temozolomide"],
  "structured_rules": {
    "inclusion": [
      {"rule_id": "age_range", "field": "age", "operator": "between", "values": [18, 70], "description": "Age 18-70 years"},
      {"rule_id": "glioma_diagnosis", "field": "primary_diagnosis", "operator": "contains_any", "values": ["low grade glioma", "anaplastic astrocytoma", "oligodendroglioma", "glioblastoma"], "description": "Histologically confirmed glioma (WHO grade II-IV)"},
      {"rule_id": "prior_temozolomide", "field": "all_medications", "operator": "contains_any", "values": ["temozolomide"], "description": "Prior temozolomide treatment"}
    ],
    "exclusion": [
      {"rule_id": "brain_metastasis", "field": "primary_diagnosis", "operator": "contains_any", "values": ["brain metastasis", "metastasis"], "description": "Brain metastasis from systemic cancer"},
      {"rule_id": "meningioma", "field": "primary_diagnosis", "operator": "contains_any", "values": ["meningioma"], "description": "Meningioma diagnosis (not a glioma)"}
    ]
  },
  "llm_criteria": {
    "inclusion": [
      "Measurable or evaluable disease on most recent imaging",
      "Adequate organ function as evidenced by clinical notes",
      "Karnofsky Performance Status (KPS) >= 60 or ECOG 0-2"
    ],
    "exclusion": [
      "Uncontrolled seizures despite adequate anticonvulsant therapy",
      "Prior treatment with bevacizumab",
      "Pregnant or nursing",
      "Concurrent enrollment in another therapeutic clinical trial"
    ]
  },
  "inclusion_criteria": "Age 18-70 years\n\nHistologically confirmed glioma (WHO grade II-IV)\n\nPrior temozolomide treatment\n\nMeasurable or evaluable disease on most recent imaging\n\nAdequate organ function as evidenced by clinical notes\n\nKarnofsky Performance Status (KPS) >= 60 or ECOG 0-2",
  "exclusion_criteria": "Brain metastasis from systemic cancer\n\nMeningioma diagnosis\n\nUncontrolled seizures despite adequate anticonvulsant therapy\n\nPrior treatment with bevacizumab\n\nPregnant or nursing\n\nConcurrent enrollment in another therapeutic clinical trial"
}
```

Note: `inclusion_criteria` and `exclusion_criteria` are free-text versions of the same criteria, used by the LLM prompt's `print_trial()` / `parse_criteria()` functions. `structured_rules` are consumed by Step 2. `llm_criteria` lists the criteria only evaluable by the LLM.

- [ ] **Step 2: Commit**

```bash
git add simulation_data/trial_criteria.json
git commit -m "feat: add simulated glioma trial criteria definition"
```

---

### Task 2: Data Generation (`patient_record_generation.py`)

**Files:**
- Create: `simulation_data/patient_record_generation.py`
- Reference: `Demo/simulation_data/patient_record_generation.py` (read for format)

- [ ] **Step 1: Write patient_record_generation.py**

This script generates raw EHR encounter records. Adapted from the reference with these changes:
- Adds "glioblastoma" to diagnoses
- Uses weighted random selection for diagnosis distribution (~60% glioma, ~20% meningioma, ~20% brain metastasis)
- Configurable patient count (default 50) and seed via CLI args
- Outputs to `output/synthetic_records.json`

```python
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
```

- [ ] **Step 2: Run it and verify output**

```bash
cd /Users/wanghd/Desktop/Research/Li/Patient_Matching/simulation_data
python patient_record_generation.py --n_patients 50 --seed 42
```

Expected: `Wrote ~250 records for 50 patients to output/synthetic_records.json`

Verify: check a few records have the expected fields and NoteText format:
```bash
python -c "import json; d=json.load(open('output/synthetic_records.json')); print(len(d)); print(json.dumps(d[0], indent=2))"
```

- [ ] **Step 3: Commit**

```bash
git add simulation_data/patient_record_generation.py
git commit -m "feat: add synthetic neuro-oncology EHR record generator"
```

---

### Task 3: Data Cleaning & Consolidation (`data_cleaning.py`)

**Files:**
- Create: `simulation_data/data_cleaning.py`

- [ ] **Step 1: Write data_cleaning.py**

Parses structured fields from NoteText via regex, groups by PatientID, consolidates into one profile per patient.

```python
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
```

- [ ] **Step 2: Run and verify**

```bash
cd /Users/wanghd/Desktop/Research/Li/Patient_Matching/simulation_data
python data_cleaning.py
```

Expected: `Consolidated ~250 records into 50 patient profiles`

Verify a cleaned patient has expected fields:
```bash
python -c "import json; d=json.load(open('output/cleaned_patients.json')); print(json.dumps(d[0], indent=2)[:500])"
```

Check that `age`, `sex`, `primary_diagnosis`, `all_medications` are populated and `combined_notes` contains multiple notes.

- [ ] **Step 3: Commit**

```bash
git add simulation_data/data_cleaning.py
git commit -m "feat: add data cleaning and patient consolidation (Step 1)"
```

---

### Task 4: Rule-Based Structured Filtering (`structured_filter.py`)

**Files:**
- Create: `simulation_data/structured_filter.py`

- [ ] **Step 1: Write structured_filter.py**

Applies structured rules from `trial_criteria.json` to each cleaned patient. Produces audit trail with per-rule pass/fail reasons.

```python
#!/usr/bin/env python3
"""
Rule-Based Structured Filtering (Step 2).

Applies structured inclusion/exclusion rules from trial_criteria.json
to cleaned patient profiles. Produces filtered candidates and audit report.

Input:  output/cleaned_patients.json + trial_criteria.json
Output: output/filtered_candidates.json + output/filtering_report.json
"""

import json
import argparse
import os


def evaluate_rule(patient, rule):
    """
    Evaluate a single structured rule against a patient.
    Returns (status, reason) where status is "PASS" or "FAIL".
    """
    field = rule["field"]
    operator = rule["operator"]
    values = rule["values"]
    patient_value = patient.get(field)

    if patient_value is None:
        return "FAIL", f"Field '{field}' is missing from patient record"

    if operator == "between":
        low, high = values
        if low <= patient_value <= high:
            return "PASS", f"{field.replace('_', ' ').title()} {patient_value} is within [{low}, {high}]"
        else:
            return "FAIL", f"{field.replace('_', ' ').title()} {patient_value} is outside [{low}, {high}]"

    elif operator == "contains_any":
        # For list fields (e.g., all_medications): check if any value appears in any list item
        if isinstance(patient_value, list):
            for val in values:
                for item in patient_value:
                    if val.lower() in item.lower():
                        return "PASS", f"'{val}' found in {field}: '{item}'"
            return "FAIL", f"None of {values} found in {field}: {patient_value}"

        # For string fields (e.g., primary_diagnosis): check if any value is a substring
        elif isinstance(patient_value, str):
            for val in values:
                if val.lower() in patient_value.lower():
                    return "PASS", f"'{val}' matches {field}: '{patient_value}'"
            return "FAIL", f"'{patient_value}' does not match any of {values}"

    return "FAIL", f"Unknown operator: {operator}"


def filter_patients(patients, trial_criteria):
    """
    Apply structured rules to all patients.
    Returns (candidates, report) where:
      - candidates: list of patients who passed all rules
      - report: list of audit entries for all patients
    """
    inclusion_rules = trial_criteria["structured_rules"]["inclusion"]
    exclusion_rules = trial_criteria["structured_rules"]["exclusion"]

    candidates = []
    report = []

    for patient in patients:
        rule_results = []
        excluded_by = []

        # Check inclusion rules — must pass all
        for rule in inclusion_rules:
            status, reason = evaluate_rule(patient, rule)
            rule_results.append({
                "rule": rule["rule_id"],
                "type": "inclusion",
                "status": status,
                "reason": reason,
                "description": rule["description"],
            })
            if status == "FAIL":
                excluded_by.append(rule["rule_id"])

        # Check exclusion rules — must not match any
        for rule in exclusion_rules:
            status, reason = evaluate_rule(patient, rule)
            # For exclusion: PASS means the patient matches the exclusion criterion (bad)
            # We flip the semantics: if the patient matches an exclusion, they fail
            if status == "PASS":
                rule_results.append({
                    "rule": rule["rule_id"],
                    "type": "exclusion",
                    "status": "FAIL",
                    "reason": f"EXCLUDED: {reason}",
                    "description": rule["description"],
                })
                excluded_by.append(rule["rule_id"])
            else:
                rule_results.append({
                    "rule": rule["rule_id"],
                    "type": "exclusion",
                    "status": "PASS",
                    "reason": f"Not excluded: {reason}",
                    "description": rule["description"],
                })

        passed = len(excluded_by) == 0
        entry = {
            "patient_id": patient["patient_id"],
            "passed": passed,
            "rule_results": rule_results,
            "excluded_by": excluded_by,
        }
        report.append(entry)

        if passed:
            # Add rule_results to the patient record for downstream use
            candidate = dict(patient)
            candidate["rule_results"] = rule_results
            candidates.append(candidate)

    return candidates, report


def main():
    parser = argparse.ArgumentParser(description="Rule-based structured filtering (Step 2).")
    parser.add_argument("--input", default=os.path.join("output", "cleaned_patients.json"))
    parser.add_argument("--criteria", default="trial_criteria.json")
    parser.add_argument("--output", default=os.path.join("output", "filtered_candidates.json"))
    parser.add_argument("--report", default=os.path.join("output", "filtering_report.json"))
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        patients = json.load(f)

    with open(args.criteria, "r", encoding="utf-8") as f:
        trial_criteria = json.load(f)

    candidates, report = filter_patients(patients, trial_criteria)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(candidates, f, indent=2, ensure_ascii=False)

    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    n_passed = len(candidates)
    n_total = len(patients)
    n_excluded = n_total - n_passed
    print(f"Structured filter: {n_total} -> {n_passed} candidates ({n_excluded} excluded)")
    print(f"Candidates: {args.output}")
    print(f"Full report: {args.report}")

    # Exclusion reasons summary
    from collections import Counter
    reasons = Counter()
    for entry in report:
        for rule_id in entry["excluded_by"]:
            reasons[rule_id] += 1
    if reasons:
        print("\nExclusion reasons:")
        for rule_id, count in reasons.most_common():
            print(f"  {rule_id}: {count} patients")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run and verify**

```bash
cd /Users/wanghd/Desktop/Research/Li/Patient_Matching/simulation_data
python structured_filter.py
```

Expected: `Structured filter: 50 -> ~20-30 candidates (~20-30 excluded)`. Meningioma and brain metastasis patients (~20) should be excluded. Some glioma patients may be excluded for age or missing temozolomide.

Verify the report shows per-patient audit:
```bash
python -c "import json; d=json.load(open('output/filtering_report.json')); print(json.dumps(d[0], indent=2))"
```

Check that excluded patients have clear `excluded_by` reasons.

- [ ] **Step 3: Commit**

```bash
git add simulation_data/structured_filter.py
git commit -m "feat: add rule-based structured filtering with audit trail (Step 2)"
```

---

### Task 5: Reverse TrialGPT Screening (`reverse_trialgpt.py`)

**Files:**
- Create: `simulation_data/reverse_trialgpt.py`
- Reference: `Demo/patient_matching.ipynb` (prompt templates and scoring logic)

- [ ] **Step 1: Write reverse_trialgpt.py**

LLM-based criterion-by-criterion screening. Reuses the prompt templates from `Demo/patient_matching.ipynb` but adapted for the pipeline (no NLTK, supports Azure OpenAI, has retry/checkpoint logic).

```python
#!/usr/bin/env python3
"""
Reverse TrialGPT Screening (Step 3).

LLM-based criterion-by-criterion evaluation of candidate patients
against the full trial protocol. Produces scored, ranked patients
with per-criterion rationales.

Input:  output/filtered_candidates.json + trial_criteria.json
Output: output/screening_results.json

Supports both OpenAI and Azure OpenAI:
  - OpenAI: set OPENAI_API_KEY
  - Azure: set AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_API_KEY

Usage:
    python reverse_trialgpt.py [--model gpt-4o]
"""

import json
import argparse
import os
import sys
import time


def get_llm_client(model):
    """Create OpenAI or AzureOpenAI client based on env vars."""
    azure_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
    if azure_endpoint:
        from openai import AzureOpenAI
        api_key = os.environ.get("AZURE_OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY"))
        client = AzureOpenAI(
            azure_endpoint=azure_endpoint,
            api_key=api_key,
            api_version="2024-02-15-preview",
        )
        print(f"Using Azure OpenAI: {azure_endpoint}")
    else:
        from openai import OpenAI
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        print("Using OpenAI API")
    return client


def parse_criteria(criteria_text):
    """Parse free-text criteria into numbered list (from TrialGPT)."""
    output = ""
    criteria = criteria_text.split("\n\n")
    idx = 0
    for criterion in criteria:
        criterion = criterion.strip()
        if "inclusion criteria" in criterion.lower() or "exclusion criteria" in criterion.lower():
            continue
        if len(criterion) < 5:
            continue
        output += f"{idx}. {criterion}\n"
        idx += 1
    return output


def format_trial_for_prompt(trial_criteria, inc_exc):
    """Format trial info for the LLM prompt (adapted from print_trial)."""
    trial = f"Title: {trial_criteria['title']}\n"
    trial += f"Target diseases: {', '.join(trial_criteria['diseases_list'])}\n"
    trial += f"Interventions: {', '.join(trial_criteria['drugs_list'])}\n"
    trial += f"Summary: {trial_criteria['brief_summary']}\n"

    if inc_exc == "inclusion":
        trial += "Inclusion criteria:\n %s\n" % parse_criteria(trial_criteria["inclusion_criteria"])
    elif inc_exc == "exclusion":
        trial += "Exclusion criteria:\n %s\n" % parse_criteria(trial_criteria["exclusion_criteria"])

    return trial


def preprocess_patient(combined_notes):
    """Add sentence IDs to patient notes (simplified, no NLTK)."""
    # Split on sentence-ending punctuation followed by space
    # Simple approach: split on ". " to get rough sentences
    raw_sents = combined_notes.replace("\n\n", " ").split(". ")
    sents = [s.strip() + "." for s in raw_sents if s.strip()]
    # Add informed consent sentence (as in original TrialGPT)
    sents.append("The patient will provide informed consent, and will comply with the trial protocol without any practical issues.")
    numbered = [f"{idx}. {sent}" for idx, sent in enumerate(sents)]
    return "\n".join(numbered)


def get_matching_prompt(trial_criteria, inc_exc, patient_text):
    """Build system and user prompts (from TrialGPT)."""
    prompt = f"You are a helpful assistant for clinical trial recruitment. Your task is to compare a given patient note and the {inc_exc} criteria of a clinical trial to determine the patient's eligibility at the criterion level.\n"

    if inc_exc == "inclusion":
        prompt += "The factors that allow someone to participate in a clinical study are called inclusion criteria. They are based on characteristics such as age, gender, the type and stage of a disease, previous treatment history, and other medical conditions.\n"
    elif inc_exc == "exclusion":
        prompt += "The factors that disqualify someone from participating are called exclusion criteria. They are based on characteristics such as age, gender, the type and stage of a disease, previous treatment history, and other medical conditions.\n"

    prompt += f"You should check the {inc_exc} criteria one-by-one, and output the following three elements for each criterion:\n"
    prompt += f"\tElement 1. For each {inc_exc} criterion, briefly generate your reasoning process: First, judge whether the criterion is not applicable (not very common), where the patient does not meet the premise of the criterion. Then, check if the patient note contains direct evidence. If so, judge whether the patient meets or does not meet the criterion. If there is no direct evidence, try to infer from existing evidence, and answer one question: If the criterion is true, is it possible that a good patient note will miss such information? If impossible, then you can assume that the criterion is not true. Otherwise, there is not enough information.\n"
    prompt += f"\tElement 2. If there is relevant information, you must generate a list of relevant sentence IDs in the patient note. If there is no relevant information, you must annotate an empty list.\n"
    prompt += f"\tElement 3. Classify the patient eligibility for this specific {inc_exc} criterion: "

    if inc_exc == "inclusion":
        prompt += 'the label must be chosen from {"not applicable", "not enough information", "included", "not included"}. "not applicable" should only be used for criteria that are not applicable to the patient. "not enough information" should be used where the patient note does not contain sufficient information for making the classification. Try to use as less "not enough information" as possible because if the note does not mention a medically important fact, you can assume that the fact is not true for the patient. "included" denotes that the patient meets the inclusion criterion, while "not included" means the reverse.\n'
    elif inc_exc == "exclusion":
        prompt += 'the label must be chosen from {"not applicable", "not enough information", "excluded", "not excluded"}. "not applicable" should only be used for criteria that are not applicable to the patient. "not enough information" should be used where the patient note does not contain sufficient information for making the classification. Try to use as less "not enough information" as possible because if the note does not mention a medically important fact, you can assume that the fact is not true for the patient. "excluded" denotes that the patient meets the exclusion criterion and should be excluded in the trial, while "not excluded" means the reverse.\n'

    prompt += "You should output only a JSON dict exactly formatted as: dict{str(criterion_number): list[str(element_1_brief_reasoning), list[int(element_2_sentence_id)], str(element_3_eligibility_label)]}."

    user_prompt = f"Here is the patient note, each sentence is led by a sentence_id:\n{patient_text}\n\n"
    user_prompt += f"Here is the clinical trial:\n{format_trial_for_prompt(trial_criteria, inc_exc)}\n\n"
    user_prompt += "Plain JSON output:"

    return prompt, user_prompt


def call_llm(client, model, system_prompt, user_prompt, max_retries=3):
    """Call LLM with retry logic."""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
            )
            message = response.choices[0].message.content.strip()
            message = message.strip("`").strip("json")
            return json.loads(message)
        except json.JSONDecodeError:
            # Return raw string if JSON parsing fails
            return message
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** (attempt + 1)
                print(f"  API error (attempt {attempt + 1}/{max_retries}): {e}. Retrying in {wait}s...", file=sys.stderr)
                time.sleep(wait)
            else:
                print(f"  API error (final attempt): {e}", file=sys.stderr)
                raise


def trialgpt_matching(client, model, trial_criteria, patient_text):
    """Match a single patient against trial criteria (inclusion + exclusion)."""
    results = {}
    for inc_exc in ["inclusion", "exclusion"]:
        system_prompt, user_prompt = get_matching_prompt(trial_criteria, inc_exc, patient_text)
        results[inc_exc] = call_llm(client, model, system_prompt, user_prompt)
    return results


def calculate_eligibility_score(matching_results):
    """Calculate eligibility score from matching results (from TrialGPT notebook)."""
    inclusion_weights = {
        "included": 1.0,
        "not applicable": 0.5,
        "not enough information": 0.0,
        "not included": -1.0,
    }
    exclusion_weights = {
        "not excluded": 1.0,
        "not applicable": 0.5,
        "not enough information": 0.0,
        "excluded": -2.0,
    }

    result = {
        "inclusion_score": 0.0,
        "exclusion_score": 0.0,
        "total_score": 0.0,
        "inclusion_breakdown": {"included": 0, "not applicable": 0, "not enough information": 0, "not included": 0},
        "exclusion_breakdown": {"not excluded": 0, "not applicable": 0, "not enough information": 0, "excluded": 0},
        "is_eligible": True,
        "disqualifying_criteria": [],
    }

    # Process inclusion
    inc = matching_results.get("inclusion", {})
    has_any_included = False
    if isinstance(inc, dict):
        for cid, cresult in inc.items():
            if isinstance(cresult, list) and len(cresult) >= 3:
                label = cresult[2].lower().strip()
                if label in inclusion_weights:
                    result["inclusion_score"] += inclusion_weights[label]
                    result["inclusion_breakdown"][label] += 1
                    if label == "included":
                        has_any_included = True

    # Process exclusion
    exc = matching_results.get("exclusion", {})
    if isinstance(exc, dict):
        for cid, cresult in exc.items():
            if isinstance(cresult, list) and len(cresult) >= 3:
                label = cresult[2].lower().strip()
                if label in exclusion_weights:
                    result["exclusion_score"] += exclusion_weights[label]
                    result["exclusion_breakdown"][label] += 1
                    if label == "excluded":
                        result["is_eligible"] = False
                        result["disqualifying_criteria"].append(f"Exclusion {cid}: {cresult[0]}")

    result["total_score"] = result["inclusion_score"] + result["exclusion_score"]

    # Must have at least one "included" and no "excluded"
    if not has_any_included:
        result["is_eligible"] = False

    return result


def compute_confidence(score):
    """Compute confidence level based on 'not enough information' count."""
    nei_count = (
        score["inclusion_breakdown"].get("not enough information", 0)
        + score["exclusion_breakdown"].get("not enough information", 0)
    )
    if nei_count == 0:
        return "HIGH"
    elif nei_count <= 2:
        return "MEDIUM"
    else:
        return "LOW"


def format_llm_results(matching_results, criteria_type, trial_criteria):
    """Convert raw LLM results into structured output with criterion text."""
    # Get the criteria list to map index -> text
    criteria_text = trial_criteria.get(f"{criteria_type}_criteria", "")
    criteria_list = []
    for line in criteria_text.split("\n\n"):
        line = line.strip()
        if len(line) >= 5 and criteria_type not in line.lower():
            criteria_list.append(line)

    raw = matching_results.get(criteria_type, {})
    formatted = []
    if isinstance(raw, dict):
        for cid, cresult in raw.items():
            criterion_text = criteria_list[int(cid)] if int(cid) < len(criteria_list) else f"Criterion {cid}"
            if isinstance(cresult, list) and len(cresult) >= 3:
                formatted.append({
                    "criterion": criterion_text,
                    "label": cresult[2].lower().strip(),
                    "reasoning": cresult[0],
                    "evidence": cresult[1] if isinstance(cresult[1], list) else [],
                })
            else:
                formatted.append({
                    "criterion": criterion_text,
                    "label": "error",
                    "reasoning": str(cresult),
                    "evidence": [],
                })
    return formatted


def load_checkpoint(output_path):
    """Load partial results if they exist (for resume)."""
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            completed = {r["patient_id"] for r in data}
            return data, completed
    return [], set()


def main():
    parser = argparse.ArgumentParser(description="Reverse TrialGPT screening (Step 3).")
    parser.add_argument("--input", default=os.path.join("output", "filtered_candidates.json"))
    parser.add_argument("--criteria", default="trial_criteria.json")
    parser.add_argument("--output", default=os.path.join("output", "screening_results.json"))
    parser.add_argument("--model", default="gpt-4o", help="LLM model (default: gpt-4o)")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        candidates = json.load(f)

    with open(args.criteria, "r", encoding="utf-8") as f:
        trial_criteria = json.load(f)

    client = get_llm_client(args.model)

    # Resume from checkpoint if available
    results, completed_ids = load_checkpoint(args.output)
    if completed_ids:
        print(f"Resuming: {len(completed_ids)} patients already processed")

    total = len(candidates)
    for idx, patient in enumerate(candidates):
        pid = patient["patient_id"]
        if pid in completed_ids:
            continue

        print(f"Processing patient {idx + 1}/{total}: {pid}")

        try:
            # Preprocess patient notes
            processed_notes = preprocess_patient(patient["combined_notes"])

            # Run LLM matching
            matching_results = trialgpt_matching(client, args.model, trial_criteria, processed_notes)

            # Calculate score
            score = calculate_eligibility_score(matching_results)
            confidence = compute_confidence(score)

            # Format results
            entry = {
                "patient_id": pid,
                "structured_filter": {
                    "passed": True,
                    "rule_results": patient.get("rule_results", []),
                },
                "llm_screening": {
                    "inclusion_results": format_llm_results(matching_results, "inclusion", trial_criteria),
                    "exclusion_results": format_llm_results(matching_results, "exclusion", trial_criteria),
                    "inclusion_score": score["inclusion_score"],
                    "exclusion_score": score["exclusion_score"],
                    "total_score": score["total_score"],
                    "inclusion_breakdown": score["inclusion_breakdown"],
                    "exclusion_breakdown": score["exclusion_breakdown"],
                    "is_eligible": score["is_eligible"],
                    "disqualifying_criteria": score["disqualifying_criteria"],
                },
                "final_decision": "ELIGIBLE" if score["is_eligible"] else "INELIGIBLE",
                "confidence": confidence,
            }
            results.append(entry)

            print(f"  Score: {score['total_score']:.1f}, Decision: {entry['final_decision']}, Confidence: {confidence}")

            # Save checkpoint after each patient
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

        except Exception as e:
            print(f"  Error processing {pid}: {e}", file=sys.stderr)

    # Final summary
    eligible = sum(1 for r in results if r["final_decision"] == "ELIGIBLE")
    print(f"\nLLM screening complete: {len(results)} processed, {eligible} eligible")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Test with 1-2 patients (verify API works)**

```bash
cd /Users/wanghd/Desktop/Research/Li/Patient_Matching/simulation_data

# Create a tiny test input with just 2 candidates
python -c "
import json
d = json.load(open('output/filtered_candidates.json'))
json.dump(d[:2], open('output/test_candidates.json', 'w'), indent=2)
print(f'Created test file with {len(d[:2])} patients')
"

# Run on test input
python reverse_trialgpt.py --input output/test_candidates.json --output output/test_screening.json --model gpt-4o
```

Expected: Two patients processed with scores, decisions, and per-criterion rationales. Verify:
```bash
python -c "import json; d=json.load(open('output/test_screening.json')); print(json.dumps(d[0], indent=2)[:1000])"
```

- [ ] **Step 3: Clean up test files and commit**

```bash
rm -f output/test_candidates.json output/test_screening.json
git add simulation_data/reverse_trialgpt.py
git commit -m "feat: add Reverse TrialGPT LLM screening with audit rationales (Step 3)"
```

---

### Task 6: Pipeline Runner (`run_pipeline.py`)

**Files:**
- Create: `simulation_data/run_pipeline.py`

- [ ] **Step 1: Write run_pipeline.py**

```python
#!/usr/bin/env python3
"""
Pipeline Runner — orchestrates all steps of Part I screening.

Usage:
    python run_pipeline.py [--n_patients 50] [--seed 42] [--model gpt-4o] [--skip-llm]
"""

import argparse
import json
import subprocess
import sys
import os


def run_step(description, cmd):
    """Run a pipeline step and print its output."""
    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"{'='*60}\n")
    result = subprocess.run(
        [sys.executable] + cmd,
        capture_output=False,
    )
    if result.returncode != 0:
        print(f"\nERROR: {description} failed with exit code {result.returncode}")
        sys.exit(1)
    print()


def print_summary():
    """Print final summary with ranked patient table."""
    results_path = os.path.join("output", "screening_results.json")
    if not os.path.exists(results_path):
        return

    with open(results_path, "r") as f:
        results = json.load(f)

    # Sort: eligible first, then by score descending
    results.sort(key=lambda r: (
        r["final_decision"] == "ELIGIBLE",
        r["llm_screening"]["total_score"],
    ), reverse=True)

    print(f"\n{'='*60}")
    print("  RANKED PATIENT LIST")
    print(f"{'='*60}\n")

    print(f"{'Rank':<6} {'PatientID':<14} {'Score':<8} {'Decision':<12} {'Confidence':<12}")
    print("-" * 52)

    for rank, r in enumerate(results, 1):
        print(f"{rank:<6} {r['patient_id']:<14} {r['llm_screening']['total_score']:<8.1f} {r['final_decision']:<12} {r['confidence']:<12}")

    eligible = sum(1 for r in results if r["final_decision"] == "ELIGIBLE")
    print(f"\nTotal: {len(results)} screened, {eligible} eligible")


def main():
    parser = argparse.ArgumentParser(description="Run the full Part I screening pipeline.")
    parser.add_argument("--n_patients", type=int, default=50, help="Number of patients to generate (default: 50)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--model", default="gpt-4o", help="LLM model for Step 3 (default: gpt-4o)")
    parser.add_argument("--skip-llm", action="store_true", help="Skip Step 3 (LLM screening)")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  PART I: HISTORICAL PATIENT SCREENING PIPELINE")
    print("=" * 60)

    # Step 0: Generate data
    run_step(
        "Step 0: Generating synthetic EHR records",
        ["patient_record_generation.py", "--n_patients", str(args.n_patients), "--seed", str(args.seed)],
    )

    # Step 1: Clean and consolidate
    run_step(
        "Step 1: Cleaning and consolidating patient records",
        ["data_cleaning.py"],
    )

    # Step 2: Structured filtering
    run_step(
        "Step 2: Rule-based structured filtering",
        ["structured_filter.py"],
    )

    # Step 3: LLM screening
    if args.skip_llm:
        print("\n[Skipping Step 3: LLM screening (--skip-llm)]")
    else:
        run_step(
            "Step 3: Reverse TrialGPT LLM screening",
            ["reverse_trialgpt.py", "--model", args.model],
        )
        print_summary()

    # Final funnel summary
    print(f"\n{'='*60}")
    print("  PIPELINE COMPLETE — FUNNEL SUMMARY")
    print(f"{'='*60}\n")

    records = json.load(open(os.path.join("output", "synthetic_records.json")))
    cleaned = json.load(open(os.path.join("output", "cleaned_patients.json")))
    candidates = json.load(open(os.path.join("output", "filtered_candidates.json")))

    n_records = len(records)
    n_patients = len(cleaned)
    n_candidates = len(candidates)

    print(f"Step 0: Generated {n_records} records for {n_patients} patients")
    print(f"Step 1: Consolidated into {n_patients} patient profiles")
    print(f"Step 2: Structured filter: {n_patients} -> {n_candidates} candidates ({n_patients - n_candidates} excluded)")

    if not args.skip_llm and os.path.exists(os.path.join("output", "screening_results.json")):
        results = json.load(open(os.path.join("output", "screening_results.json")))
        n_eligible = sum(1 for r in results if r["final_decision"] == "ELIGIBLE")
        print(f"Step 3: LLM screening: {n_candidates} -> {n_eligible} eligible patients")

    print()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Test pipeline without LLM (Steps 0-2 only)**

```bash
cd /Users/wanghd/Desktop/Research/Li/Patient_Matching/simulation_data
python run_pipeline.py --n_patients 50 --seed 42 --skip-llm
```

Expected: All three steps complete, funnel summary printed. Verify output files exist:
```bash
ls -la output/
```

Should see: `synthetic_records.json`, `cleaned_patients.json`, `filtered_candidates.json`, `filtering_report.json`

- [ ] **Step 3: Test full pipeline with LLM (all 4 steps)**

```bash
cd /Users/wanghd/Desktop/Research/Li/Patient_Matching/simulation_data
python run_pipeline.py --n_patients 10 --seed 42 --model gpt-4o
```

Use 10 patients for the full test to keep API costs low. Expected: funnel summary + ranked table printed. `screening_results.json` should exist with per-criterion rationales.

- [ ] **Step 4: Commit**

```bash
git add simulation_data/run_pipeline.py
git commit -m "feat: add pipeline runner orchestrating all 4 steps"
```

---

### Task 7: End-to-End Validation

- [ ] **Step 1: Run full pipeline with 50 patients**

```bash
cd /Users/wanghd/Desktop/Research/Li/Patient_Matching/simulation_data
python run_pipeline.py --n_patients 50 --seed 42 --model gpt-4o
```

- [ ] **Step 2: Validate the filtering funnel makes sense**

Check:
- Brain metastasis and meningioma patients were excluded in Step 2
- Age outliers (>70) were excluded in Step 2
- Patients without temozolomide were excluded in Step 2
- LLM screening catches nuanced criteria (seizures, bevacizumab, KPS)

```bash
cd /Users/wanghd/Desktop/Research/Li/Patient_Matching/simulation_data

# Check who was excluded and why in Step 2
python -c "
import json
report = json.load(open('output/filtering_report.json'))
excluded = [r for r in report if not r['passed']]
print(f'Excluded {len(excluded)} of {len(report)} patients')
for r in excluded[:5]:
    print(f\"  {r['patient_id']}: {r['excluded_by']}\")
"

# Check LLM screening results
python -c "
import json
results = json.load(open('output/screening_results.json'))
for r in results[:3]:
    print(f\"{r['patient_id']}: {r['final_decision']} (score={r['llm_screening']['total_score']:.1f}, confidence={r['confidence']})\")
    if r['llm_screening']['disqualifying_criteria']:
        for dq in r['llm_screening']['disqualifying_criteria']:
            print(f'  DQ: {dq[:100]}')
"
```

- [ ] **Step 3: Spot-check one patient's full audit trail**

```bash
python -c "
import json
results = json.load(open('output/screening_results.json'))
r = results[0]
print(json.dumps(r, indent=2))
" | head -80
```

Verify: `structured_filter.rule_results` shows per-rule pass/fail, `llm_screening.inclusion_results` and `exclusion_results` show per-criterion reasoning and evidence.

- [ ] **Step 4: Final commit with output directory in .gitignore**

```bash
echo "simulation_data/output/" >> .gitignore
git add .gitignore simulation_data/
git commit -m "feat: complete Part I historical patient screening pipeline"
```
