# Part I: Historical Patient Screening Pipeline

## Problem

Given a clinical trial protocol and a pool of historical EHR patient records, identify candidate patients who may be eligible for the trial. The pipeline must produce auditable rationales at every stage so physicians can validate decisions.

## Context

This is Part I ("The Funnel") of the Patient Matching project. Historical EHR data contains multiple encounter records per patient with structured information embedded in unstructured clinical notes. The pipeline must clean, consolidate, and progressively filter patients through two screening layers: fast rule-based filtering followed by deep LLM semantic analysis.

The approach follows the project's two-stage architecture (PDF slides 10-14):
- **Rule-Based Screening** for high recall (remove clearly ineligible patients)
- **Reverse TrialGPT** for precision (LLM criterion-by-criterion evaluation)

## Disease Area

Neuro-oncology (gliomas, brain tumors). The simulated trial targets recurrent glioma. The patient generator produces neuro-oncology encounter records including glioma, astrocytoma, oligodendroglioma, meningioma, and brain metastasis patients.

## Pipeline Steps

### Step 0: Data Generation (`patient_record_generation.py`)

**Purpose:** Generate realistic simulated EHR encounter records.

**Input:** Configuration (number of patients, seed).

**Output:** `output/synthetic_records.json` — flat list of encounter records.

**Details:**
- 50 unique patients, each with 2-8 encounter records (visits over time)
- Each record has: PatientID, PatientEncounterCSNID, EncounterEffectiveDate, ProviderName, CheckinTime, EncounterType, NoteID, NoteCSNID, NoteText
- Structured clinical data (age, sex, diagnosis, medications, symptoms) is embedded inside the NoteText field, mimicking real EHR notes
- Diagnoses: `"low grade glioma"`, `"anaplastic astrocytoma"`, `"oligodendroglioma"`, `"glioblastoma"`, `"meningioma"`, `"brain metastasis"` (adds "glioblastoma" to the reference generator's list)
- Patient mix uses weighted random selection to achieve approximate distribution:
  - ~30 patients with primary glioma diagnoses (low-grade glioma, anaplastic astrocytoma, oligodendroglioma, glioblastoma) — weight 60%
  - ~10 patients with meningioma — weight 20%
  - ~10 patients with brain metastasis from systemic cancer — weight 20%
  - Age range 18-85 (trial requires 18-70, so some will be filtered)
  - Mix of prior treatments (some with temozolomide, some without)
- NoteText template (from reference generator):
  ```
  "Patient is a synthetic {age}-year-old {sex} with history of {diagnosis}. ...
   Medication: {medication}. ... Plan: {plan}."
  ```
- Reference: adapted from `Demo/simulation_data/patient_record_generation.py` format

### Step 1: Data Cleaning & Consolidation (`data_cleaning.py`)

**Purpose:** Parse structured fields from unstructured notes and consolidate multiple encounter records into one profile per patient.

**Input:** `output/synthetic_records.json`

**Output:** `output/cleaned_patients.json` — one record per unique patient.

**Details:**

Parsing (from NoteText using regex extraction):
- Age: `r"(\d+)-year-old"` → integer
- Sex: `r"year-old (male|female)"` → string
- Diagnosis: `r"history of (.+?)\."` → string
- Medication: `r"Medication: (.+?)\."` → string
- Symptoms: `r"notable for (.+?)\."` → string

Consolidation (group by PatientID):
- Age: from most recent encounter
- Sex: consistent across records (take any)
- Diagnosis: most frequently mentioned diagnosis across encounters
- Medications: union of all medications across encounters
- Symptoms: union of all symptoms across encounters
- Plans: union of all plans across encounters
- Combined notes: concatenation of all NoteText entries, ordered chronologically
- Visit count and date range

Output schema per patient:
```json
{
  "patient_id": "Z2000001",
  "age": 54,
  "sex": "female",
  "primary_diagnosis": "anaplastic astrocytoma",
  "all_medications": ["temozolomide", "levetiracetam", "dexamethasone"],
  "all_symptoms": ["headache", "seizure"],
  "all_plans": ["continue temozolomide", "surveillance MRI"],
  "visit_count": 5,
  "first_visit": "2019-03-15",
  "last_visit": "2024-11-20",
  "combined_notes": "..."
}
```

### Step 2: Rule-Based Structured Filtering (`structured_filter.py`)

**Purpose:** Fast, conservative filtering to remove clearly ineligible patients. Optimized for high recall (avoid false negatives).

**Input:** `output/cleaned_patients.json` + `trial_criteria.json`

**Output:** `output/filtered_candidates.json` (same schema as `cleaned_patients.json`, subset of passing patients with `rule_results` added) + `output/filtering_report.json` (all patients with audit trail)

**Structured rules applied** (loaded from `trial_criteria.json`):

Inclusion rules:
- `age_range`: Age 18-70 years
- `glioma_diagnosis`: Diagnosis must be one of: "low grade glioma", "anaplastic astrocytoma", "oligodendroglioma", "glioblastoma". Uses substring matching (case-insensitive).
- `prior_temozolomide`: "temozolomide" must appear in `all_medications` (substring match, case-insensitive)

Exclusion rules:
- `brain_metastasis`: Diagnosis contains "brain metastasis" or "metastasis"
- `meningioma`: Diagnosis contains "meningioma"

Note: "Measurable disease on imaging" is NOT a structured rule — it is deferred to Step 3 (LLM evaluation) because the NoteText does not contain explicit imaging measurements.

**Filtering logic:**
- Each rule is evaluated independently per patient
- A patient is excluded if they fail any inclusion rule OR match any exclusion rule
- Borderline or ambiguous cases pass through (conservative)

**Audit output** (`filtering_report.json`): List of all patients with rule evaluations:
```json
{
  "patient_id": "Z2000005",
  "passed": false,
  "rule_results": [
    {"rule": "age_range", "status": "PASS", "reason": "Age 54 is within [18, 70]"},
    {"rule": "glioma_diagnosis", "status": "FAIL", "reason": "Diagnosis 'brain metastasis' is not a primary glioma"},
    {"rule": "prior_temozolomide", "status": "PASS", "reason": "'temozolomide' found in medications"}
  ],
  "excluded_by": ["glioma_diagnosis"]
}
```

### Step 3: Reverse TrialGPT Screening (`reverse_trialgpt.py`)

**Purpose:** Deep LLM-based criterion-by-criterion evaluation of remaining candidates against the full trial protocol. Produces scored, ranked patients with rationales.

**Input:** `output/filtered_candidates.json` + `trial_criteria.json`

**Output:** `output/screening_results.json`

**Details:**

Reuses the matching logic from `Demo/patient_matching.ipynb`:
- Trial inclusion and exclusion criteria are parsed and numbered
- Patient notes are passed directly (no NLTK sentence tokenization — we pass `combined_notes` as-is to keep dependencies minimal)
- For each patient-criterion pair, the LLM evaluates eligibility
- LLM returns: reasoning, relevant evidence quotes from notes, eligibility label

Labels (same as existing TrialGPT):
- Inclusion: `"included"` / `"not included"` / `"not applicable"` / `"not enough information"`
- Exclusion: `"excluded"` / `"not excluded"` / `"not applicable"` / `"not enough information"`

Scoring (same weights as notebook):
- Inclusion: included=+1, not applicable=+0.5, not enough info=0, not included=-1
- Exclusion: not excluded=+1, not applicable=+0.5, not enough info=0, excluded=-2
- `total_score` = `inclusion_score` + `exclusion_score`

**Eligibility determination:**
- `is_eligible = True` requires BOTH: (1) no exclusion criterion has label `"excluded"`, AND (2) at least one inclusion criterion has label `"included"` (a patient who meets zero inclusion criteria is not eligible regardless of exclusion results)
- If any exclusion criterion is `"excluded"`, `is_eligible = False` and those criteria are listed in `disqualifying_criteria`
- `final_decision`: `"ELIGIBLE"` if `is_eligible` is true, `"INELIGIBLE"` otherwise
- `confidence`: based on proportion of criteria with definitive labels vs. ambiguous ones:
  - Definitive labels: `"included"`, `"not included"`, `"excluded"`, `"not excluded"`, `"not applicable"`
  - Ambiguous label: `"not enough information"`
  - `"HIGH"` — all criteria have definitive labels (zero "not enough information")
  - `"MEDIUM"` — 1-2 criteria have "not enough information"
  - `"LOW"` — 3+ criteria have "not enough information"

**LLM-only criteria** (evaluated in Step 3, not Step 2):
- Inclusion:
  - Measurable or evaluable disease on imaging
  - Adequate organ function
  - KPS/performance status >= 60
- Exclusion:
  - Uncontrolled seizures despite medication
  - Prior bevacizumab treatment
  - Pregnant or nursing
  - Concurrent enrollment in another therapeutic trial

**LLM client configuration:**
- Default: OpenAI (`OPENAI_API_KEY` env var)
- Azure: if `AZURE_OPENAI_ENDPOINT` is set, use `AzureOpenAI` client with `AZURE_OPENAI_API_KEY`
- Model configurable via `--model` flag (default: `gpt-4o`)

**Error handling:**
- Retry up to 3 times on transient API errors with exponential backoff
- Save partial results after each patient (resume from last completed patient on restart)
- Log API errors to stderr without crashing the pipeline

**Output schema per patient:**
```json
{
  "patient_id": "Z2000001",
  "structured_filter": {"passed": true, "rule_results": [...]},
  "llm_screening": {
    "inclusion_results": [
      {"criterion": "Age 18-70 years", "label": "included", "reasoning": "Patient is 54 years old", "evidence": ["Patient is a synthetic 54-year-old female"]}
    ],
    "exclusion_results": [
      {"criterion": "Uncontrolled seizures", "label": "not excluded", "reasoning": "Patient has seizure history but controlled on levetiracetam", "evidence": ["Medication: levetiracetam", "Interval history notable for seizure"]}
    ],
    "inclusion_score": 5.0,
    "exclusion_score": 6.0,
    "total_score": 11.0,
    "inclusion_breakdown": {"included": 4, "not included": 0, "not applicable": 1, "not enough information": 1},
    "exclusion_breakdown": {"not excluded": 5, "excluded": 0, "not applicable": 1, "not enough information": 0},
    "is_eligible": true,
    "disqualifying_criteria": []
  },
  "final_decision": "ELIGIBLE",
  "confidence": "MEDIUM"
}
```

### Pipeline Runner (`run_pipeline.py`)

Orchestrates all steps sequentially:

```bash
python run_pipeline.py [--n_patients 50] [--seed 42] [--model gpt-4o] [--skip-llm]
```

- `--skip-llm`: Run only steps 0-2 (useful for testing without API costs)
- Prints a summary after each step showing the filtering funnel and a ranked patient table:
  ```
  Step 0: Generated 250 records for 50 patients
  Step 1: Consolidated into 50 patient profiles
  Step 2: Structured filter: 50 -> 30 candidates (20 excluded)
  Step 3: LLM screening: 30 -> 12 eligible patients

  === Ranked Eligible Patients ===
  Rank  PatientID    Score   Confidence  Diagnosis
  1     Z2000012     11.0    HIGH        anaplastic astrocytoma
  2     Z2000003     9.5     MEDIUM      glioblastoma
  ...
  ```

## Trial Criteria File Schema (`trial_criteria.json`)

```json
{
  "trial_id": "SIM-GLIOMA-001",
  "title": "A Simulated Phase II Trial of Adjuvant Temozolomide in Recurrent Glioma",
  "disease": "Recurrent Glioma",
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
  }
}
```

The `structured_rules` are consumed by Step 2 (rule engine). The `llm_criteria` are consumed by Step 3 (LLM prompts). This separation makes the criteria machine-readable for structured filtering while keeping the nuanced criteria for LLM evaluation.

## File Structure

```
simulation_data/
├── patient_record_generation.py   # Step 0
├── data_cleaning.py               # Step 1
├── structured_filter.py           # Step 2
├── reverse_trialgpt.py            # Step 3
├── run_pipeline.py                # Orchestrator
├── trial_criteria.json            # Trial definition
└── output/                        # All generated data & results
    ├── synthetic_records.json
    ├── cleaned_patients.json
    ├── filtered_candidates.json
    ├── filtering_report.json
    └── screening_results.json
```

## Dependencies

- Python 3.9+
- `openai>=1.0.0` (for Reverse TrialGPT step)
- `json`, `re`, `random`, `datetime`, `argparse`, `os`, `time` (stdlib)
- No NLTK or ML dependencies needed for Part I

## Validation Strategy

- The patient generator uses weighted random selection to ensure a known mix of eligible/ineligible patients
- Structured filter should exclude ~40% (brain metastasis, meningioma, age outliers, no temozolomide)
- LLM screening should further refine based on nuanced criteria (seizure control, prior bevacizumab, performance status)
- Every patient has a full audit trail: structured rule results + LLM criterion-by-criterion reasoning
- Human reviewers can inspect the rationale chain at each step to validate decisions
- The pipeline runner prints a ranked summary table for quick review
