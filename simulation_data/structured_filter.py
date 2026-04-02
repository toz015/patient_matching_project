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
