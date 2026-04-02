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
