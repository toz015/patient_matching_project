# Project Cleanup Design

**Date:** 2026-04-13
**Goal:** Remove test-era clutter from the Patient_Matching repo so `simulation_data/` stands as the clear current working area.

## Context

After many experiments, the repo has accumulated:
- Two stale copied venvs (`venv/` 836M, `patient_matching/` 293M) — both originally created in `/Users/wanghd/Desktop/Research/Li/Embedding/`, not this project
- Old demo notebooks and scratch files in `Demo/`
- Large binary artifacts at root (`TrialGPT_01_30.pptx`, `TrialGPT_Matching.pdf`)
- Generated pipeline outputs tracked in git (`simulation_data/output/*.json`)
- No root `.gitignore`

`simulation_data/` is the authoritative current working directory. `Demo/` is obsolete test material.

## Scope — What Changes

### 1. Add root `.gitignore`
New file covering: `.DS_Store`, `.venv/`, `venv/`, `patient_matching/`, `*.pyc`, `__pycache__/`, `.env`, `.ipynb_checkpoints/`, `simulation_data/output/`.

### 2. Replace venvs
- Delete `venv/` and `patient_matching/` (both stale copies with broken `pyvenv.cfg` paths).
- Create fresh `.venv/` using `requirements.txt` and `TrialGPT/requirements.txt`.
- Ignored via new `.gitignore`.

### 3. Delete `Demo/` entirely
Files to delete:
- `LLM_embedding.ipynb`
- `comprehensive_patient_matching.ipynb`
- `patient_matching.ipynb`
- `patient_history_generate.py`
- `new_patient.json`
- `patients.json`
- `patient_matching_results_NCT00995306.json`
- `temp.jpg`, `perpensity_score_temp.jpg`
- `Demo/simulation_data/` (duplicate of root `simulation_data/`)
- `.env`, `.gitignore`

Then remove the empty `Demo/` directory.

### 4. Move root binaries
- `TrialGPT_01_30.pptx` → `PPT_present/`
- `TrialGPT_Matching.pdf` → `PPT_present/`

### 5. Untrack generated pipeline outputs
`git rm --cached simulation_data/output/*.json` — keeps files on disk, stops tracking. Now covered by `.gitignore`.

## Out of Scope — Not Touched

- `simulation_data/` source files (current work)
- `TrialGPT/` (upstream pipeline)
- `Matching_PSM/` (separate analysis)
- `docs/`, `PPT_present/`
- `.claude/` local settings

## Commit Plan

Split into logical commits for reviewability:
1. Add root `.gitignore`
2. Untrack generated outputs (`git rm --cached`)
3. Delete `Demo/` directory
4. Move root binary artifacts into `PPT_present/`
5. (Venv recreation is a local-only action — no commit)

## Risks & Reversibility

- All deletions of tracked files are recoverable via git history.
- Venv deletions are not recoverable from git (never tracked), but are stale copies from another project — no loss.
- No changes to executable pipeline code, so `simulation_data/` and `TrialGPT/` behavior is unaffected.
