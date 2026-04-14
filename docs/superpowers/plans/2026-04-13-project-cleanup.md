# Project Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove test-era clutter from the Patient_Matching repo so `simulation_data/` stands out as the clear active workspace, and establish a clean `.gitignore` baseline.

**Architecture:** A sequence of file-system and git operations, each committed independently for reviewability. No code changes to the pipeline itself. Verification is done via `git status`, `ls`, and disk-usage checks rather than unit tests.

**Tech Stack:** git, shell, Python 3.13 venv.

**Spec:** `docs/superpowers/specs/2026-04-13-project-cleanup-design.md`

---

## Task 1: Add root `.gitignore`

**Files:**
- Create: `.gitignore`

- [ ] **Step 1: Verify no root `.gitignore` exists**

Run: `ls -la .gitignore`
Expected: `ls: .gitignore: No such file or directory`

- [ ] **Step 2: Create `.gitignore` with cleanup-relevant patterns**

Write `/Users/wanghd/Desktop/Research/Li/Patient_Matching/.gitignore`:

```gitignore
# macOS
.DS_Store

# Python
__pycache__/
*.py[cod]
*.egg-info/
.pytest_cache/

# Virtual environments
.venv/
venv/
patient_matching/
env/

# Jupyter
.ipynb_checkpoints/

# Secrets / local env
.env
.env.local

# Generated pipeline outputs
simulation_data/output/
```

- [ ] **Step 3: Verify git recognizes the ignore patterns**

Run: `git check-ignore -v venv/bin/python .DS_Store simulation_data/output/screening_results.json`
Expected: each path printed with `.gitignore:<line>:<pattern>` prefix.

- [ ] **Step 4: Stage and commit**

```bash
git add .gitignore
git commit -m "Add root .gitignore for venvs, outputs, and OS/editor junk"
```

- [ ] **Step 5: Confirm commit**

Run: `git log -1 --oneline`
Expected: new commit with the above message.

---

## Task 2: Untrack generated pipeline outputs

**Files:**
- Modify (git index only): `simulation_data/output/*.json` — files remain on disk

- [ ] **Step 1: List currently tracked output files**

Run: `git ls-files simulation_data/output`
Expected:
```
simulation_data/output/cleaned_patients.json
simulation_data/output/filtered_candidates.json
simulation_data/output/filtering_report.json
simulation_data/output/screening_results.json
simulation_data/output/synthetic_records.json
```

- [ ] **Step 2: Remove from index without deleting on disk**

Run: `git rm --cached simulation_data/output/*.json`
Expected: 5 files shown as `rm`.

- [ ] **Step 3: Confirm files still exist on disk**

Run: `ls simulation_data/output/`
Expected: all 5 json files still listed.

- [ ] **Step 4: Confirm git now ignores them**

Run: `git status simulation_data/output`
Expected: nothing shown (files are now ignored via `.gitignore`).

- [ ] **Step 5: Commit**

```bash
git commit -m "Stop tracking generated simulation_data/output files"
```

- [ ] **Step 6: Confirm commit**

Run: `git log -1 --oneline`
Expected: new commit with above message.

---

## Task 3: Delete the obsolete `Demo/` directory

**Files:**
- Delete: entire `Demo/` tree

- [ ] **Step 1: Snapshot what's inside Demo/ for the record**

Run: `git ls-files Demo/`
Expected (or similar):
```
Demo/.gitignore
Demo/LLM_embedding.ipynb
Demo/comprehensive_patient_matching.ipynb
Demo/new_patient.json
Demo/patient_history_generate.py
Demo/patient_matching.ipynb
Demo/patient_matching_results_NCT00995306.json
Demo/patients.json
Demo/perpensity_score_temp.jpg
Demo/simulation_data/patient_record_generation.py
Demo/temp.jpg
```

- [ ] **Step 2: Confirm nothing under `Demo/` is referenced by `simulation_data/`**

Run: `grep -r "Demo/" simulation_data/ TrialGPT/ Matching_PSM/ 2>/dev/null`
Expected: no matches.

- [ ] **Step 3: Remove all tracked files under `Demo/`**

Run: `git rm -r Demo/`
Expected: each file listed as `rm`.

- [ ] **Step 4: Remove any remaining untracked leftovers (e.g., `Demo/.env`)**

Run: `rm -rf Demo/`
Expected: no output; directory gone.

- [ ] **Step 5: Verify directory is gone**

Run: `ls Demo/ 2>&1`
Expected: `ls: Demo/: No such file or directory`

- [ ] **Step 6: Commit**

```bash
git commit -m "Remove obsolete Demo/ directory (superseded by simulation_data/)"
```

- [ ] **Step 7: Confirm commit**

Run: `git log -1 --oneline`
Expected: new commit with above message.

---

## Task 4: Relocate root-level binary artifacts

**Files:**
- Move: `TrialGPT_01_30.pptx` → `PPT_present/TrialGPT_01_30.pptx`
- Move: `TrialGPT_Matching.pdf` → `PPT_present/TrialGPT_Matching.pdf`

- [ ] **Step 1: Verify target directory exists**

Run: `ls -d PPT_present/`
Expected: `PPT_present/`

- [ ] **Step 2: Move both files with `git mv` to preserve history**

Run:
```bash
git mv TrialGPT_01_30.pptx PPT_present/TrialGPT_01_30.pptx
git mv TrialGPT_Matching.pdf PPT_present/TrialGPT_Matching.pdf
```
Expected: no output.

- [ ] **Step 3: Verify root is clean of these binaries**

Run: `ls TrialGPT_01_30.pptx TrialGPT_Matching.pdf 2>&1`
Expected: both report `No such file or directory`.

- [ ] **Step 4: Verify targets are in place**

Run: `ls PPT_present/TrialGPT_01_30.pptx PPT_present/TrialGPT_Matching.pdf`
Expected: both paths printed.

- [ ] **Step 5: Commit**

```bash
git commit -m "Move TrialGPT slides and paper PDF into PPT_present/"
```

- [ ] **Step 6: Confirm commit**

Run: `git log -1 --oneline`
Expected: new commit with above message.

---

## Task 5: Replace stale venvs with a fresh one

**Files:**
- Delete: `venv/` (836M, stale copy from another project)
- Delete: `patient_matching/` (293M, stale copy from another project)
- Create: `.venv/` (new, gitignored)

This task is local-only — no commits. The new venv is covered by `.gitignore` from Task 1.

- [ ] **Step 1: Confirm both venvs are untracked (safety check)**

Run: `git ls-files venv patient_matching | wc -l`
Expected: `0`

- [ ] **Step 2: Delete both stale venvs**

Run:
```bash
rm -rf venv/ patient_matching/
```
Expected: no output. Frees ~1.1GB.

- [ ] **Step 3: Verify they are gone**

Run: `ls -d venv patient_matching 2>&1`
Expected: both report `No such file or directory`.

- [ ] **Step 4: Create a fresh `.venv`**

Run: `python3 -m venv .venv`
Expected: no output; `.venv/` directory created.

- [ ] **Step 5: Install root-level requirements**

Run:
```bash
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```
Expected: pip upgrade succeeds, then requirements install without errors.

- [ ] **Step 6: Install TrialGPT requirements**

Run: `.venv/bin/pip install -r TrialGPT/requirements.txt`
Expected: completes without errors. Note: this pulls in torch, transformers, faiss and may take several minutes. If any package fails to build on darwin/arm64, stop and report — do not force-install.

- [ ] **Step 7: Verify `.venv` is ignored by git**

Run: `git status`
Expected: working tree clean (no `.venv/` shown).

- [ ] **Step 8: Smoke-test the environment**

Run: `.venv/bin/python -c "import sys; print(sys.version)"`
Expected: Python 3.x version string.

---

## Task 6: Final verification

- [ ] **Step 1: Confirm clean tree**

Run: `git status`
Expected: `nothing to commit, working tree clean`.

- [ ] **Step 2: Review recent commits**

Run: `git log --oneline -6`
Expected (order, top = newest):
1. Move TrialGPT slides and paper PDF into PPT_present/
2. Remove obsolete Demo/ directory (superseded by simulation_data/)
3. Stop tracking generated simulation_data/output files
4. Add root .gitignore for venvs, outputs, and OS/editor junk
5. Add project cleanup design spec
6. (prior history)

- [ ] **Step 3: Confirm disk freed**

Run: `du -sh . 2>/dev/null`
Expected: significantly smaller than before (~1.1GB freed from venv removal).

- [ ] **Step 4: Confirm `simulation_data/` source files are untouched**

Run: `git diff HEAD~5 -- simulation_data/ ':(exclude)simulation_data/output'`
Expected: no diff.

- [ ] **Step 5: Confirm pipeline notebook still present**

Run: `ls simulation_data/pipeline_demo.ipynb`
Expected: path printed.

---

## Rollback Notes

All deletions of tracked files are recoverable with `git revert` against the commit in question. The venv deletions are not recoverable, but both were stale copies from `/Users/wanghd/Desktop/Research/Li/Embedding/` and had no project-specific content.
