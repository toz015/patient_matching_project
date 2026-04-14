# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

TrialGPT — an LLM-based clinical trial patient matching system (NIH/NLM research, published in Nature Communications 2024). Uses GPT-4/GPT-3.5 via Azure OpenAI to match patients to clinical trials through a three-stage pipeline.

## Environment Setup

```bash
# Requires Python 3.9+
# Create local venv (ignored by git)
python3 -m venv .venv
source .venv/bin/activate

# Root-level deps (lightweight, used by simulation_data/ scripts)
pip install -r requirements.txt

# Full TrialGPT deps (ML/NLP stack: torch, transformers, faiss, etc.)
# Only needed when running the TrialGPT pipeline directly.
pip install -r TrialGPT/requirements.txt

# Azure OpenAI credentials (required for all pipeline stages)
export OPENAI_ENDPOINT=YOUR_AZURE_OPENAI_ENDPOINT_URL
export OPENAI_API_KEY=YOUR_AZURE_OPENAI_API_KEY
```

## Pipeline Commands

All commands run from within `TrialGPT/`. The pipeline has three sequential stages:

```bash
# 1. Retrieval — generate keywords then retrieve candidate trials
python trialgpt_retrieval/keyword_generation.py {corpus} {model}
python trialgpt_retrieval/hybrid_fusion_retrieval.py {corpus} {q_type} {k} {bm25_weight} {medcpt_weight}
# Example: python trialgpt_retrieval/hybrid_fusion_retrieval.py sigir gpt-4-turbo 20 1 1

# 2. Matching — criterion-by-criterion patient-trial evaluation
python trialgpt_matching/run_matching.py {corpus} {model}

# 3. Ranking — aggregate criterion scores into trial-level ranking
python trialgpt_ranking/run_aggregation.py {corpus} {model} {matching_results_path}
python trialgpt_ranking/rank_results.py {matching_results_path} {aggregation_results_path}
```

- `{corpus}`: `sigir`, `trec_2021`, or `trec_2022`
- `{model}`: any Azure OpenAI model ID (e.g., `gpt-4-turbo`, `gpt-35-turbo`)
- Results are saved as JSON in `TrialGPT/results/` with resume/checkpoint support

## Dataset Setup

Trial corpus must be downloaded before running the pipeline:
```bash
wget -O TrialGPT/dataset/trial_info.json https://ftp.ncbi.nlm.nih.gov/pub/lu/TrialGPT/trial_info.json
wget -O TrialGPT/dataset/trec_2021/corpus.jsonl https://ftp.ncbi.nlm.nih.gov/pub/lu/TrialGPT/trec_2021_corpus.jsonl
wget -O TrialGPT/dataset/trec_2022/corpus.jsonl https://ftp.ncbi.nlm.nih.gov/pub/lu/TrialGPT/trec_2022_corpus.jsonl
```
SIGIR dataset is pre-included in `TrialGPT/dataset/sigir/`.

## Architecture

### Three-Stage Pipeline (TrialGPT/)

1. **TrialGPT-Retrieval** (`trialgpt_retrieval/`): Hybrid-fusion retrieval combining BM25 + MedCPT semantic embeddings via reciprocal rank fusion. LLM generates search keywords from patient notes, then retrieves ~top 1000 trials from the corpus.

2. **TrialGPT-Matching** (`trialgpt_matching/`): Core matching engine. `TrialGPT.py` evaluates each inclusion/exclusion criterion individually via LLM prompts, producing structured JSON with reasoning, relevant patient sentences, and eligibility labels (`included`/`not included`, `excluded`/`not excluded`).

3. **TrialGPT-Ranking** (`trialgpt_ranking/`): Aggregates criterion-level predictions into relevance scores (0-100) and eligibility scores, then ranks trials by combined score.

### Other Components

- **simulation_data/** — Active working area for the Part I screening pipeline. Contains `run_pipeline.py` (orchestrator), `patient_record_generation.py` (synthetic oncology patient generator), `data_cleaning.py`, `structured_filter.py`, `reverse_trialgpt.py`, and `pipeline_demo.ipynb`. Outputs land in `simulation_data/output/` (gitignored).
- **Matching_PSM/** — Propensity score matching analysis (separate statistical approach)
- **PPT_present/** — Presentation materials and reference PDFs
- **docs/superpowers/** — Design specs and implementation plans

### Key Data Flow

Patient note → keyword generation (LLM) → hybrid retrieval (BM25 + MedCPT) → candidate trials → criterion-by-criterion LLM matching → aggregation → ranked trial list

All intermediate results are JSON files in `TrialGPT/results/`, enabling stage-by-stage execution and caching.
