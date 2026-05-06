# Project Summary

Date: `2026-04-13`

## 1. Project goal

This repository is a prototype-stage project for rationale-driven fake news / claim verification on FEVER-style English data.

The current intended pipeline is:

1. preprocess FEVER-style data into normalized JSONL
2. generate one positive and two negative rationales per claim
3. build verifier datasets from rationale triples
4. train a lightweight rationale verifier
5. use the verifier as a scorer for candidate reranking and lightweight generator improvement

The project is still optimized for lightweight experimentation first, not for large-scale RL or multi-agent training.

---

## 2. Current code structure

Main code directories:

- `scripts/`: runnable entry points for preprocessing, generation, training, evaluation, reranking
- `src/`: reusable library code for datasets, models, training, inference, and utilities
- `configs/`: YAML configs for verifier, generator, candidate, and pipeline runs
- `data/`: raw and processed experiment data
- `outputs/`: run artifacts, metrics, summaries, and reports

Important scripts already present:

- `scripts/preprocess_fever.py`
- `scripts/generate_rationales.py`
- `scripts/build_verifier_dataset.py`
- `scripts/train_verifier.py`
- `scripts/eval_verifier.py`
- `scripts/train_generator.py`
- `scripts/train_generator_dpo.py`
- `scripts/generate_generator_candidates.py`
- `scripts/rerank_candidates.py`

---

## 3. Main experimental findings so far

### 3.1 Evidence-conditioned rationale verifier works well

Main verifier conclusion from earlier FEVER-small experiments:

- a `roberta-base` rationale verifier can reliably separate good vs bad rationales
- evidence is the strongest signal source
- rationale remains useful, especially for ranking candidate explanations

Representative scorer result:

- full verifier rerun:
  - `outputs/verifier_runs/20260322_120655_roberta_base_rerun/run_summary.json`
- test metrics:
  - accuracy: `0.9600`
  - F1: `0.9415`
  - pairwise accuracy: `0.9800`

### 3.2 High-quality rationale helps final claim verification

From the earlier claim verification experiment summary:

- `claim + evidence` baseline: about `0.905` test accuracy
- `claim + evidence + positive_rationale`: about `0.955` test accuracy
- `claim + evidence + unsupported_rationale`: no real improvement over baseline

Interpretation:

- rationale quality matters
- not every explanation text is useful
- grounded positive rationale improves downstream verification substantially

### 3.3 Rationale-aware reranking is useful

Pseudo-candidate experiments and real generated-candidate experiments both support the same direction:

- rationale-aware scorer reranking clearly beats weak selection rules
- the effect is strongest when evidence is available

Best current positive result from prior reports:

- scorer-guided filtered SFT plus scorer rerank reached about `0.970` test accuracy in the evidence-conditioned setup

### 3.4 Minimal DPO was not the best direction under current constraints

Earlier reports show:

- lightweight DPO was runnable
- but it did not beat filtered SFT
- in several settings it degraded downstream claim verification

Current practical conclusion:

- keep DPO as a negative or inconclusive control
- keep filtered SFT and reranking as the main positive path

### 3.5 Claim-only / no-evidence pipeline is much weaker

No-evidence FEVER-small experiments show:

- the claim-only scorer still works reasonably well
- but the full claim-only pipeline is much weaker than the evidence-conditioned one
- claim-only filtered SFT and claim-only DPO did not reproduce the earlier positive gains

Representative claim-only scorer result:

- `outputs/verifier_runs/20260403_181228_roberta_claim_only_candidate/run_summary.json`
- test metrics:
  - accuracy: `0.9500`
  - F1: `0.9272`
  - pairwise accuracy: `0.9875`

Interpretation:

- rationale quality still matters without evidence
- but producing and exploiting good rationale structure without evidence remains hard

---

## 4. Current best project story

The strongest evidence chain in the repository right now is:

1. the verifier can distinguish stronger and weaker rationales
2. high-quality rationale improves downstream claim verification
3. the verifier can be reused as a scorer for candidate selection
4. scorer-guided filtered SFT is the best lightweight generator improvement strategy tried so far
5. evidence-conditioned experiments are much more convincing than claim-only experiments

This means the most defensible current thesis is:

> rationale quality is a useful optimization signal for fake news verification, especially when evidence is available and the pipeline remains lightweight

---

## 5. Server-readiness status as of 2026-04-13

To support migration from local prototype runs to a server environment, a new full-pipeline interface was added.

New server-oriented files:

- `scripts/run_fever_pipeline.py`
- `configs/pipeline_fever_full.yaml`
- `configs/verifier_roberta_base_fever_full.yaml`
- `requirements-server.txt`
- `README_server.md`
- `.env.example`

Key updates:

- `scripts/preprocess_fever.py` now supports both sampled mode and full-dataset mode
- `scripts/generate_rationales.py` no longer stores API keys in code
- rationale generation now uses environment-variable based API configuration
- there is now a single pipeline entry point for:
  - preprocess
  - rationale generation
  - verifier dataset build
  - verifier training
  - verifier evaluation

Important status note:

- the full FEVER pipeline interface is now wired and ready for server use
- but the full FEVER rationale generation and full training run have not yet been executed end-to-end in this local session
- what was validated locally:
  - script syntax compilation
  - pipeline dry-run command assembly
  - a small FEVER preprocessing smoke test

So the repository is now server-ready in interface terms, but not yet full-run validated on the complete dataset.

---

## 6. What should be uploaded to the server

### `scripts/` only is not enough

If you upload only `scripts/`, the project will not run correctly because the scripts depend on:

- `src/` for dataset/model/training code
- `configs/` for run configuration
- `requirements-server.txt` for dependencies
- `README_server.md` for the server run instructions
- `.env.example` as the environment template

### Recommended minimal upload set

If you want a lightweight code-only sync, upload at least:

- `scripts/`
- `src/`
- `configs/`
- `AGENTS.md`
- `README_server.md`
- `requirements-server.txt`
- `.env.example`
- `.gitignore`
- `sitecustomize.py`

### Usually do not upload these first

Unless you explicitly want to move local artifacts too, do not upload:

- `.vendor/`
- `outputs/`
- large local processed datasets under `data/`
- `__pycache__`

On the server, it is usually cleaner to:

1. upload code and config first
2. install dependencies there
3. regenerate or selectively copy only the necessary processed data

---

## 7. Recommended next step

For server migration, the best next action is:

1. upload the lightweight code/config subset
2. create the server Python environment
3. install dependencies from `requirements-server.txt`
4. set `RATIONALE_API_KEY`
5. first run:
   - `python scripts/run_fever_pipeline.py --config configs/pipeline_fever_full.yaml --dry-run`
6. then run the actual stages on server

If compute or API cost is a concern, the safest first server validation is:

1. preprocess full FEVER
2. run rationale generation on a small capped subset
3. verify output schema and caching behavior
4. then scale up to the full run

---

## 8. Key reference files

Most useful existing summaries:

- `outputs/reports/experiment_summary_20260331_master.md`
- `outputs/reports/experiment_summary_20260403_no_evidence_phase_abc.md`

Most useful current pipeline files:

- `scripts/run_fever_pipeline.py`
- `configs/pipeline_fever_full.yaml`
- `configs/verifier_roberta_base_fever_full.yaml`
- `README_server.md`

