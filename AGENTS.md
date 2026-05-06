# AGENTS.md

## Project goal
Build a lightweight first-stage pipeline for rationale-driven fake news verification on English FEVER-style data.

Current priority:
1. preprocess a small FEVER-derived dataset
2. generate positive/negative rationales with API
3. train a lightweight rationale verifier
4. produce reproducible experiments and demo outputs

This repository is in the prototype stage.
Do not optimize for a full-scale multi-agent RL system yet.

---

## Environment constraints
Current local machine:
- laptop GPU: 12GB VRAM
- use lightweight preprocessing, small models, and small sampled datasets

Future environment:
- server GPU: 24GB VRAM
- larger-scale training and ablations will be migrated later

When proposing code:
- prefer CPU-friendly preprocessing
- prefer small encoder baselines first
- avoid heavy training unless explicitly requested

---

## Phase policy

### Phase 1: lightweight prototype
Allowed:
- data preprocessing
- dataset sampling
- rationale generation scripts
- verifier training with small encoders
- evaluation and visualization
- reproducible configs

Not allowed unless explicitly requested:
- RL training
- multi-agent orchestration
- large-scale LoRA
- full-dataset expensive API generation

### Phase 2: scalable migration
Design code so it can later scale to:
- larger FEVER subsets
- server-based training
- multi-perspective verifier
- DPO / lightweight RL

---

## Dataset policy
Use English FEVER-derived data first.

Preferred lightweight source:
- FEVER gold evidence style data with claim, label, evidence text

Initial label scope:
- SUPPORTS
- REFUTES

Ignore NOT ENOUGH INFO for the first prototype unless explicitly requested.

All preprocessing outputs should be saved as JSONL.

Target normalized schema:
```json
{
  "id": "...",
  "claim": "...",
  "label": "...",
  "evidence_text": "...",
  "positive_rationale": "...",
  "negative_contradiction": "...",
  "negative_unsupported": "...",
  "pairs": [
    ["positive_rationale", "negative_contradiction"],
    ["positive_rationale", "negative_unsupported"]
  ]
}
```

## Rationale generation policy

For each claim, generate exactly 3 rationales:

1. positive grounded rationale
2. negative contradiction rationale
3. negative unsupported rationale

Requirements:

- positive rationale must be grounded in evidence
- contradiction rationale should sound plausible but imply the wrong conclusion
- unsupported rationale should sound reasonable but not be supported by the evidence
- output must be valid JSON
- keep rationales concise, normally 2 to 3 sentences

Prefer one API call per claim that returns all three rationales.

------

## Coding policy

Preferred structure:

- `data/` raw and processed files
- `configs/` yaml or json configs
- `scripts/` runnable entry points
- `src/` library code
- `outputs/` experiment outputs
- `notebooks/` analysis only if necessary

Write modular code:

- one script for preprocessing
- one script for rationale generation
- one script for verifier training
- one script for evaluation

Avoid monolithic scripts.

------

## Experiment policy

Start with small-scale runs:

- small sampled train/dev/test
- strong logging
- save intermediate artifacts
- deterministic seeds when possible

Every experiment should output:

- metrics json
- prediction file
- error analysis sample file

------

## Verifier policy

Start with lightweight baselines:

- bert-base
- roberta-base
- deberta-v3-base or smaller if needed

Do not jump to large models first.

Train objectives can include:

- binary classification of rationale quality
- pairwise ranking between positive and negative rationales

------

## API policy

Use the configured API client for rationale generation.

Requirements:

- support batching
- support retry on parse failure
- save raw responses before cleanup
- never silently discard failed samples

For cost control:

- use sampled subsets
- one request per claim when possible
- cache generations locally

------

## Output quality policy

When modifying code, prefer:

- simplicity
- reproducibility
- clear logging
- low-cost experimentation

Do not introduce unnecessary dependencies.
 Do not rewrite the whole repository unless explicitly asked.

------

## What Codex should do by default

When asked to implement something:

1. inspect current repo structure
2. propose minimal file changes
3. implement the smallest working version
4. explain how to run it
5. avoid overengineering

When unsure, choose the lightweight prototype path first.