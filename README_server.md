# FEVER Full Pipeline Server Run

## 1. Create environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements-server.txt
```

## 2. Set API key

```bash
export RATIONALE_API_KEY="your_api_key"
```

## 3. Run the full pipeline

```bash
python scripts/run_fever_pipeline.py --config configs/pipeline_fever_full.yaml
```

## 4. Run only selected stages

```bash
python scripts/run_fever_pipeline.py --config configs/pipeline_fever_full.yaml --stages preprocess
python scripts/run_fever_pipeline.py --config configs/pipeline_fever_full.yaml --stages generate build
python scripts/run_fever_pipeline.py --config configs/pipeline_fever_full.yaml --stages train eval
```

## 5. Dry run before launching on server

```bash
python scripts/run_fever_pipeline.py --config configs/pipeline_fever_full.yaml --dry-run
```

## Notes

- `configs/pipeline_fever_full.yaml` is the main entry for full-dataset FEVER runs.
- `configs/verifier_roberta_base_fever_full.yaml` is the verifier training config for the full rationale dataset.
- Full preprocessing keeps only `SUPPORTS` and `REFUTES` by default.
- Rationale generation resumes automatically from existing output files unless `overwrite: true` is set.
- If your server uses GPU CUDA wheels, install the matching `torch` build first, then run `pip install -r requirements-server.txt`.
