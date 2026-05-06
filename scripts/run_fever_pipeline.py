import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "pipeline_fever_full.yaml"
STAGE_ORDER = ["preprocess", "generate", "build", "train", "eval"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the FEVER preprocessing, rationale generation, verifier build, train, and eval pipeline."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["all"],
        choices=STAGE_ORDER + ["all"],
        help="Pipeline stages to run. Use 'all' for the full pipeline.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable to use for child scripts.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands without executing them.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Pipeline config must be a mapping: {path}")
    return config


def resolve_repo_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def extend_command(command: list[str], flag: str, value) -> None:
    if value is None:
        return
    if isinstance(value, bool):
        if value:
            command.append(flag)
        return
    if isinstance(value, (list, tuple)):
        if not value:
            return
        command.append(flag)
        command.extend(str(item) for item in value)
        return
    command.extend([flag, str(value)])


def require_section(config: dict, name: str) -> dict:
    section = config.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"Missing required section '{name}' in pipeline config.")
    return section


def build_preprocess_command(config: dict, python_executable: str) -> tuple[list[str], dict[str, str]]:
    section = require_section(config, "preprocess")
    command = [
        python_executable,
        str(REPO_ROOT / "scripts" / "preprocess_fever.py"),
    ]
    extend_command(command, "--input-dir", resolve_repo_path(section["input_dir"]))
    extend_command(command, "--output-dir", resolve_repo_path(section["output_dir"]))
    extend_command(command, "--mode", section.get("mode", "full"))
    extend_command(command, "--allowed-labels", section.get("allowed_labels"))
    extend_command(command, "--seed", section.get("seed", 42))
    extend_command(command, "--max-per-split", section.get("max_per_split"))

    if section.get("mode", "full") == "sample":
        extend_command(command, "--train-size", section.get("train_size", 1000))
        extend_command(command, "--dev-size", section.get("dev_size", 200))
        extend_command(command, "--test-size", section.get("test_size", 200))

    return command, {}


def build_generation_command(
    config: dict,
    python_executable: str,
    dry_run: bool = False,
) -> tuple[list[str], dict[str, str]]:
    section = require_section(config, "generation")
    command = [
        python_executable,
        str(REPO_ROOT / "scripts" / "generate_rationales.py"),
    ]
    extend_command(command, "--backend", section.get("backend", "api"))
    extend_command(command, "--model", section.get("model"))
    extend_command(command, "--api-url", section.get("api_url"))
    extend_command(command, "--input-dir", resolve_repo_path(section["input_dir"]))
    extend_command(command, "--output-dir", resolve_repo_path(section["output_dir"]))
    extend_command(command, "--prompt-variant", section.get("prompt_variant", "default"))
    extend_command(command, "--splits", section.get("splits", ["train", "dev", "test"]))
    extend_command(command, "--retries", section.get("retries", 3))
    extend_command(command, "--sleep-seconds", section.get("sleep_seconds", 1.0))
    extend_command(command, "--request-timeout", section.get("request_timeout", 120))
    extend_command(command, "--max-samples", section.get("max_samples"))
    extend_command(command, "--log-every", section.get("log_every", 50))
    extend_command(command, "--overwrite", bool(section.get("overwrite", False)))

    env_updates: dict[str, str] = {}
    if section.get("backend", "api") == "api":
        api_key_env = section.get("api_key_env", "RATIONALE_API_KEY")
        api_key = os.environ.get(api_key_env)
        if not api_key and not dry_run:
            raise ValueError(
                f"Missing API key environment variable '{api_key_env}'. "
                "Export it before running the pipeline."
            )
        if api_key:
            env_updates["RATIONALE_API_KEY"] = api_key

    return command, env_updates


def build_verifier_dataset_command(config: dict, python_executable: str) -> tuple[list[str], dict[str, str]]:
    section = require_section(config, "verifier_dataset")
    command = [
        python_executable,
        str(REPO_ROOT / "scripts" / "build_verifier_dataset.py"),
    ]
    extend_command(command, "--input-dir", resolve_repo_path(section["input_dir"]))
    extend_command(command, "--output-dir", resolve_repo_path(section["output_dir"]))
    extend_command(command, "--label-mode", section.get("label_mode", "gold"))
    return command, {}


def build_train_command(config: dict, python_executable: str) -> tuple[list[str], dict[str, str]]:
    section = require_section(config, "training")
    command = [
        python_executable,
        str(REPO_ROOT / "scripts" / "train_verifier.py"),
    ]
    extend_command(command, "--config", resolve_repo_path(section["config"]))
    extend_command(command, "--output-dir", resolve_repo_path(section["output_dir"]))
    extend_command(command, "--run-name", section.get("run_name"))
    extend_command(command, "--num-epochs", section.get("num_epochs"))
    extend_command(command, "--max-train-examples", section.get("max_train_examples"))
    extend_command(command, "--max-dev-examples", section.get("max_dev_examples"))
    extend_command(command, "--max-test-examples", section.get("max_test_examples"))
    extend_command(command, "--data-dir", section.get("data_dir"))
    extend_command(command, "--pair-dir", section.get("pair_dir"))
    extend_command(command, "--input-mode", section.get("input_mode"))
    extend_command(command, "--model-name", section.get("model_name"))
    return command, {}


def build_eval_command(config: dict, python_executable: str) -> tuple[list[str], dict[str, str]]:
    section = require_section(config, "evaluation")
    training_section = require_section(config, "training")
    run_dir = section.get("run_dir", training_section.get("output_dir"))
    if run_dir is None:
        raise ValueError("Evaluation requires 'evaluation.run_dir' or 'training.output_dir'.")

    command = [
        python_executable,
        str(REPO_ROOT / "scripts" / "eval_verifier.py"),
    ]
    extend_command(command, "--run-dir", resolve_repo_path(run_dir))
    extend_command(command, "--split", section.get("split", "both"))
    extend_command(
        command,
        "--checkpoint",
        resolve_repo_path(section["checkpoint"]) if section.get("checkpoint") else None,
    )
    extend_command(
        command,
        "--config",
        resolve_repo_path(section["config"]) if section.get("config") else None,
    )
    extend_command(
        command,
        "--output-dir",
        resolve_repo_path(section["output_dir"]) if section.get("output_dir") else None,
    )
    extend_command(
        command,
        "--data-dir",
        resolve_repo_path(section["data_dir"]) if section.get("data_dir") else None,
    )
    extend_command(
        command,
        "--pair-dir",
        resolve_repo_path(section["pair_dir"]) if section.get("pair_dir") else None,
    )
    return command, {}


def format_command(command: list[str]) -> str:
    return subprocess.list2cmdline([str(part) for part in command])


def expand_stages(stages: list[str]) -> list[str]:
    if "all" in stages:
        return list(STAGE_ORDER)

    expanded = []
    for stage in STAGE_ORDER:
        if stage in stages:
            expanded.append(stage)
    return expanded


def main() -> None:
    args = parse_args()
    config = load_config(resolve_repo_path(args.config))
    stage_builders = {
        "preprocess": build_preprocess_command,
        "generate": build_generation_command,
        "build": build_verifier_dataset_command,
        "train": build_train_command,
        "eval": build_eval_command,
    }

    for stage in expand_stages(args.stages):
        if stage == "generate":
            command, env_updates = build_generation_command(
                config,
                args.python,
                dry_run=args.dry_run,
            )
        else:
            command, env_updates = stage_builders[stage](config, args.python)
        print(f"[{stage}] {format_command(command)}")
        if args.dry_run:
            continue

        child_env = os.environ.copy()
        child_env.update(env_updates)
        subprocess.run(
            [str(part) for part in command],
            check=True,
            cwd=REPO_ROOT,
            env=child_env,
        )


if __name__ == "__main__":
    main()
