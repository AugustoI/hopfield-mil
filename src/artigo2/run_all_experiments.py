from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import itertools
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

from config import DATASETS, LOGS_DIR, METHODS, PRESETS, RESULTS_DIR
from logging_utils import setup_logger
from utils import ensure_dir


def add_file_handler(logger: logging.Logger, path: Path) -> None:
    ensure_dir(path.parent)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(formatter)
    logger.addHandler(handler)


def value_or_preset(value: Any, preset: dict[str, Any], key: str) -> Any:
    return value if value is not None else preset[key]


def build_experiment_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    preset = PRESETS[args.preset]
    datasets = value_or_preset(args.datasets, preset, "datasets")
    methods = value_or_preset(args.methods, preset, "methods")
    epochs = value_or_preset(args.epochs, preset, "epochs")
    hidden_dims = value_or_preset(args.hidden_dims, preset, "hidden_dims")
    dropouts = value_or_preset(args.dropouts, preset, "dropouts")
    learning_rates = value_or_preset(args.learning_rates, preset, "learning_rates")
    seeds = value_or_preset(args.seeds, preset, "seeds")

    configs: list[dict[str, Any]] = []
    for dataset, method, hidden_dim, dropout, learning_rate, seed in itertools.product(
        datasets,
        methods,
        hidden_dims,
        dropouts,
        learning_rates,
        seeds,
    ):
        common = {
            "dataset": dataset,
            "method": method,
            "epochs": epochs,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "learning_rate": learning_rate,
            "seed": seed,
        }
        if method == "hopfield_pooling":
            for num_heads, update_steps, scaling in itertools.product(
                preset["hopfield_num_heads"],
                preset["hopfield_update_steps"],
                preset["hopfield_scalings"],
            ):
                configs.append(
                    {
                        **common,
                        "num_heads": num_heads,
                        "update_steps": update_steps,
                        "scaling": scaling,
                    }
                )
        elif method == "attention_mil":
            for attention_dim, gated_attention in itertools.product(
                preset["attention_dims"],
                preset["gated_attention"],
            ):
                configs.append(
                    {
                        **common,
                        "attention_dim": attention_dim,
                        "gated_attention": gated_attention,
                    }
                )
        elif method == "mean_pooling":
            configs.append(common)
        else:
            raise ValueError(f"Unknown method: {method}")
    return configs


def config_to_command(config: dict[str, Any], args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("train_one_experiment.py")),
        "--dataset",
        str(config["dataset"]),
        "--method",
        str(config["method"]),
        "--epochs",
        str(config["epochs"]),
        "--hidden-dim",
        str(config["hidden_dim"]),
        "--dropout",
        str(config["dropout"]),
        "--learning-rate",
        str(config["learning_rate"]),
        "--seed",
        str(config["seed"]),
        "--device",
        args.device,
        "--num-workers",
        str(args.num_workers),
        "--batch-size",
        str(args.batch_size),
        "--patience",
        str(args.patience),
    ]
    if config["method"] == "hopfield_pooling":
        cmd.extend(
            [
                "--num-heads",
                str(config["num_heads"]),
                "--update-steps",
                str(config["update_steps"]),
                "--scaling",
                str(config["scaling"]),
            ]
        )
    if config["method"] == "attention_mil":
        cmd.extend(["--attention-dim", str(config["attention_dim"])])
        cmd.append("--gated-attention" if config["gated_attention"] else "--no-gated-attention")
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multiple MIL experiments.")
    parser.add_argument("--preset", choices=PRESETS.keys(), default="quick")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--hidden-dims", nargs="+", type=int, default=None)
    parser.add_argument("--dropouts", nargs="+", type=float, default=None)
    parser.add_argument("--learning-rates", nargs="+", type=float, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(RESULTS_DIR)
    ensure_dir(LOGS_DIR)
    logger = setup_logger("run_all_experiments", RESULTS_DIR / "all_experiments.log")
    add_file_handler(logger, LOGS_DIR / "all_experiments.log")

    configs = build_experiment_configs(args)
    logger.info("Prepared %d experiments with preset=%s", len(configs), args.preset)
    failures = 0
    for index, config in enumerate(configs, start=1):
        cmd = config_to_command(config, args)
        logger.info("[%d/%d] %s", index, len(configs), " ".join(cmd))
        if args.dry_run:
            continue
        completed = subprocess.run(cmd, check=False)
        if completed.returncode != 0:
            failures += 1
            logger.error("Experiment failed with return code %d", completed.returncode)
            if not args.continue_on_error:
                raise SystemExit(completed.returncode)

    if failures:
        logger.error("Finished with %d failed experiments", failures)
        raise SystemExit(1)
    logger.info("All experiments finished successfully")


if __name__ == "__main__":
    main()
