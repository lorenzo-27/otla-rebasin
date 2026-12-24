"""Hydra entry point for the experiments in the paper."""

from __future__ import annotations

import math
import uuid
from argparse import Namespace
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from .eval.datasets import VISION8_TASKS

OmegaConf.register_new_resolver("invocation_id", lambda: uuid.uuid4().hex[:12], use_cache=True)


def _table01_default(field: str, method: str, direction: str, matching: str) -> int:
    """Resolve the calibration and validation budgets before applying protocol overrides."""
    batch_size, alpha_max, patience = 32, 20, 10
    if method == "theseus":
        if matching == "random" and direction in {"b_to_l", "l_to_b"}:
            batch_size = 128
        elif matching == "kernel" and direction == "l_to_b":
            batch_size = 128
        elif matching == "nearest_depth":
            if direction == "l_to_b":
                batch_size = 64
            elif direction == "b_to_l":
                patience = 50
        elif matching == "block_extension" and direction == "b_to_l":
            alpha_max, patience = 10, 5
    elif method == "bico" and (
        matching == "block_extension"
        or (matching in {"random", "nearest_depth"} and direction != "b_to_h")
        or (matching == "kernel" and direction in {"l_to_b", "h_to_b"})
    ):
        alpha_max, patience = 10, 5
    return {"batch_size": batch_size, "alpha_max": alpha_max, "alpha_patience": patience}[field]


OmegaConf.register_new_resolver("table01_default", _table01_default)


def pipeline_config(cfg: dict, run_dir: Path) -> dict:
    experiment, direction = cfg["experiment"], cfg["direction"]
    method, matching = cfg["method"]["name"], cfg["matching"]["name"]
    p, runtime = cfg["protocol"], cfg["runtime"]
    if type(runtime["cpu_threads"]) is not int or runtime["cpu_threads"] < 1:
        raise ValueError("runtime.cpu_threads must be a positive integer.")
    for value, allowed in (
        (direction["name"], experiment["directions"]),
        (method, experiment["methods"]),
        (matching, experiment["matching"]),
    ):
        if value not in allowed:
            raise ValueError(f"{experiment['name']} allows {allowed}; got {value!r}.")
    if matching == "block_extension" and not direction["expansion"]:
        raise ValueError("Materialized Block Extension is available only for expansion.")
    for field in ("num_batches", "batch_size", "otla_max_rows"):
        if type(p[field]) is not int or p[field] <= 0:
            raise ValueError(f"protocol.{field} must be a positive integer.")
    if not math.isfinite(p["otla_reg"]) or p["otla_reg"] <= 0 or not 0 < p["otla_top_p"] <= 1:
        raise ValueError("Require otla_reg > 0 and 0 < otla_top_p <= 1.")
    if p["otla_cka_device"] not in ("cuda", "cpu"):
        raise ValueError("protocol.otla_cka_device must be cuda or cpu.")
    if type(p["kernel_size"]) is not int or p["kernel_size"] <= 0:
        raise ValueError("Require a positive kernel size.")
    if not 0 < p["val_fraction"] < 1 or p["alpha_patience"] < 0:
        raise ValueError("Require 0 < val_fraction < 1 and nonnegative alpha_patience.")
    if p["alpha_selection"] not in {"per_task", "cifar100"}:
        raise ValueError("Supported alpha selection modes are per_task and cifar100.")
    if cfg["logging"]["mode"] not in {"disabled", "offline", "online"}:
        raise ValueError("logging.mode must be disabled, offline or online.")

    language = direction["modality"] == "language"
    method_params = {
        "layer_matching": matching, "num_batches": p["num_batches"], "batch_size": p["batch_size"],
        "seed": p["seed"], "seq_align": "interpolate" if language else "interpolate2d",
        "show_progress": False, "verbose": False,
    }
    if not language:
        method_params.update(experiment=experiment["name"], direction=direction["name"])
    if matching == "otla":
        cap = p["otla_tokens_per_example"]
        if cap is not None and (type(cap) is not int or cap <= 0):
            raise ValueError("protocol.otla_tokens_per_example must be a positive integer or null.")
        method_params.update({key: p[key] for key in (
            "otla_tokens_per_example",
            "otla_reg", "otla_top_p", "otla_max_rows", "otla_cka_device", "otla_grouping",
        )})
    elif matching == "kernel":
        method_params.update(kernel_size=p["kernel_size"])

    alpha_search = p["alpha"] is None or isinstance(p["alpha"], list)
    if p["otla_grouping"] not in {"independent", "qkv"} or (p["otla_grouping"] == "qkv" and not language):
        raise ValueError("OTLA grouping must be independent, or qkv for language models.")
    block = {}
    if matching == "block_extension":
        cifar = p["alpha_selection"] == "cifar100"
        block = {
            "calibration_split": "val" if language else ("train" if cifar else "test"),
            "n_batches_act": p["num_batches"] if language else (1 if cifar else 2),
            "extension_strategy": "interpolate", "insertion_order": "bottom-top",
            "extension_density": "spread", "skip_ln_correction": direction["name"] != "b_to_h",
            "show_progress": False, "verbose": False,
        }
        for field in ("calibration_split", "n_batches_act", "skip_ln_correction"):
            if cfg["matching"].get(field) is not None:
                block[field] = cfg["matching"][field]
        if block["calibration_split"] not in {"train", "val", "test"}:
            raise ValueError("Block Extension requires a train, val or test calibration split.")
        if type(block["n_batches_act"]) is not int or block["n_batches_act"] < 1:
            raise ValueError("matching.n_batches_act must be a positive integer.")
        if type(block["skip_ln_correction"]) is not bool:
            raise ValueError("matching.skip_ln_correction must be a boolean.")
    logging = {
        **cfg["logging"],
        "use_wandb": cfg["logging"]["mode"] != "disabled",
        "local_log_dir": str(run_dir), "run_name": "results",
        "display_name": f"{experiment['name']}-{direction['name']}-{method}-{matching}-b{p['num_batches']}-s{p['seed']}",
        "group": experiment["name"],
        "tags": [*cfg["logging"]["tags"], direction["name"], method, matching],
    }
    common = {
        "experiment": experiment["name"], "direction": direction["name"], "matching": matching,
        "seed": p["seed"], "method": method, "method_params": method_params,
        "device": runtime["device"], "dtype": runtime["dtype"], "cpu_threads": runtime["cpu_threads"],
        "alpha_search": alpha_search, "alpha": 1.0 if p["alpha"] is None else p["alpha"],
        **{key: p[key] for key in ("alpha_min", "alpha_max", "alpha_step", "alpha_patience")},
        "block_extension_enabled": matching == "block_extension", "block_extension_params": block,
        "logging": logging,
    }
    if language:
        if p["alpha_selection"] != "per_task":
            raise ValueError("CIFAR-100 calibration is only available for Vision8.")
        common.update(
            source_model_name_or_path=direction["source"], target_model_name_or_path=direction["target"],
            tuned_bodies={"it": direction["tuned"]}, harness_tasks=["ifeval"], harness_num_fewshot=0,
            harness_batch_size=p["ifeval_batch_size"], harness_validation_count=p["ifeval_validation_count"],
            harness_test_samples=p["ifeval_test_samples"], eval_baselines=p["eval_baselines"],
            calibration_batch_size=p["batch_size"], calibration_max_length=p["calibration_max_length"],
            dtype=runtime["dtype"] or "bf16",
        )
    else:
        tasks = VISION8_TASKS if p["tasks"] == "all" else list(p["tasks"])
        if not tasks or not set(tasks) <= set(VISION8_TASKS):
            raise ValueError(f"protocol.tasks must be all or a list from {VISION8_TASKS}.")
        source_model, source_pretrained = direction["source"]
        target_model, target_pretrained = direction["target"]
        checkpoint_root = Path(cfg["checkpoints"]["root"]).expanduser().resolve()
        tuned_tasks = [*tasks, "CIFAR100"] if p["alpha_selection"] == "cifar100" else tasks
        # Theseus OTLA uses its own paired support loaders for Table 1.
        paired = experiment["name"] == "table01" and method == "theseus" and matching == "otla"
        common.update(
            suite="vision8", tasks=tasks, batch_size=128 if paired else p["batch_size"], num_workers=runtime["num_workers"],
            dataset_revisions=cfg["datasets"]["revisions"],
            val_fraction=p["val_fraction"], alpha_selection=p["alpha_selection"],
            source_clip_model=source_model, source_clip_pretrained=source_pretrained,
            target_clip_model=target_model, target_clip_pretrained=target_pretrained,
            tuned_ckpts={task: str(checkpoint_root / source_model / source_pretrained / task.lower() / "best.pt")
                         for task in tuned_tasks},
            cache_dir=str(Path(cfg["outputs"]["root"]).resolve() / "cache" / "zero_shot"),
        )
    return common


def execute(cfg: dict, run_dir: Path) -> None:
    from .io.utils import atomic_write_json

    resolved = pipeline_config(cfg, run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(str(run_dir / "resolved.json"), resolved)
    if cfg["runtime"]["dry_run"]:
        print(f"Resolved {resolved['experiment']} / {resolved['direction']} / {resolved['matching']} → {run_dir}")
        return

    operation = cfg["experiment"]["operation"]
    import platform
    import subprocess
    from importlib.metadata import PackageNotFoundError, version

    import torch

    from .run_logging import finish_with_error, start_run

    # FP32 reductions and decompositions in the alignment depend on the thread count.
    torch.set_num_threads(resolved["cpu_threads"])
    event_versions = {"python": platform.python_version(), "cpu_threads": torch.get_num_threads()}
    for package in ("torch", "torchvision", "open_clip_torch", "transformers", "datasets", "lm-eval", "langdetect", "nltk"):
        try:
            event_versions[package] = version(package)
        except PackageNotFoundError:
            continue
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        git_sha = None
    event_versions["git_sha"] = git_sha

    logger = start_run(
        entrypoint=cfg["direction"]["modality"], logging_cfg=resolved["logging"],
        metadata={"resolved_config": resolved, "environment": event_versions}, summary_path=run_dir / "results.json",
    )
    try:
        if operation == "baselines":
            from .eval.vision_finetuned import MODELS, run

            direction = cfg["direction"]
            models = [name for name, model in MODELS.items()
                      if list(model) in (direction["source"], direction["target"])]
            rows = run(Namespace(
                models=models, suite="vision8", tasks=resolved["tasks"],
                checkpoint_root=Path(cfg["checkpoints"]["root"]), output_dir=run_dir / "baselines",
                device=resolved["device"], batch_size=resolved["batch_size"], num_workers=resolved["num_workers"],
                split="test", val_fraction=resolved["val_fraction"], seed=resolved["seed"], dry_run=False,
            ))
            logger.log_summary({"baselines": rows})
        elif cfg["direction"]["modality"] == "language":
            from importlib.util import find_spec

            if find_spec("lm_eval") is None:
                raise RuntimeError(
                    "Language experiments require LM Evaluation Harness. "
                    "Run with 'uv run --extra language otla-rebasin ...'."
                )
            from .eval.llm_rebase import run

            run(resolved, run_logger=logger)
        else:
            from .eval.vision_rebase import run

            missing = [path for path in resolved["tuned_ckpts"].values() if not Path(path).is_file()]
            if missing:
                raise FileNotFoundError("Missing source checkpoints:\n" + "\n".join(missing))
            run(resolved, run_logger=logger)
        logger.finish("success")
    except Exception as exc:
        finish_with_error(logger, exc)
        raise


@hydra.main(version_base="1.3", config_path="pkg://otla_rebasin.configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_dir = Path(HydraConfig.get().runtime.output_dir).resolve()
    execute(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True), run_dir)


if __name__ == "__main__":
    main()
