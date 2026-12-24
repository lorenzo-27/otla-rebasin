"""Evaluate task-specific full OpenCLIP checkpoints without running rebase."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import torch

from ..data.templates import get_templates
from ..data.vision_loaders import build_vision_loaders, load_hf_splits
from ..io.ckpt import align_to_base_keys, load_ckpt
from ..io.utils import atomic_write_json
from ..models.openclip_classifier import OpenClipBuildConfig, OpenClipClassifier
from ..utils.memory import reclaim_process_memory
from .datasets.vision8 import SUITES

MODELS = {
    "vit_b16_laion": ("ViT-B-16", "laion2b_s34b_b88k"),
    "vit_b16_datacomp": ("ViT-B-16", "datacomp_xl_s13b_b90k"),
    "vit_l14_datacomp": ("ViT-L-14", "datacomp_xl_s13b_b90k"),
    "vit_h14_laion": ("ViT-H-14", "laion2b_s32b_b79k"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--suite", choices=SUITES, default="vision8")
    parser.add_argument("--tasks", nargs="+", default=["all"], help="Suite task names; default: all")
    parser.add_argument("--checkpoint-root", type=Path, default=Path("src/checkpoints/theseus/models/checkpoints"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/vision_finetuned"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=89)
    parser.add_argument("--dry-run", action="store_true", help="Check checkpoint paths without loading models/data")
    return parser


def evaluation_jobs(args: argparse.Namespace) -> list[dict]:
    suite = SUITES[args.suite]
    tasks = list(suite.tasks) if args.tasks == ["all"] else list(dict.fromkeys(args.tasks))
    unknown = set(tasks) - set(suite.tasks)
    if unknown:
        raise ValueError(f"Tasks outside {args.suite}: {sorted(unknown)}")
    if not 0 < args.val_fraction < 1:
        raise ValueError("--val-fraction must be between 0 and 1")
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("--batch-size must be positive and --num-workers nonnegative")
    jobs = []
    for model_id in dict.fromkeys(args.models):
        model, pretrained = MODELS[model_id]
        for task in tasks:
            checkpoint = args.checkpoint_root.expanduser() / model / pretrained / task.lower() / "best.pt"
            jobs.append(
                dict(model_id=model_id, model=model, pretrained=pretrained, task=task, checkpoint=str(checkpoint))
            )
    missing = [job["checkpoint"] for job in jobs if not Path(job["checkpoint"]).is_file()]
    if missing:
        raise FileNotFoundError("Missing checkpoints:\n" + "\n".join(missing))
    return jobs


def load_full_checkpoint(model: torch.nn.Module, checkpoint: str) -> None:
    """Require all model tensors, so successive tasks cannot inherit previous weights."""
    base = model.state_dict()
    aligned = align_to_base_keys(load_ckpt(checkpoint), base)
    missing = sorted(set(base) - set(aligned))
    if missing:
        raise ValueError(
            f"Incomplete/incompatible full checkpoint {checkpoint}: "
            f"{len(missing)} missing or wrong-shaped tensors (first 10: {missing[:10]}). "
            "This evaluator requires full OpenCLIP checkpoints, not adapters or task vectors."
        )
    model.load_state_dict(aligned, strict=True)


def write_results(args: argparse.Namespace, jobs: list[dict], rows: list[dict]) -> None:
    means = {}
    for model_id in dict.fromkeys(job["model_id"] for job in jobs):
        scores = [row["finetuned_top1"] for row in rows if row["model_id"] == model_id]
        expected = sum(job["model_id"] == model_id for job in jobs)
        means[model_id] = dict(
            completed_tasks=len(scores),
            expected_tasks=expected,
            mean_top1=sum(scores) / len(scores) if scores else None,
        )
    report = dict(
        suite=args.suite,
        split=args.split,
        seed=args.seed,
        val_fraction=args.val_fraction,
        batch_size=args.batch_size,
        device=args.device,
        dtype="fp32",
        text_features="zero_shot_task_templates",
        classnames="raw",
        accuracy_units="fraction",
        complete=len(rows) == len(jobs),
        jobs=jobs,
        results=rows,
        summary=means,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(str(args.output_dir / "results.json"), report)
    csv_path = args.output_dir / "results.csv"
    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model_id",
                "model",
                "pretrained",
                "task",
                "checkpoint",
                "split",
                "num_examples",
                "finetuned_top1",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(csv_path)


def run(args: argparse.Namespace) -> list[dict]:
    jobs = evaluation_jobs(args)
    for job in jobs:
        print(f"{job['model_id']} / {job['task']}: {job['checkpoint']}", flush=True)
    if args.dry_run:
        print(f"Validated {len(jobs)} checkpoints.")
        return []

    rows: list[dict] = []
    write_results(args, jobs, rows)
    suite = SUITES[args.suite]
    for model_id in dict.fromkeys(job["model_id"] for job in jobs):
        model_name, pretrained = MODELS[model_id]
        cfg = OpenClipBuildConfig(model_name=model_name, pretrained=pretrained, device=args.device, dtype="fp32")
        clf = OpenClipClassifier.build(cfg)
        for job in (job for job in jobs if job["model_id"] == model_id):
            task = job["task"]
            hf_path, hf_config, split_map = suite.resolver(task)
            hf_ds = load_hf_splits(hf_path, config=hf_config, requested_splits=tuple(dict.fromkeys(split_map.values())))
            loaders = build_vision_loaders(
                hf_ds=hf_ds,
                hf_path=hf_path,
                preprocess=clf.preprocess,
                ft_epochs=1,
                split_map=split_map,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                pin_memory=args.device.startswith("cuda"),
                val_fraction=args.val_fraction,
                seed=args.seed,
            )
            loader = getattr(loaders, args.split)
            if len(loader.dataset) == 0:
                raise ValueError(f"Empty evaluation dataset for {task}")
            load_full_checkpoint(clf.model, job["checkpoint"])
            # Recompute from the current checkpoint's text tower, never reuse another task's cache.
            clf.eval()
            clf.build_zeroshot_text_features(
                list(loaders.classnames),
                replace(cfg, prompt_templates=get_templates(task)),
                cache_dir=None,
                force_rebuild=True,
            )
            score = float(clf.top1(loader, device=args.device))
            rows.append(dict(**job, split=args.split, num_examples=len(loader.dataset), finetuned_top1=score))
            write_results(args, jobs, rows)
            print(f"{model_id} / {task}: finetuned top-1 = {100 * score:.2f}%", flush=True)
            del loaders, loader, hf_ds
        del clf
        reclaim_process_memory()
    return rows


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
