from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch

from otla_rebasin.utils.helpers import parse_csv
from otla_rebasin.utils.memory import reclaim_process_memory

from ..alpha_search import PerTaskAlphaTracker, alpha_grid, average_scores
from ..data.templates import get_templates
from ..data.vision_loaders import build_vision_loaders, load_hf_splits
from ..eval.utils import (
    eval_task_top1,
    humanize,
    to_cpu_fp32,
)
from ..io.ckpt import align_to_base_keys, load_ckpt, load_into_model
from ..models.openclip_classifier import OpenClipBuildConfig, OpenClipClassifier
from ..rebase import get_method
from ..rebase.runtime import format_rebase_method_label, resolve_rebase_method_config
from ..run_logging import default_summary_path, finish_with_error, merge_logging_config, start_run
from ..task_vectors import TaskVector, axpy_state_dict
from .block_extension import resolve_block_extension_config, run_block_extension, select_loader
from .datasets.vision8 import SUITES
from .print_utils import pretty_print_task_accuracies


def _visual_only_filter(k: str, v: torch.Tensor) -> bool:
    if not v.is_floating_point():
        return False
    if ".aligner." in k:
        return False
    return k.startswith("visual.")


def _scale_delta(delta_sd: dict[str, torch.Tensor], weight: float) -> dict[str, torch.Tensor]:
    w = float(weight)
    if w == 1.0:
        return delta_sd
    return {k: (v * w) for k, v in delta_sd.items()}


def _base_state_snapshot(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    # .cpu().float() can retain model storage on CPU. Subsequent checkpoint
    # loads must not change the base against which every alpha is evaluated.
    return {key: value.detach().to(device="cpu", dtype=torch.float32, copy=True) for key, value in sd.items()}


def _check_untransported_compatibility(
    base_sd: dict[str, torch.Tensor],
    delta_sd: dict[str, torch.Tensor],
) -> tuple[bool, list[str]]:
    issues: list[str] = []
    for k, d in delta_sd.items():
        b = base_sd.get(k)
        if b is None:
            issues.append(f"{k}: missing in target base")
            continue
        if tuple(d.shape) != tuple(b.shape):
            issues.append(f"{k}: delta shape {tuple(d.shape)} != target shape {tuple(b.shape)}")
    return (len(issues) == 0), issues


def _norm_acc(result_acc: float, baseline_acc: float) -> float:
    baseline_acc = float(baseline_acc)
    if baseline_acc != baseline_acc or baseline_acc <= 0.0:
        return float("nan")
    return float(result_acc) / baseline_acc


def _average_defined(values: list[float]) -> float:
    defined = [float(v) for v in values if float(v) == float(v)]
    return average_scores(defined) if defined else float("nan")


def _result_summary_by_task(
    *,
    per_task: list[dict[str, Any]],
    baseline_accs: list[float],
    rebased_accs: list[float],
) -> dict[str, Any]:
    norm_accs = [_norm_acc(r, b) for r, b in zip(rebased_accs, baseline_accs, strict=True)]
    return {
        "per_task_baseline": {item["task"]: float(baseline_accs[i]) for i, item in enumerate(per_task)},
        "per_task_rebased": {item["task"]: float(rebased_accs[i]) for i, item in enumerate(per_task)},
        "per_task_norm": {item["task"]: float(norm_accs[i]) for i, item in enumerate(per_task)},
        "avg_rebased": float(sum(rebased_accs) / len(rebased_accs)),
        "avg_norm": float(sum(norm_accs) / len(norm_accs)),
    }


def run(cfg: dict[str, Any], *, run_logger=None) -> dict[str, Any]:
    owns_logger = run_logger is None
    cfg = dict(cfg)
    logging_cfg = merge_logging_config(cfg.get("logging", {}), {})
    try:
        matching = (cfg.get("method_params") or {}).get("layer_matching")
        if matching == "block_extension":
            cfg["block_extension_enabled"] = True
        cfg.setdefault("block_extension_enabled", False)

        method_name, method_params = resolve_rebase_method_config(cfg)
        method = get_method(method_name)
        method_label = format_rebase_method_label(method_name, method_params)
        block_extension_enabled, block_extension_cfg = resolve_block_extension_config(cfg)
        theseus_like_method = method_name == "theseus"
        bico_mode = method_name == "bico"
        strict_load = bool(cfg.get("strict_load", False))
        device = str(cfg.get("device", "cuda"))

        alpha_search = bool(cfg.get("alpha_search", False))
        alpha_patience_raw = cfg.get("alpha_patience", 0)
        alpha_patience = int(alpha_patience_raw) if alpha_patience_raw is not None else 0
        if alpha_patience < 0:
            raise ValueError("alpha_patience must be >= 0")

        alphas = alpha_grid(cfg)

        alpha_selection = str(cfg.get("alpha_selection", "shared")).strip().lower()
        if alpha_selection not in {"shared", "per_task", "cifar100"}:
            raise ValueError("alpha_selection must be one of: shared, per_task, cifar100")

        positive_alphas = [float(alpha) for alpha in alphas if float(alpha) > 0.0]
        if alpha_search and not positive_alphas:
            raise ValueError("alpha_search requires at least one alpha > 0.")

        suite_name = cfg.get("suite", "vision8")
        if suite_name not in SUITES:
            raise ValueError(f"Unknown suite '{suite_name}'. Available: {sorted(SUITES)}")
        suite = SUITES[suite_name]

        tasks_arg = cfg.get("tasks", "all")
        if tasks_arg == "all":
            tasks = list(suite.tasks)
        else:
            tasks = parse_csv(tasks_arg) if isinstance(tasks_arg, str) else list(tasks_arg)
            bad = [t for t in tasks if t not in suite.tasks]
            if bad:
                raise ValueError(f"Unknown tasks: {bad}. Allowed: {sorted(suite.tasks)}")

        # The extra checkpoint follows the same transport pipeline, but never
        # becomes an extra inference task or contributes to the suite mean.
        use_cifar100_validation = alpha_selection == "cifar100"
        transport_tasks = list(tasks)
        if use_cifar100_validation and "CIFAR100" not in transport_tasks:
            transport_tasks.append("CIFAR100")

        tuned_by_task = cfg.get("tuned_ckpts")
        if not isinstance(tuned_by_task, dict) or not tuned_by_task:
            raise ValueError("Provide 'tuned_ckpts' as a mapping from task names to tuned checkpoint paths.")
        required_checkpoints = list(transport_tasks)
        missing_ckpts = [task for task in required_checkpoints if not tuned_by_task.get(task)]
        if missing_ckpts:
            message = f"Missing tuned_ckpts for tasks: {missing_ckpts}."
            if use_cifar100_validation:
                message += " alpha_selection='cifar100' also requires a source-model CIFAR100 checkpoint."
            raise ValueError(message)

        run_summary_path = default_summary_path(
            entrypoint="eval.vision_rebase",
            logging_cfg=logging_cfg,
        )
        run_logger = run_logger or start_run(
            entrypoint="eval.vision_rebase",
            logging_cfg=logging_cfg,
            summary_path=run_summary_path,
            metadata={
                "resolved_config": cfg,
                "suite": suite_name,
                "tasks": tasks,
                "summary_path": str(run_summary_path),
            },
        )

        merge_weights = cfg.get("weights", None)
        if merge_weights is None:
            merge_weights = [1.0] * len(tasks)
        merge_weights = [float(w) for w in merge_weights]
        if len(merge_weights) != len(tasks):
            raise ValueError("weights must contain one value per inference task; exclude the extra CIFAR100 checkpoint.")

        source_cfg = OpenClipBuildConfig(
            model_name=cfg.get("source_clip_model", "ViT-B-32"),
            pretrained=cfg.get("source_clip_pretrained", "openai"),
            device=device,
            dtype=cfg.get("dtype", None),
        )
        target_cfg = OpenClipBuildConfig(
            model_name=cfg.get("target_clip_model", "ViT-B-32"),
            pretrained=cfg.get("target_clip_pretrained", "laion2b_s34b_b79k"),
            device=device,
            dtype=cfg.get("dtype", None),
        )

        print(f"Source model (A): {source_cfg.model_name} / {source_cfg.pretrained}")
        print(f"Target model (B): {target_cfg.model_name} / {target_cfg.pretrained}")

        clf_source = OpenClipClassifier.build(source_cfg)
        clf_target = OpenClipClassifier.build(target_cfg)

        source_depth = int(len(clf_source.model.visual.transformer.resblocks))
        target_depth = int(len(clf_target.model.visual.transformer.resblocks))
        run_block_extension_prestep = bool(
            block_extension_enabled and source_depth < target_depth
        )
        if block_extension_enabled and source_depth > target_depth:
            raise ValueError(
                "Block extension preprocess only supports growing the smaller source network. "
                f"Got source depth {source_depth} > target depth {target_depth}."
            )
        source_base_sd = _base_state_snapshot(clf_source.model.state_dict())
        target_base_sd = _base_state_snapshot(clf_target.model.state_dict())

        use_humanized_classnames = not bool(cfg.get("no_humanize", True))
        print(f"Classname mode: {'humanized' if use_humanized_classnames else 'raw'}")
        print(f"Rebase method: {method_label}")

        per_task: list[dict[str, Any]] = []
        transported_deltas: list[dict[str, torch.Tensor]] = []
        original_deltas: list[dict[str, torch.Tensor]] = []
        data_sources: dict[str, Any] = {}


        for task in transport_tasks:
            hf_path, hf_config, split_map = suite.resolver(task)
            revision = cfg.get("dataset_revisions", {}).get(task)
            options = {"revision": revision} if revision is not None else {}
            hf_ds = load_hf_splits(
                hf_path, config=hf_config, requested_splits=tuple(dict.fromkeys(split_map.values())), **options,
            )
            data_sources[task] = {
                "dataset": hf_path, "config": hf_config, "revision": revision,
                "split_fingerprints": {
                    split: getattr(data, "_fingerprint", None)
                    for split, data in (hf_ds.items() if hasattr(hf_ds, "items") else ())
                },
            }

            # Native Theseus iterates two shuffled loaders for CKA. Give
            # them successive draws from a per-task RNG so that multiruns
            # and task subsets do not change either order.
            train_generator = torch.Generator().manual_seed(int(method_params.get("seed", 0)))
            loaders = build_vision_loaders(
                hf_ds=hf_ds,
                hf_path=hf_path,
                preprocess=clf_target.preprocess,
                train_generator=train_generator,
                ft_epochs=1,
                split_map=split_map,
                batch_size=int(cfg.get("batch_size", 128)),
                num_workers=int(cfg.get("num_workers", 6)),
                pin_memory=True,
                val_fraction=float(cfg.get("val_fraction", 0.1)),
                seed=int(cfg.get("seed", 42)),
            )

            classnames = list(loaders.classnames)
            if use_humanized_classnames:
                classnames = [humanize(c) for c in classnames]

            templates = get_templates(task)
            if not templates:
                raise ValueError(f"get_templates('{task}') returned empty list")

            build_cfg_task = OpenClipBuildConfig(
                model_name=target_cfg.model_name,
                pretrained=target_cfg.pretrained,
                device=target_cfg.device,
                dtype=target_cfg.dtype,
                prompt_templates=templates,
            )
            source_build_cfg_task = OpenClipBuildConfig(
                model_name=source_cfg.model_name,
                pretrained=source_cfg.pretrained,
                device=source_cfg.device,
                dtype=source_cfg.dtype,
                prompt_templates=templates,
            )

            per_task.append(
                {
                    "task": task,
                    "loaders": loaders,
                    "classnames": classnames,
                    "build_cfg_task": build_cfg_task,
                    "hf_path": hf_path,
                }
            )

            source_loaders = build_vision_loaders(
                hf_ds=hf_ds,
                hf_path=hf_path,
                preprocess=clf_source.preprocess,
                train_generator=train_generator,
                ft_epochs=1,
                split_map=split_map,
                batch_size=int(cfg.get("batch_size", 128)),
                num_workers=int(cfg.get("num_workers", 6)),
                pin_memory=True,
                val_fraction=float(cfg.get("val_fraction", 0.1)),
                seed=int(cfg.get("seed", 42)),
            )

            task_source_base_sd = source_base_sd

            source_base_model_task: torch.nn.Module | None = None
            source_ft_model_task: torch.nn.Module | None = None
            if run_block_extension_prestep:
                source_base_model_task = deepcopy(clf_source.model)
                source_ft_model_task = deepcopy(clf_source.model)
                load_into_model(source_base_model_task, source_base_sd, strict=False)
                load_into_model(source_ft_model_task, source_base_sd, strict=False)

            if run_block_extension_prestep:
                if source_loaders is None:
                    raise ValueError("Block extension preprocess requires source_loaders for calibration.")
                if source_base_model_task is None or source_ft_model_task is None:
                    raise RuntimeError("Block extension preprocess expected initialized source task models.")

                load_into_model(source_ft_model_task, load_ckpt(str(tuned_by_task[task])), strict=False)

                calibration_loader = select_loader(
                    block_extension_cfg.calibration_split,
                    train_loader=source_loaders.train,
                    test_loader=source_loaders.test,
                    val_loader=source_loaders.val,
                )
                final_depth = run_block_extension(
                    source_base_model=source_base_model_task,
                    source_ft_model=source_ft_model_task,
                    calibration_loader=calibration_loader,
                    target_layers_total=target_depth,
                    config=block_extension_cfg,
                    device=device,
                )
                if final_depth != target_depth:
                    raise RuntimeError(
                        f"Block extension preprocess failed for task '{task}': "
                        f"final_depth={final_depth}, expected={target_depth}."
                    )

                task_source_base_sd = to_cpu_fp32({k: v for k, v in source_base_model_task.state_dict().items()})
                task_source_ft_sd = to_cpu_fp32({k: v for k, v in source_ft_model_task.state_dict().items()})
                task_delta = TaskVector.from_checkpoints(
                    task_source_base_sd,
                    task_source_ft_sd,
                    strict=False,
                    key_filter=_visual_only_filter,
                ).delta

            if not run_block_extension_prestep:
                ckpt_path = str(tuned_by_task[task])
                sd = load_ckpt(ckpt_path)
                aligned = align_to_base_keys(sd, source_base_sd)
                if not aligned:
                    raise ValueError(
                        f"No tensors from tuned checkpoint aligned to source base keys for task '{task}': {ckpt_path}. "
                    )
                tuned_sd = to_cpu_fp32(aligned)
                task_delta = TaskVector.from_checkpoints(
                    source_base_sd,
                    tuned_sd,
                    strict=False,
                    key_filter=_visual_only_filter,
                ).delta

                n_keys = len(tuned_sd)
                print(f"Loaded tuned checkpoint for '{task}' ({n_keys} keys)")
            print(f"\n--- Transporting '{task}' with method '{method.name}' ---")

            if theseus_like_method:
                if run_block_extension_prestep and source_base_model_task is not None:
                    source_model_for_theseus = source_base_model_task
                else:
                    source_model_for_theseus = deepcopy(clf_source.model)
                target_model_for_theseus = deepcopy(clf_target.model)
                load_into_model(source_model_for_theseus, task_source_base_sd, strict=False)
                load_into_model(target_model_for_theseus, target_base_sd, strict=False)

                theseus_prepare_params = dict(method_params)
                prepared = method.prepare(
                    source_model=source_model_for_theseus,
                    target_model=target_model_for_theseus,
                    source_dataloader=source_loaders.train,
                    target_dataloader=loaders.train,
                    target_base=target_base_sd,
                    delta=task_delta,
                    device=device,
                    **theseus_prepare_params,
                )
            elif bico_mode:
                if source_loaders is None:
                    raise ValueError("BiCo requires source_loaders for calibration.")

                from ..models.grad_recipes import clip_contrastive_recipe

                if run_block_extension_prestep and source_base_model_task is not None:
                    source_model_for_bico = source_base_model_task
                else:
                    source_model_for_bico = deepcopy(clf_source.model)
                    load_into_model(source_model_for_bico, task_source_base_sd, strict=False)
                target_model_for_bico = deepcopy(clf_target.model)
                load_into_model(target_model_for_bico, target_base_sd, strict=False)

                source_recipe = clip_contrastive_recipe(
                    clf_source, classnames, source_build_cfg_task, device=device
                )
                target_recipe = clip_contrastive_recipe(
                    clf_target, classnames, build_cfg_task, device=device
                )
                bico_prepare_params = dict(method_params)
                prepared = method.prepare(
                    source_model=source_model_for_bico,
                    target_model=target_model_for_bico,
                    source_dataloader=source_loaders.train,
                    target_dataloader=loaders.train,
                    source_recipe=source_recipe,
                    target_recipe=target_recipe,
                    target_base=target_base_sd,
                    delta=task_delta,
                    device=device,
                    **bico_prepare_params,
                )
                del source_model_for_bico, target_model_for_bico, source_recipe, target_recipe
            transported_delta = method.transport(
                source_base=task_source_base_sd,
                target_base=target_base_sd,
                delta=task_delta,
                strict=strict_load,
                prepared=prepared,
                **method_params,
            )
            transported_deltas.append(transported_delta)
            original_deltas.append(task_delta)
            print(f"  {task}: transported delta computed for {len(transported_delta)} params")
            transport_metrics = {f"rebase/{task}/transported_param_count": float(len(transported_delta))}
            run_logger.log_event(
                "transport_task_end",
                metrics=transport_metrics,
                context={
                    "task": task, "method": method.name,
                },
            )

            # Assignment to prepared on the next iteration would otherwise
            # retain all previous maps throughout the next prepare call.
            del prepared, source_loaders
            if theseus_like_method:
                del source_model_for_theseus, target_model_for_theseus
                del source_base_model_task, source_ft_model_task
            memory_metrics = reclaim_process_memory()
            print(f"  {task}: memory after {method.name} cleanup {memory_metrics}")
            run_logger.log_event(
                "transport_task_cleanup",
                metrics={f"rebase/{task}/memory/{key}": value for key, value in memory_metrics.items()},
                context={"task": task, "method": method.name},
            )


        cifar100_item = None
        cifar100_delta = None
        cifar100_original_delta = None
        if use_cifar100_validation:
            cifar100_idx = next(i for i, item in enumerate(per_task) if item["task"] == "CIFAR100")
            cifar100_item = per_task[cifar100_idx]
            cifar100_delta = transported_deltas[cifar100_idx]
            cifar100_original_delta = original_deltas[cifar100_idx]
            if "CIFAR100" not in tasks:
                per_task.pop(cifar100_idx)
                transported_deltas.pop(cifar100_idx)
                original_deltas.pop(cifar100_idx)

        rebased_deltas = [_scale_delta(d, w) for d, w in zip(transported_deltas, merge_weights, strict=True)]
        untransported_deltas = [_scale_delta(d, w) for d, w in zip(original_deltas, merge_weights, strict=True)]
        print(f"Prepared {len(tasks)} transported deltas (task-independent alpha mode)")

        can_eval_untransported_by_task: list[bool] = []
        for task_name, delta_sd in zip(tasks, untransported_deltas, strict=True):
            enabled, issues = _check_untransported_compatibility(target_base_sd, delta_sd)
            can_eval_untransported_by_task.append(enabled)
            if enabled:
                print(f"Untransported baseline for '{task_name}': enabled.")
            else:
                print(f"Untransported baseline for '{task_name}': skipped (incompatible with target model).")
                for msg in issues[:3]:
                    print(f"  - {msg}")
                if len(issues) > 3:
                    print(f"  - ... and {len(issues) - 3} more incompatibilities")

        def _eval_task(item: dict[str, Any], split: str) -> float:
            return float(
                eval_task_top1(
                    clf=clf_target,
                    loaders=item["loaders"],
                    classnames=list(item["classnames"]),
                    build_cfg_task=item["build_cfg_task"],
                    device=device,
                    split=split,
                    cache_dir=cfg.get("cache_dir", "outputs/cache/zero_shot"),
                )
            )

        def _eval_all_tasks(split: str) -> list[float]:
            return [_eval_task(item, split) for item in per_task]

        if all(can_eval_untransported_by_task):
            baseline_label = "untransported"
        elif any(can_eval_untransported_by_task):
            baseline_label = "mixed_baseline"
        else:
            baseline_label = "target_zeroshot"
        result_label = "rebased"
        task_col = max(max((len(str(item["task"])) for item in per_task), default=4), len("task"), len("avg"))
        metric_col = max(12, len(baseline_label) + 2, len(result_label) + 2, len("norm") + 2)

        baseline_cache_zeroshot: dict[str, list[float]] = {}

        if baseline_label == "untransported":
            print("Using untransported baseline evaluation for all tasks.")
        elif baseline_label == "mixed_baseline":
            print("Using mixed baseline evaluation: untransported where compatible, target zeroshot otherwise.")
        else:
            print("Using target zeroshot baseline for all tasks.")

        def _load_into_target_model(sd: dict[str, torch.Tensor]) -> None:
            load_into_model(clf_target.model, sd, strict=strict_load)

        def _eval_zeroshot_all_tasks(split: str) -> list[float]:
            if split not in baseline_cache_zeroshot:
                _load_into_target_model(target_base_sd)
                baseline_cache_zeroshot[split] = _eval_all_tasks(split)
            return list(baseline_cache_zeroshot[split])

        def _eval_baseline_task(split: str, idx: int, alpha: float) -> float:
            if can_eval_untransported_by_task[idx]:
                baseline_sd = axpy_state_dict(target_base_sd, untransported_deltas[idx], alpha=float(alpha))
                _load_into_target_model(baseline_sd)
                del baseline_sd
                return _eval_task(per_task[idx], split)
            return _eval_zeroshot_all_tasks(split)[idx]

        def _eval_baseline_task_indices(split: str, indices: list[int], alpha: float) -> dict[int, float]:
            return {idx: _eval_baseline_task(split, idx, alpha) for idx in indices}

        def _eval_rebased_task_indices(split: str, indices: list[int], alpha: float) -> dict[int, float]:
            out: dict[int, float] = {}
            for idx in indices:
                rebase_sd_task = axpy_state_dict(target_base_sd, rebased_deltas[idx], alpha=float(alpha))
                _load_into_target_model(rebase_sd_task)
                del rebase_sd_task
                out[idx] = _eval_task(per_task[idx], split)
            return out

        validation_per_task = per_task
        alpha_validation = None
        if use_cifar100_validation:
            validation_per_task = [cifar100_item]
            tracker = PerTaskAlphaTracker(
                task_names=["CIFAR100"],
                initial_alpha=float(positive_alphas[0] if positive_alphas else alphas[0]),
                patience=alpha_patience,
            )
            can_eval_cifar100_original, _ = _check_untransported_compatibility(
                target_base_sd, cifar100_original_delta,
            )
            cifar100_baseline_label = "untransported" if can_eval_cifar100_original else "target_zeroshot"
            cifar100_zeroshot = None
            sweep_results = []
            for alpha in alphas:
                print(f"\n=== alpha {alpha:.3f} — {method_label} (split: val, mode: cifar100) ===")
                if can_eval_cifar100_original:
                    state = axpy_state_dict(target_base_sd, cifar100_original_delta, alpha=float(alpha))
                    _load_into_target_model(state)
                    del state
                    baseline_acc = _eval_task(cifar100_item, "val")
                else:
                    if cifar100_zeroshot is None:
                        _load_into_target_model(target_base_sd)
                        cifar100_zeroshot = _eval_task(cifar100_item, "val")
                    baseline_acc = cifar100_zeroshot

                state = axpy_state_dict(target_base_sd, cifar100_delta, alpha=float(alpha))
                _load_into_target_model(state)
                del state
                rebase_acc = _eval_task(cifar100_item, "val")
                print(f"  CIFAR100: baseline={baseline_acc:.6f} rebased={rebase_acc:.6f}")
                sweep_results.append({"alpha": float(alpha), "baseline_acc": baseline_acc, "rebase_acc": rebase_acc})
                run_logger.log_event(
                    "alpha_eval_end",
                    metrics={
                        "alpha/value": float(alpha),
                        "alpha/avg_acc": rebase_acc,
                        "alpha/cifar100_acc": rebase_acc,
                        "alpha/avg_norm_acc": _norm_acc(rebase_acc, baseline_acc),
                    },
                    context={
                        "alpha_selection": "cifar100",
                        "validation_task": "CIFAR100",
                        "baseline_label": cifar100_baseline_label,
                        "per_task_baseline": {"CIFAR100": baseline_acc},
                        "per_task_rebased": {"CIFAR100": rebase_acc},
                    },
                )
                # Preserve the existing search convention: alpha=0 is a
                # diagnostic point. A fixed alpha, including zero, is honored.
                if not alpha_search or float(alpha) > 0.0:
                    tracker.update(alpha=float(alpha), indices=[0], baseline_accs=[baseline_acc], rebase_accs=[rebase_acc])
                    if not tracker.active_indices():
                        break

            best_alpha = float(tracker.best_alpha[0])
            baseline_val_accs = list(tracker.best_baseline_acc)
            rebase_val_accs = list(tracker.best_rebase_acc)
            alpha_validation = {
                "task": "CIFAR100",
                "split": "val",
                "hf_path": cifar100_item["hf_path"],
                "checkpoint": str(tuned_by_task["CIFAR100"]),
                "sizes": getattr(cifar100_item["loaders"], "sizes", {}),
                "loader_meta": getattr(cifar100_item["loaders"], "meta", {}),
                "best_alpha": best_alpha,
                "best_accuracy": rebase_val_accs[0],
                "baseline_label": cifar100_baseline_label,
                "sweep": sweep_results,
            }
            run_logger.log_event(
                "alpha_selection_end",
                metrics={"alpha/selected": best_alpha, "alpha/cifar100_best_acc": rebase_val_accs[0]},
                context={"validation_task": "CIFAR100", "inference_tasks": tasks},
            )
            print(f"\nCIFAR100 selected alpha={best_alpha:.3f}; applying it to all {len(tasks)} inference tasks.")
            all_indices = list(range(len(per_task)))
            baseline_test_by_idx = _eval_baseline_task_indices("test", all_indices, best_alpha)
            rebase_test_by_idx = _eval_rebased_task_indices("test", all_indices, best_alpha)
            baseline_test_accs = [baseline_test_by_idx[i] for i in all_indices]
            rebase_test_accs = [rebase_test_by_idx[i] for i in all_indices]
            selected_alpha_by_task = [best_alpha] * len(per_task)

        elif alpha_selection == "shared":
            best_rebase_avg = float("-inf")
            best_alpha = float(positive_alphas[0] if positive_alphas else alphas[0])
            sweep_results: list[dict[str, Any]] = []
            shared_bad_steps = 0

            for alpha in alphas:
                print(f"\n=== alpha {alpha:.3f} — {method_label} (split: val, mode: shared) ===")

                idxs = list(range(len(per_task)))
                baseline_by_idx = _eval_baseline_task_indices("val", idxs, float(alpha))
                rebase_by_idx = _eval_rebased_task_indices("val", idxs, float(alpha))
                baseline_accs = [baseline_by_idx[i] for i in idxs]
                rebase_accs = [rebase_by_idx[i] for i in idxs]

                print(
                    f"  {'task':<{task_col}}  {baseline_label:>{metric_col}}  {result_label:>{metric_col}}  {'norm':>{metric_col}}"
                )
                print(f"  {'-' * task_col}  {'-' * metric_col}  {'-' * metric_col}  {'-' * metric_col}")
                for i, item in enumerate(per_task):
                    task_name = item["task"]
                    baseline_acc = baseline_accs[i]
                    rebase_acc = rebase_accs[i]
                    norm = _norm_acc(rebase_acc, baseline_acc)
                    print(
                        f"  {task_name:<{task_col}}  {baseline_acc:>{metric_col}.6f}  {rebase_acc:>{metric_col}.6f}  {norm:>{metric_col}.6f}"
                    )

                avg_rebase = average_scores(rebase_accs)
                avg_baseline = _average_defined(baseline_accs)
                avg_norm = _average_defined([_norm_acc(r, b) for r, b in zip(rebase_accs, baseline_accs, strict=True)])
                print(f"  {'-' * task_col}  {'-' * metric_col}  {'-' * metric_col}  {'-' * metric_col}")
                print(
                    f"  {'avg':<{task_col}}  {avg_baseline:>{metric_col}.6f}  {avg_rebase:>{metric_col}.6f}  {avg_norm:>{metric_col}.6f}"
                )

                sweep_results.append(
                    {
                        "alpha": float(alpha),
                        "baseline_accs": baseline_accs,
                        "rebase_accs": rebase_accs,
                    }
                )
                run_logger.log_event(
                    "alpha_eval_end",
                    metrics={
                        "alpha/value": float(alpha),
                        "alpha/avg_acc": float(avg_rebase),
                        "alpha/avg_norm_acc": float(avg_norm),
                    },
                    context={
                        "baseline_label": baseline_label,
                        "per_task_baseline": {item["task"]: float(baseline_accs[i]) for i, item in enumerate(per_task)},
                        "per_task_rebased": {item["task"]: float(rebase_accs[i]) for i, item in enumerate(per_task)},
                    },
                )

                if float(alpha) > 0.0:
                    eps = 1e-12
                    if avg_rebase > best_rebase_avg + eps:
                        best_rebase_avg = avg_rebase
                        best_alpha = float(alpha)
                        shared_bad_steps = 0
                    elif avg_rebase + eps >= best_rebase_avg:
                        shared_bad_steps = 0
                    elif len(positive_alphas) > 1:
                        shared_bad_steps += 1
                        print(
                            f"  (alpha={alpha:.3f} fell below best shared avg {best_rebase_avg:.6f}; "
                            f"bad_steps={shared_bad_steps}/{alpha_patience + 1})"
                        )
                        if shared_bad_steps > alpha_patience:
                            break

            print("\n=== Alpha search summary (shared) ===")
            for r in sweep_results:
                a = r["alpha"]
                avg_r = average_scores(r["rebase_accs"])
                avg_b = _average_defined(r["baseline_accs"])
                print(f"  alpha={a:.3f}  {baseline_label}={avg_b:.6f}  {result_label}={avg_r:.6f}")
            print(f"\nBest alpha: {best_alpha:.3f} (avg rebased val acc={best_rebase_avg:.6f})")

            best_sweep = min(sweep_results, key=lambda r: abs(float(r["alpha"]) - float(best_alpha)))
            baseline_val_accs = [float(v) for v in best_sweep["baseline_accs"]]
            rebase_val_accs = [float(v) for v in best_sweep["rebase_accs"]]

            print(f"\n(Re-running best alpha ({best_alpha:.3f}) on test split)")
            all_indices = list(range(len(per_task)))
            baseline_test_by_idx = _eval_baseline_task_indices("test", all_indices, float(best_alpha))
            rebase_test_by_idx = _eval_rebased_task_indices("test", all_indices, float(best_alpha))
            baseline_test_accs = [baseline_test_by_idx[i] for i in all_indices]
            rebase_test_accs = [rebase_test_by_idx[i] for i in all_indices]
            selected_alpha_by_task = [float(best_alpha)] * len(per_task)

        else:
            tracker = PerTaskAlphaTracker(
                task_names=[str(item["task"]) for item in per_task],
                initial_alpha=float(positive_alphas[0] if positive_alphas else alphas[0]),
                patience=alpha_patience,
            )
            sweep_results = []

            for alpha in alphas:
                active_indices = tracker.active_indices()
                if not active_indices:
                    print("\nAll tasks have early-stopped; ending per-task alpha sweep.")
                    break

                print(f"\n=== alpha {alpha:.3f} — {method_label} (split: val, mode: per_task) ===")

                baseline_by_idx = _eval_baseline_task_indices("val", active_indices, float(alpha))
                rebase_by_idx = _eval_rebased_task_indices("val", active_indices, float(alpha))

                baseline_accs = [baseline_by_idx[idx] for idx in active_indices]
                rebase_accs = [rebase_by_idx[idx] for idx in active_indices]

                print(
                    f"  {'task':<{task_col}}  {baseline_label:>{metric_col}}  {result_label:>{metric_col}}  {'norm':>{metric_col}}"
                )
                print(f"  {'-' * task_col}  {'-' * metric_col}  {'-' * metric_col}  {'-' * metric_col}")
                for idx, baseline_acc, rebase_acc in zip(active_indices, baseline_accs, rebase_accs, strict=True):
                    task_name = per_task[idx]["task"]
                    norm = _norm_acc(rebase_acc, baseline_acc)
                    print(
                        f"  {task_name:<{task_col}}  {baseline_acc:>{metric_col}.6f}  {rebase_acc:>{metric_col}.6f}  {norm:>{metric_col}.6f}"
                    )

                avg_rebase = average_scores(rebase_accs)
                avg_baseline = _average_defined(baseline_accs)
                avg_norm = _average_defined([_norm_acc(r, b) for r, b in zip(rebase_accs, baseline_accs, strict=True)])
                print(f"  {'-' * task_col}  {'-' * metric_col}  {'-' * metric_col}  {'-' * metric_col}")
                print(
                    f"  {'avg':<{task_col}}  {avg_baseline:>{metric_col}.6f}  {avg_rebase:>{metric_col}.6f}  {avg_norm:>{metric_col}.6f}"
                )
                run_logger.log_event(
                    "alpha_eval_end",
                    metrics={
                        "alpha/value": float(alpha),
                        "alpha/avg_acc": float(avg_rebase),
                        "alpha/avg_norm_acc": float(avg_norm),
                    },
                    context={
                        "active_tasks": [per_task[idx]["task"] for idx in active_indices],
                        "per_task_baseline": {
                            per_task[idx]["task"]: float(baseline_by_idx[idx]) for idx in active_indices
                        },
                        "per_task_rebased": {
                            per_task[idx]["task"]: float(rebase_by_idx[idx]) for idx in active_indices
                        },
                    },
                )

                stopped_indices: list[int] = []
                if float(alpha) > 0.0:
                    stopped_indices = tracker.update(
                        alpha=float(alpha),
                        indices=active_indices,
                        baseline_accs=baseline_accs,
                        rebase_accs=rebase_accs,
                    )
                    if stopped_indices:
                        stopped_names = ", ".join(str(per_task[idx]["task"]) for idx in stopped_indices)
                        print(f"  Early-stopping tasks at alpha={alpha:.3f}: {stopped_names}")

                sweep_results.append(
                    {
                        "alpha": float(alpha),
                        "active_indices": list(active_indices),
                        "baseline_accs": baseline_accs,
                        "rebase_accs": rebase_accs,
                    }
                )

            print("\n=== Alpha search summary (per-task) ===")
            for idx, item in enumerate(per_task):
                print(
                    f"  {item['task']}: best_alpha={tracker.best_alpha[idx]:.3f}  "
                    f"best_val={tracker.best_rebase_acc[idx]:.6f}"
                )
            print(f"\nAvg per-task best val acc: {tracker.best_avg():.6f}")

            baseline_val_accs = []
            rebase_val_accs = []
            for idx in range(len(per_task)):
                if float(tracker.best_rebase_acc[idx]) != float("-inf"):
                    baseline_val_accs.append(float(tracker.best_baseline_acc[idx]))
                    rebase_val_accs.append(float(tracker.best_rebase_acc[idx]))
                    continue

                task_alpha = float(tracker.best_alpha[idx])
                fallback_row = next(
                    (
                        r
                        for r in sweep_results
                        if idx in r["active_indices"] and abs(float(r["alpha"]) - task_alpha) <= 1e-12
                    ),
                    None,
                )
                if fallback_row is None:
                    baseline_val_accs.append(float("nan"))
                    rebase_val_accs.append(float("nan"))
                    continue
                active_pos = list(fallback_row["active_indices"]).index(idx)
                baseline_val_accs.append(float(fallback_row["baseline_accs"][active_pos]))
                rebase_val_accs.append(float(fallback_row["rebase_accs"][active_pos]))

            print("\n(Re-running per-task best alphas on test split)")
            baseline_test_accs = []
            rebase_test_accs = []
            selected_alpha_by_task = []
            for idx, item in enumerate(per_task):
                task_alpha = float(tracker.best_alpha[idx])
                selected_alpha_by_task.append(task_alpha)
                print(f"  {item['task']}: alpha={task_alpha:.3f}")

                baseline_test_accs.append(_eval_baseline_task("test", idx, task_alpha))

                rebase_sd_task = axpy_state_dict(target_base_sd, rebased_deltas[idx], alpha=task_alpha)
                _load_into_target_model(rebase_sd_task)
                del rebase_sd_task
                rebase_test_accs.append(_eval_task(item, "test"))
            best_alpha = float(sum(selected_alpha_by_task) / max(1, len(selected_alpha_by_task)))

        norm_accs = [_norm_acc(r, b) for r, b in zip(rebase_test_accs, baseline_test_accs, strict=True)]

        pretty_print_task_accuracies(
            suite_name,
            f"{method_label}, alpha={alpha_selection}",
            f"A={source_cfg.pretrained} → B={target_cfg.pretrained}",
            per_task,
            rebase_test_accs,
            norm_accs,
            single_accs=baseline_test_accs,
            baseline_label=baseline_label,
            result_label=result_label,
        )

        if alpha_selection == "per_task":
            print("\nSelected test-time alpha by task:")
            for item, alpha in zip(per_task, selected_alpha_by_task, strict=True):
                print(f"  {item['task']}: {alpha:.3f}")

        final_summary = {
            "suite": suite_name,
            "tasks": tasks,
            "method": method.name,
            "data_sources": data_sources,
            "method_label": method_label,
            "method_params": method_params,
            "alpha_selection": alpha_selection,
            "alpha_validation": alpha_validation,
            "best_alpha": float(best_alpha),
            "baseline_label": baseline_label,
            "validation_results": _result_summary_by_task(
                per_task=validation_per_task,
                baseline_accs=baseline_val_accs,
                rebased_accs=rebase_val_accs,
            ),
            "test_results": _result_summary_by_task(
                per_task=per_task,
                baseline_accs=baseline_test_accs,
                rebased_accs=rebase_test_accs,
            ),
            "selected_alpha_by_task": {
                item["task"]: float(selected_alpha_by_task[i]) for i, item in enumerate(per_task)
            },
        }
        run_logger.log_summary(final_summary)
        if owns_logger:
            run_logger.finish("success")
        return final_summary
    except Exception as exc:
        if owns_logger:
            finish_with_error(run_logger, exc)
        raise
