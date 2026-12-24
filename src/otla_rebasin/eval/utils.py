from typing import Any

import torch

from ..models.openclip_classifier import OpenClipBuildConfig, OpenClipClassifier
from ..task_vectors import to_cpu_fp32 as to_cpu_fp32


def humanize(s: str) -> str:
    s = s.replace("_", " ").replace("-", " ")
    return " ".join(s.split())


def eval_task_top1(
    *,
    clf: OpenClipClassifier,
    loaders: Any,
    classnames: list[str],
    build_cfg_task: OpenClipBuildConfig,
    device: str,
    split: str,
    text_features: torch.Tensor | None = None,
    cache_dir: str | None = "outputs/cache/zero_shot",
) -> float:
    if split == "val":
        eval_loader = loaders.val
    elif split == "test":
        eval_loader = loaders.test
    else:
        raise ValueError(f"Unknown split '{split}'. Expected one of: val, test.")
    if text_features is not None:
        return float(
            clf.top1_with_text_features(
                eval_loader,
                device=device,
                text_features=text_features,
                expected_num_classes=len(classnames),
            )
        )
    clf.build_zeroshot_text_features(classnames, build_cfg_task, cache_dir=cache_dir, force_rebuild=False)
    return float(clf.top1(eval_loader, device=device))
