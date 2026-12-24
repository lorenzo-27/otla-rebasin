from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    tasks: Sequence[str]
    # task -> (hf_path, hf_config, split_map)
    resolver: Any


VISION8_TASKS = ["Cars", "DTD", "EuroSAT", "GTSRB", "MNIST", "RESISC45", "SUN397", "SVHN"]


def _vision_spec(task: str) -> tuple[str, str | None, dict[str, str]]:
    mapping = {
        "SUN397": ("tanganke/sun397", None, {"train": "train", "test": "test"}),
        "Cars": ("tanganke/stanford_cars", None, {"train": "train", "test": "test"}),
        "RESISC45": ("tanganke/resisc45", None, {"train": "train", "test": "test"}),
        "EuroSAT": ("tanganke/eurosat", None, {"train": "train", "test": "test"}),
        "GTSRB": ("tanganke/gtsrb", None, {"train": "train", "test": "test"}),
        "MNIST": ("ylecun/mnist", None, {"train": "train", "test": "test"}),
        "DTD": ("tanganke/dtd", None, {"train": "train", "test": "test"}),
        "CIFAR100": ("tanganke/cifar100", None, {"train": "train", "test": "test"}),
        "SVHN": ("ufldl-stanford/svhn", "cropped_digits", {"train": "train", "test": "test"}),
    }
    if task not in mapping:
        raise ValueError(f"Unknown vision task '{task}'. Choose from {VISION8_TASKS}")
    return mapping[task]


SUITES: dict[str, SuiteSpec] = {
    "vision8": SuiteSpec(name="vision8", tasks=VISION8_TASKS, resolver=_vision_spec),
}
