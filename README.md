# OTLA: Weighted Layer Alignment via Optimal Transport for Model Transfer Across Depths (ICLR 2027)

[![arXiv](https://img.shields.io/badge/arXiv-Paper-<COLOR>.svg)](https://arxiv.org/abs/2612.37670)
[![ICLR](https://img.shields.io/badge/ICLR-2027-red.svg)](https://openreview.net/forum?id=XJBQQ9ZeCn)
[![GitHub Stars](https://img.shields.io/github/stars/lorenzo-27/otla-rebasin?style=social)](https://github.com/lorenzo-27/otla-rebasin)

🔥 **Our code is available!**

This is the **official repository** of the ICLR 2027 paper
“*OTLA: Weighted Layer Alignment via Optimal Transport for Model Transfer across Depths*”
by Lorenzo Benedetti\*, Simone Magistri\*, Aniello Panariello, Filippo Rinaldi, Angelo Porrello, Simone Calderara and Andrew D. Bagdanov.

Here you can find the implementation of **Optimal Transport Layer Alignment (OTLA)**, a training-free method for transferring task vectors between models with different depths and widths. OTLA can be integrated into existing re-basin methods, including **Theseus** and **BiCo**, and supports both:

- *Model expansion* &rarr; transfer task-specific knowledge from a shallower to a deeper model.
- *Model compression* &rarr; transfer task-specific knowledge from a deeper to a shallower model.

We provide the experimental configurations for vision classification on **Vision8** and instruction following on **IFEval**.

## Overview

### Abstract

Task vectors encode task-specific adaptations as layer-wise differences between fine-tuned and pre-trained model weights. Existing re-basin methods transfer task vectors from a source to a target architecture by aligning layer representations, but rely on predefined layer correspondences when model depths differ. To relax this constraint, we extend these methods with a weighted formulation that assigns correspondence weights between source and target layers. For each target layer, these weights combine representations from different source layers for alignment and their corresponding layer-wise task vectors for transfer. To jointly estimate these weights, we propose Optimal Transport Layer Alignment (OTLA), a training-free method that casts layer correspondence estimation as a relaxed optimal transport problem. Using a small unlabeled calibration set, OTLA defines a transport cost combining representational dissimilarity using Centered Kernel Alignment with a relative-depth prior. Relaxed marginal constraints allow unequal contributions across source and target layers. Our approach supports expansion and compression across model depths in vision and language models without source architecture modification or additional fine-tuning. Across eight vision tasks, three Vision Transformer scales, and both model expansion and compression, OTLA achieves the highest average accuracy when integrated into existing re-basin methods. On Qwen2.5, it improves all four IFEval metrics in both expansion and compression.

![Overview of weighted task vector re-basin and OTLA](assets/teaser.png)

**(a)** Model re-basin aligns source and target representations to transfer a task vector. **(b–c)** For models of different depths, Block Extension duplicates source blocks to establish one-to-one correspondences. **(d)** OTLA jointly estimates soft, many-to-many layer correspondences using CKA and a relative-depth prior. The same weights combine source representations for Procrustes alignment and source task vectors for transport, enabling both expansion and compression while preserving the original source activations.

## Citation

```bibtex
@inproceedings{benedetti2027otla,
  title={OTLA: Weighted Layer Alignment via Optimal Transport for Model Transfer across Depths},
  author={Lorenzo Benedetti and Simone Magistri and Aniello Panariello and Filippo Rinaldi and Angelo Porrello and Simone Calderara and Andrew D. Bagdanov},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=XJBQQ9ZeCn}
}
```

<details>
<summary><h2>Installation Guide</h2></summary>

The repository uses **Python 3.12** and [uv](https://docs.astral.sh/uv/). The lockfile uses PyTorch CUDA 12.8 wheels.

```bash
git clone https://github.com/lorenzo-27/otla-rebasin.git
cd otla-rebasin
uv sync --locked
```

For language experiments, install the additional dependencies, including LM Evaluation Harness. Include `--extra language` in each `uv run` invocation to keep those optional dependencies installed.

```bash
uv sync --locked --extra language
```

</details>

<details>
<summary><h2>Datasets and Checkpoints</h2></summary>

### Vision

The Vision8 benchmark comprises Cars, DTD, EuroSAT, GTSRB, MNIST, RESISC45, SUN397 and SVHN. Datasets download automatically from Hugging Face, and pre-trained ViT-B/16, ViT-L/14 and ViT-H/14 weights are resolved by OpenCLIP.

Task-specific fine-tuned vision checkpoints must be supplied locally. Set `OTLA_REBASIN_CHECKPOINTS` or pass `checkpoints.root=/path/to/checkpoints` to use a separate checkpoint store. The expected layout is shown for DTD.

```text
checkpoints/
  ViT-B-16/datacomp_xl_s13b_b90k/dtd/best.pt
  ViT-L-14/datacomp_xl_s13b_b90k/dtd/best.pt
  ViT-B-16/laion2b_s34b_b88k/dtd/best.pt
  ViT-H-14/laion2b_s32b_b79k/dtd/best.pt
```

Replace `dtd` with each lowercase Vision8 task name. Table 2 also requires a `cifar100/best.pt` checkpoint for each source model in that table.

### Language

The language presets load Qwen2.5-0.5B and Qwen2.5-1.5B base and Instruct checkpoints from Hugging Face and evaluate instruction following on IFEval using LM Evaluation Harness.

</details>

<details open>
<summary><h2>OTLA for Vision — Minimal Working Example</h2></summary>

To transfer a task vector from ViT-B/16 to ViT-L/14 using Theseus and OTLA on DTD, run:

```bash
uv run otla-rebasin experiment=table01 direction=b_to_l method=theseus matching=otla 'protocol.tasks=[DTD]'
```

Omit the task override to evaluate all eight Vision8 tasks. Set `direction=l_to_b` to run compression, or `method=bico` to use BiCo.

| Direction | Source → Target | Pre-training |
|---|---|---|
| `b_to_l` | ViT-B/16 → ViT-L/14 | DataComp |
| `b_to_h` | ViT-B/16 → ViT-H/14 | LAION |
| `l_to_b` | ViT-L/14 → ViT-B/16 | DataComp |
| `h_to_b` | ViT-H/14 → ViT-B/16 | LAION |

</details>

<details open>
<summary><h2>OTLA for Language — Minimal Working Example</h2></summary>

To transfer instruction-following capabilities from Qwen2.5-0.5B-Instruct to the Qwen2.5-1.5B base model with OTLA, run:

```bash
uv run --extra language otla-rebasin experiment=table03 direction=qwen_expand method=theseus matching=otla
```

For compression from 1.5B to 0.5B using BiCo, run:

```bash
uv run --extra language otla-rebasin experiment=table03 direction=qwen_compress method=bico matching=otla
```

</details>

<details>
<summary><h2>Configuration and Layer-Matching Baselines</h2></summary>

All experiments use Hydra. The available presets and default parameters are in [src/otla_rebasin/configs](src/otla_rebasin/configs).

| Parameter | Values or default |
|---|---|
| `method` | `theseus` (input/output activations), `bico` (input activations/output gradients) |
| `matching` | `otla`, `nearest_depth`, `kernel`, `block_extension`, `random` |
| `protocol.num_batches` | `10` calibration batches for Vision8, `100` for IFEval |
| `protocol.batch_size` | Calibration batch size. Defaults to `32` for Vision8 OTLA and `4` for IFEval. |
| `protocol.seed` | `89` |
| `protocol.alpha` | `null` (regular validation grid), an explicit list of candidates, or a fixed coefficient such as `1.0` |
| `protocol.otla_reg` | `0.005` for Vision8, method/direction-specific for IFEval |
| `protocol.otla_top_p` | `0.99` for Vision8, method/direction-specific for IFEval |
| `protocol.otla_cka_device` | `cpu` for Tables 1 and 3, `cuda` for Table 2. Independent of `runtime.device`. |
| `protocol.otla_tokens_per_example` | All vision tokens or up to 16 valid tokens per Qwen prompt for CKA |

**OTLA** estimates a separate relaxed transport plan per layer role. It normalizes each target column, retains the smallest descending prefix meeting the cumulative mass threshold, and renormalizes the retained weights. These weights are shared by representation aggregation and task vector transport.

The following layer-matching baselines are also available:

- **Nearest Depth** matches layers by relative depth, with half-way ties rounded upward.
- **Random** draws one compatible source layer per target layer, uniformly with replacement.
- **Kernel** uses a Gaussian neighborhood of size six by default.
- **Block Extension** materializes an expanded source architecture and is available for expansion.

Use Hydra overrides to adjust parameters. For example, to inspect the resolved configuration without loading models, run:

```bash
uv run --extra language otla-rebasin --cfg job --resolve experiment=table03 direction=qwen_compress method=bico
```

Set `runtime.dry_run=true` to write the pipeline config without loading models. Use `-m` for multiruns.

```bash
uv run otla-rebasin -m experiment=table01 direction=b_to_l,b_to_h method=theseus,bico matching=otla
```

</details>

<details>
<summary><h2>Reproducing the Paper Experiments</h2></summary>

The three main tables have corresponding experiment presets. The table below lists the required Hydra selectors and sweeps.

| Paper | Run selectors |
|---|---|
| Table 1 | `experiment=table01 direction=b_to_l,b_to_h,l_to_b,h_to_b`. Sweep `method=theseus,bico` with `protocol.num_batches=10`. |
| Table 2 | `experiment=table02 direction=b_to_l,l_to_b`. Select one α on CIFAR-100 for each method, direction and matcher, then apply it to Vision8. |
| Table 3 | `experiment=table03 direction=qwen_expand,qwen_compress method=theseus,bico`. Uses `protocol.num_batches=100`, `protocol.batch_size=4`, `protocol.alpha=[0,0.1,0.2,0.3,0.4,0.5,0.75,1,1.5,2]`, `protocol.otla_max_rows=16384`, `protocol.otla_grouping=qkv` and the OTLA parameters below. Reports strict/loose prompt and instruction accuracy on IFEval. |

Table 3 uses the following OTLA settings, selected automatically by its YAML preset.

| Method | Direction | Top-p | `otla_reg` |
|---|---|---:|---:|
| Theseus | Expansion | 0.95 | 0.01 |
| Theseus | Compression | 0.95 | 0.005 |
| BiCo | Expansion | 0.99 | 0.01 |
| BiCo | Compression | 0.90 | 0.005 |

Run the four OTLA configurations with

```bash
uv run --extra language otla-rebasin -m experiment=table03 direction=qwen_expand,qwen_compress method=theseus,bico matching=otla
```

Use `-m` for comma-separated overrides. Sweep all five matchers for expansion and `matching=otla,nearest_depth,kernel,random` for compression. For the fine-tuned baselines run `experiment=vision_baselines` with the relevant Vision direction. The transfer summaries include target zero-shot accuracy for cross-architecture Vision settings.

</details>

<details>
<summary><h2>Outputs</h2></summary>

Single jobs write under `outputs/runs/<experiment>/`. Multiruns write under `outputs/sweeps/<invocation>/<job>/`. Each job records the resolved config, overrides, metrics and local events. Set `outputs.root` to relocate them. Hugging Face caches use the standard HF settings.

W&B is disabled by default. Pass `logging.mode=offline` or `logging.mode=online logging.project=<project>` to enable it. Each Hydra job logs its own W&B run, with α curves, per-task final metrics and experiment metadata.

</details>

<details>
<summary><h2>Tests</h2></summary>

```bash
uv sync --locked --extra dev --extra language
uv run --extra dev --extra language pytest -q
```

</details>

## Acknowledgements

This repository builds upon and was inspired by [merge-and-rebase](https://github.com/apanariello4/merge-and-rebase). If you find this codebase useful for your research, please also consider citing Merge and Rebase:

```bibtex
@software{panariello2026merge_and_rebase,
  author = {Panariello, Aniello and Rinaldi, Filippo and Porrello, Angelo and van de Weijer, Joost and Calderara, Simone},
  title = {Merge-and-Rebase: A Unified Framework and Evaluation Benchmark for Fine-Tuning, Model Merging, and Rebasin},
  year = {2026},
  url = {https://github.com/apanariello4/merge-and-rebase},
  version = {0.1.0}
}
```

## Authors

- [**Lorenzo Benedetti\***](https://scholar.google.com/citations?user=m62DXPkAAAAJ&hl=it&oi=sra)
- [**Simone Magistri\***](https://scholar.google.com/citations?user=fAS993EAAAAJ&hl=it)
- [**Aniello Panariello**](https://scholar.google.com/citations?user=YnVl5pQAAAAJ&hl=en)
- [**Filippo Rinaldi**](https://scholar.google.com/citations?user=muSVBYMAAAAJ&hl=it)
- [**Angelo Porrello**](https://scholar.google.com/citations?user=pGNOOk0AAAAJ&hl=it&oi=ao)
- [**Simone Calderara**](https://scholar.google.com/citations?user=YaRuDkcAAAAJ&hl=it&oi=ao)
- [**Andrew David Bagdanov**](https://scholar.google.com/citations?user=_Fk4YUcAAAAJ&hl=en)

\* Equal contribution.
