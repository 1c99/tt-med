**Research use only. Not a medical device. Not for diagnosis or treatment.**

# tt-med

Run medical AI models on a Tenstorrent Blackhole p150a from one command line.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/tt-med/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/tt-med/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-v0.81.0--rc1%20(18b718f8)-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: 13 ports run on p150a](https://img.shields.io/badge/status-13%20ports%20run%20on%20p150a-brightgreen)](#models)

> **Research use only.** Not a medical device. Not for diagnosis, treatment, or any clinical decision. GR00T-H is
> not for controlling a robot on a patient. **Unofficial:** not affiliated with, reviewed by, or endorsed by
> Tenstorrent or by the authors of any model listed here.

## What it does

- One CLI for 14 checkpoints across 13 model ports: segmentation, embeddings, image + text description, a surgical
  robot policy, a surgical world model, a cell model and one general LLM.
- Each port is its own repository with an fp32 CPU reference, a TTNN implementation for the p150a, a FastAPI server
  and a model card. tt-med imports the port, calls it, and prints one JSON document.
- `tt-med preflight` checks that a host is set up like the one every number below was measured on.

## Models

| model | modality | task | status | speed on p150a |
| --- | --- | --- | --- | --- |
| [`medsam`](https://github.com/1c99/medsam-p150) | CT / MR / X-ray 2D slice, box prompt | segment | Runs on p150a | 169.6 ms per slice and box (fast) |
| [`totalseg`](https://github.com/1c99/totalsegmentator-p150) | CT / MR 3D volume (NIfTI), 117 classes in total/default | segment | Runs on p150a | 977.7 ms fast, 983.1 ms accurate per served sample CT |
| [`flexray`](https://github.com/1c99/flexray-p150) | chest / hand X-ray 2D image -> anatomy masks (256 x 256 canvas) | segment | Runs on p150a | 153.8 ms fast, 164.6 ms accurate per image |
| [`nnunet-resenc`](https://github.com/1c99/nnunet-resenc-p150) | 3D NIfTI, one file per channel (msd-spleen CT, spider MR, isles2022 MR) | segment | Runs on p150a | 21.6 s per spleen CT (accurate) |
| [`rad-dino`](https://github.com/1c99/rad-dino-p150) | chest X-ray 2D image -> embedding | embed | Runs on p150a | 13.1 ms per image (trace replay, fast) |
| [`h-optimus-0`](https://github.com/1c99/h-optimus-0-p150) | H&E pathology tile 224 x 224 -> embedding | embed | Runs on p150a (stand-in weights) | 109.5 tiles/s fast, 89.9 accurate (batch 64) |
| [`midnight`](https://github.com/1c99/midnight-p150) | H&E pathology tile 224 x 224 -> 3072-value embedding | embed | Runs on p150a | 101.7 tiles/s fast, 85.1 accurate (batch 64) |
| [`medgemma`](https://github.com/1c99/medgemma-4b-p150) | 2D medical image + text prompt -> text | describe | Runs on p150a | decode 20.0 ms/token fast, 29.8 accurate |
| [`medgemma-1.5-4b`](https://github.com/1c99/medgemma-4b-p150) | 2D medical image + text prompt -> text | describe | Runs on p150a | decode 19.9 ms/token fast, 29.6 accurate |
| [`medgemma-2`](https://github.com/1c99/medgemma-2-p150) | 2D medical image + text prompt -> text | describe | Runs on p150a | decode 43.3 tok/s fast, 42.0 accurate |
| [`gr00t-h`](https://github.com/1c99/gr00t-h-p150) | surgical robot camera frame + state + instruction -> 50-step action chunk (ucb_dvrk) | policy | Runs on p150a | 65.5 ms fast, 68.8 accurate per action chunk (trace replay) |
| [`cosmos-h-dreams`](https://github.com/1c99/cosmos-h-dreams-p150) | surgical start frame (512 x 288) + robot actions -> generated video frames | worldmodel | Runs on p150a | 8.3 frames/s fast, 8.0 accurate |
| [`qwen4`](https://github.com/1c99/qwen4-35b-a3b-p150) | text chat -> text (general LLM, not medical; text decoder only, context 2048) | llm | Runs on p150a | decode 10.8 tok/s; first token 472.9 ms (16-token prompt) |
| [`cellgemma`](https://github.com/1c99/cellgemma-p150) | single cell + perturbation -> ranked genes and predicted expression | cell | Runs on p150a | decode 43.9 ms/token fast, 48.4 accurate |

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5,
tt-metal v0.81.0-rc1 `18b718f8`), 2026-12-10 to 2026-12-12, batch 1 unless stated. `fast` and `accurate` are the
two precision profiles of each port. Each port keeps the logs behind its numbers in
`packaging/evidence/p150/wavefive-r7-9700x/`. H-optimus-0 ran stand-in
weights of the same architecture, because its weights are gated.

## Quickstart

```bash
pip install "git+https://github.com/1c99/tt-med"
git clone https://github.com/1c99/rad-dino-p150        # one port; clone the ones you want side by side
pip install -e ./rad-dino-p150
tt-med preflight                                       # driver, firmware, card, hugepages, tt-metal, Python
tt-med list
tt-med embed --model rad-dino --input sample --backend cpu_fp32
tt-med embed --model rad-dino --input sample --backend tt     # on a p150a, with ttnn installed
```

Set `TT_MED_PORTS_ROOT` to the directory that holds the port clones, or run tt-med from that directory. For the
`tt` backend, install into the Python environment of tt-metal v0.81.0-rc1 (`18b718f8`). Each port also serves its
model over HTTP; its README shows how. Every command and flag is in [docs/USAGE.md](docs/USAGE.md).

## Preflight

`tt-med preflight` reads the host without opening the card and prints PASS, WARN or FAIL per check, with a fix
under each one that is not PASS. It exits 1 on any FAIL. `--json` prints one row per check.

| check | tested value |
| --- | --- |
| tt-kmd driver | 2.11.0 |
| firmware bundle | 19.17.1.0 |
| card visible | `/dev/tenstorrent/0`, `tt-smi` on PATH |
| 1G hugepages | 4 |
| kernel command line | `iommu=pt pcie_aspm=off` |
| tt-metal | v0.81.0-rc1, `18b718f8` |
| Python | 3.12, `ttnn` importable |

## Validation

**Accuracy validation in progress: the p150a outputs are being compared against fp32 reference outputs, using pass criteria fixed before measurement. Results will be published in v0.2.**

## Limitations

- **One card, one host.** Every device number comes from a single p150a. Multi-card runs are untested.
- **Batch 1, one request at a time, greedy decoding** for the language models. Qwen4's context is capped at 2048
  tokens.
- **Not traced everywhere.** The Cosmos-H-Dreams rollout and the MedSAM served path run op by op.
- **Gated weights.** MedGemma, MedGemma 2 and H-optimus-0 need your own Hugging Face login with their terms
  accepted. FleXray weights are non-commercial.
- **`cellgemma`** has no tt-med adapter yet; run it through its port.

## Related work

[tt-bio](https://github.com/moritztng/tt-bio) is the established model stack on Tenstorrent for protein and
structural biology, and the reference for release engineering, shared kernels and multi-card support. tt-med covers
a different domain (medical imaging, clinical vision-language models, surgical robotics) and borrows tt-bio's
one-CLI shape. One model overlaps: tt-bio shipped CellGemma first, as `tt-bio perturb`.

## Citation

Cite the upstream model you use; each port's README gives its reference. To cite tt-med itself:

```bibtex
@software{tt_med_2026,
  author  = {1c99},
  title   = {tt-med: medical AI models on Tenstorrent Blackhole p150a},
  year    = {2026},
  version = {0.4.0},
  url     = {https://github.com/1c99/tt-med}
}
```
