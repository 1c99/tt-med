**Research use only. Not a medical device. Not for diagnosis or treatment.**

# tt-med

Run medical AI models on a Tenstorrent Blackhole p150a from one command line.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/tt-med/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/tt-med/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-v0.81.0--rc1%20(18b718f8)-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: 19 ports run on p150a](https://img.shields.io/badge/status-19%20ports%20run%20on%20p150a-brightgreen)](#models)

> **Research use only.** Not a medical device. Not for diagnosis, treatment, or any clinical decision. GR00T-H is
> not for controlling a robot on a patient. **Unofficial:** not affiliated with, reviewed by, or endorsed by
> Tenstorrent or by the authors of any model listed here.

## What it does

- One list and one CLI for 21 checkpoints across 19 model ports: segmentation, embeddings, image + text description,
  lung nodule detection, MRI reconstruction, speech recognition, a surgical robot policy, a surgical world model, a
  cell model, and two general (not medical) models: a stereo disparity model and an LLM.
- Each port is its own repository with an fp32 CPU reference and a TTNN implementation for the p150a. For a model
  with a tt-med adapter, tt-med imports the port, calls it, and prints one JSON document. The others are listed here
  and run through their own repositories ([Limitations](#limitations)).
- `tt-med preflight` checks that a host is set up like the one every number below was measured on.

## Models

**How to read the results.** All of these models run on the card, H-optimus-0 with stand-in weights. The check asks whether the card gives the same answer as a full-precision (fp32) run of the same model. A row, one compared value, passes when the card is at most 1.5 times as far from fp32 as a bf16 CPU run is, plus a small floor. It does not ask whether the model is right on real cases.

- **PASS**: at least one row passes, no row fails, and none is inconclusive.
- **FAIL**: at least one row is outside the limit. One is enough, even if all the others pass.
- **NO-DATA**: the bf16 reference that sets the limit could not be computed, or came out identical to the fp32 one,
  so there is no verdict.

The table shows each port's check of record. When a port is fixed later, its own page shows the new check next to the old one.

| model | modality | task | status | accuracy check v2 | `accurate` rows | `fast` rows | speed on p150a |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [`medsam`](https://github.com/1c99/medsam-p150) | CT / MR / X-ray 2D slice, box prompt | segment | Runs on p150a | [FAIL](https://github.com/1c99/medsam-p150/blob/main/docs/ACCURACY.md) | 11 PASS | 8 PASS, 3 FAIL | 179.6 ms per slice and box (fast, Python call, v0.3.0; the FAIL rows are from earlier settings) |
| [`totalseg`](https://github.com/1c99/totalsegmentator-p150) | CT / MR 3D volume (NIfTI), 117 classes in total/default | segment | Runs on p150a | [PASS](https://github.com/1c99/totalsegmentator-p150/blob/main/docs/ACCURACY.md) | 18 PASS, 2 NO-DATA | 18 PASS, 2 NO-DATA | 916.2 ms fast, 855.6 ms accurate per served sample CT |
| [`flexray`](https://github.com/1c99/flexray-p150) | chest / hand X-ray 2D image -> anatomy masks (256 x 256 canvas) | segment | Runs on p150a | [PASS](https://github.com/1c99/flexray-p150/blob/main/docs/ACCURACY.md) | 4 PASS | 4 PASS | 153.8 ms fast, 164.6 ms accurate per image |
| [`nnunet-resenc`](https://github.com/1c99/nnunet-resenc-p150) | 3D NIfTI, one file per channel (msd-spleen CT, spider MR, isles2022 MR) | segment | Runs on p150a | [NO-DATA](https://github.com/1c99/nnunet-resenc-p150/blob/main/docs/ACCURACY.md) | 14 NO-DATA | 14 NO-DATA | 447.0 ms fast, 457.8 ms accurate per 80 x 256 x 256 tile; 21.6 s per spleen CT (accurate) |
| [`rad-dino`](https://github.com/1c99/rad-dino-p150) | chest X-ray 2D image -> embedding | embed | Runs on p150a | [FAIL](https://github.com/1c99/rad-dino-p150/blob/main/docs/ACCURACY.md) | 9 PASS | 7 PASS, 2 FAIL | 14.3 ms per image (trace replay, fast, v0.3.0; the FAIL rows are from earlier settings) |
| [`h-optimus-0`](https://github.com/1c99/h-optimus-0-p150) | H&E pathology tile 224 x 224 -> embedding | embed | Runs on p150a (stand-in weights) | [FAIL](https://github.com/1c99/h-optimus-0-p150/blob/main/docs/ACCURACY.md) | 4 PASS, 2 FAIL, 3 NOT-GATED | 3 PASS, 3 FAIL, 3 NOT-GATED | 109.5 tiles/s fast, 89.9 accurate (batch 64) |
| [`midnight`](https://github.com/1c99/midnight-p150) | H&E pathology tile 224 x 224 -> 3072-value embedding | embed | Runs on p150a | [PASS](https://github.com/1c99/midnight-p150/blob/main/docs/ACCURACY.md) | 9 PASS, 3 NOT-GATED | 9 PASS, 3 NOT-GATED | 101.7 tiles/s fast, 85.1 accurate (batch 64) |
| [`medgemma`](https://github.com/1c99/medgemma-4b-p150) | 2D medical image + text prompt -> text | describe | Runs on p150a | [FAIL](https://github.com/1c99/medgemma-4b-p150/blob/main/docs/ACCURACY.md) | 1 PASS, 3 FAIL | 4 FAIL | decode 20.0 ms/token fast, 32.2 accurate |
| [`medgemma-1.5-4b`](https://github.com/1c99/medgemma-4b-p150) | 2D medical image + text prompt -> text | describe | Runs on p150a | [FAIL](https://github.com/1c99/medgemma-4b-p150/blob/main/docs/ACCURACY.md) | 4 FAIL | 4 FAIL | decode 19.9 ms/token fast, 32.1 accurate |
| [`medgemma-2`](https://github.com/1c99/medgemma-2-p150) | 2D medical image + text prompt -> text | describe | Runs on p150a | [FAIL](https://github.com/1c99/medgemma-2-p150/blob/main/docs/ACCURACY.md) | 17 PASS, 15 FAIL | 12 PASS, 20 FAIL | decode 43.3 tok/s fast, 41.3 accurate |
| [`gr00t-h`](https://github.com/1c99/gr00t-h-p150) | surgical robot camera frame + state + instruction -> 50-step action chunk (ucb_dvrk) | policy | Runs on p150a | [PASS](https://github.com/1c99/gr00t-h-p150/blob/main/docs/ACCURACY.md) | 12 PASS | 12 PASS | 65.5 ms fast, 68.8 accurate per action chunk (trace replay) |
| [`cosmos-h-dreams`](https://github.com/1c99/cosmos-h-dreams-p150) | surgical start frame (512 x 288) + robot actions -> generated video frames | worldmodel | Runs on p150a | [PASS](https://github.com/1c99/cosmos-h-dreams-p150/blob/main/docs/ACCURACY.md) | 6 PASS | 6 PASS | 8.3 frames/s fast, 8.0 accurate |
| [`fast-foundationstereo`](https://github.com/1c99/fast-foundationstereo-p150) | rectified stereo pair, 480 x 640 -> disparity map (general, not medical) | stereo | Runs on p150a | [FAIL](https://github.com/1c99/fast-foundationstereo-p150/blob/main/docs/ACCURACY.md) | 27 PASS, 1 FAIL | 7 PASS, 21 FAIL | 135.31 ms fast, 331.85 ms accurate per 480 x 640 pair (traced, v0.4.0; the accuracy columns are the 2026-12-15 run under that date's profile names, see below) |
| [`qwen4`](https://github.com/1c99/qwen4-35b-a3b-p150) | text chat -> text (general LLM, not medical; text decoder only, context 2048) | llm | Runs on p150a | [FAIL](https://github.com/1c99/qwen4-35b-a3b-p150/blob/main/docs/VALIDATION.md): 8 of 12 rows pass (4 fail) | 4 PASS, 2 FAIL | 4 PASS, 2 FAIL | decode 10.8 tok/s; first token 472.9 ms fast (16-token prompt) |
| [`cellgemma`](https://github.com/1c99/cellgemma-p150) | single cell + perturbation -> ranked genes and predicted expression | cell | Runs on p150a | [FAIL](https://github.com/1c99/cellgemma-p150/blob/main/docs/VALIDATION.md): 25 of 50 rows pass (25 fail) | 12 PASS, 13 FAIL | 13 PASS, 12 FAIL | decode 43.9 ms/token fast, 48.4 accurate |
| [`nv-segment-ct`](https://github.com/1c99/nv-segment-ct-p150) | CT 3D volume -> 117 classes, or one structure from a click | segment | Runs on p150a | [PASS](https://github.com/1c99/nv-segment-ct-p150/blob/main/docs/M3.md) | 11 PASS, 2 NO-DATA | no gate result | 0.87 s end to end, 0.352 s device forward per 128^3 window (accurate) |
| [`monai-swin-unetr`](https://github.com/1c99/monai-pack-p150) | abdominal CT -> 13 organ masks | segment | Runs on p150a | [PASS](https://github.com/1c99/monai-pack-p150/blob/main/docs/M3.md) | 6 PASS | no gate result | 176.7 ms end to end, 160.0 ms device forward per 96^3 tile (accurate) |
| [`monai-retinanet-lung`](https://github.com/1c99/monai-pack-p150) | chest CT -> lung nodule box proposals | detect | Runs on p150a | [PASS](https://github.com/1c99/monai-pack-p150/blob/main/docs/M3.md) (thin margins: one row at 99.9 % of its bound, 3 rows pass only through the floor) | 5 PASS | no gate result | 79.5 ms end to end, 62.7 ms device forward per 128 x 128 x 64 crop (accurate) |
| [`vsharp`](https://github.com/1c99/vsharp-p150) | undersampled multi-coil MRI k-space, one slice -> magnitude image | reconstruct | Runs on p150a | [NO-DATA](https://github.com/1c99/vsharp-p150/blob/main/docs/M3.md) (strict v2; the fastMRI knee check, registered first, has not run; the separate M4Raw check (0.3 T brain data, outside the model's training domain) is PASS, which is not a claim about image quality) | 8 PASS (M4Raw) | no gate result | 0.67 s and 1.43 s per slice in two runs on a loaded PC, load 11 and 36 (accurate) |
| [`medasr`](https://github.com/1c99/medasr-p150) | 16 kHz mono English speech -> text (built for medical dictation) | transcribe | Runs on p150a | [PASS](https://github.com/1c99/medasr-p150/blob/main/README.md#validation) (real speech; word error rate 0.47 on doctor-patient conversation: card 0.4713, Google's own pipeline 0.4703) | 14 PASS | no gate result | 23.06 to 23.14 ms per 18.3 s segment, three rounds, all labelled not quiet (accurate) |
| [`holoct`](https://github.com/1c99/holoct-p150) | 3D CT volume + text prompt -> text, and a 3D mask on a segmentation request | describe | Runs on p150a | [FAIL](https://github.com/1c99/holoct-p150/blob/main/README.md): 22 of 42 rows pass (8 fail, 12 NO-DATA) | 12 PASS, 3 FAIL, 6 NO-DATA | 10 PASS, 5 FAIL, 6 NO-DATA | 3.36 to 5.15 s fast, 3.60 to 5.39 s accurate per segmentation request on six CTs (from prepared inputs, CT preprocessing not counted; load not recorded) |

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5,
tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Speed: 2026-12-10 to 2026-12-28. Accuracy check v2:
2026-12-15 to 2026-12-17, and 2026-12-25 to 2026-12-28 for NV-Segment-CT, the two MONAI models, vSHARP and MedASR;
HoloCT's page gives no scoring date.
`fast` and `accurate` are the two precision profiles; vSHARP and MedASR ship `accurate` only, and `no gate result`
means the port's gate did not measure `fast`. Each port keeps the logs or records behind its numbers in
`packaging/evidence/p150/wavefive-r7-9700x/`. H-optimus-0 ran stand-in
weights of the same architecture, because its weights are gated. The accuracy check v2 columns give each port's
verdict, linked to its page with every row (HoloCT's page lists the failed rows and links the file with all of them),
and its rows per profile ([Validation](#validation)). Qwen4 and CellGemma
were scored on 2026-12-17 and both are FAIL (Qwen4 8 of 12 rows pass, CellGemma 25 of 50).

NV-Segment-CT, the two MONAI models, vSHARP and MedASR ran the v2 rule as each port's own gate; their verdicts link
to the page of that port with the rows. None of their speed runs was on an idle host: see the load on each port's
page.

MedASR: PASS means the card computes what the reference computes, not that the transcripts are good. On 171
doctor-patient conversation segments (PriMock57) its word error rate is 0.4713 on the card and 0.4703 with Google's
own pipeline, about 47 errors per 100 words. Google built the model for medical dictation, not conversation. Every
transcript needs a person to check it.

HoloCT: 8 of its 42 rows fail, 22 pass and 12 have no verdict. Six of the failed rows are on the language model's
logits, and the cause of that error is not known; the other two are `fast` rows, on the detail encoder and the mask
decoder. The 12 rows with no verdict are on the answer text, registered as the primary rows, and on token-by-token
agreement, so the check does not judge the answers. They are model output, not a finding, and nobody has checked them.
The air-CT control did not discriminate, in 6 of 6 cells.

The MedSAM and RAD-DINO speed cells are from their v0.3.0 releases, measured on 2026-12-26 while one background job
ran on the host (for MedSAM, one using about one core); each port lists the load of every run. v0.3.0 computes at
higher precision than the settings that the accuracy columns scored on 2026-12-15, and is slower. The columns keep that
first result; each port's page shows its later checks next to it.

The fast-foundationstereo speed cell is from its v0.4.0 release. Its accuracy columns are the result of 2026-12-15,
under the profile names of that date: that run's `accurate` has the settings `fast` has now, and its `fast` ran at
HiFi2, which no profile has now; v0.4.0's `accurate` (331.85 ms) is a new, more precise profile. With v0.4.0's
settings the default `fast` still fails one v2 row (`fast/heldout/disp_pcc`, run of 2026-12-27).

## Quickstart

```bash
pip install "git+https://github.com/1c99/tt-med"
git clone https://github.com/1c99/midnight-p150        # one port; clone the ones you want side by side
pip install -e ./midnight-p150
tt-med preflight                                       # driver, firmware, card, hugepages, tt-metal, Python
tt-med list
tt-med embed --model midnight --input sample --backend cpu_fp32
tt-med embed --model midnight --input sample --backend tt     # on a p150a, with ttnn installed
```

Set `TT_MED_PORTS_ROOT` to the directory that holds the port clones, or run tt-med from that directory. For the
`tt` backend, install into the Python environment of tt-metal v0.81.0-rc1 (`18b718f8`). Most ports also serve their
model over HTTP; where one does, its README shows how. Every command and flag is in [docs/USAGE.md](docs/USAGE.md).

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

Accuracy check v2 asks one question: does the p150a give the same answer as the same model on a CPU? It does not
measure how often a model is right on real cases (clinical or task accuracy).

Accuracy check v2 compares each p150a output with the fp32 output of the same model on a CPU. The same model also
runs in bf16 on the CPU. How far that bf16 answer lands from the fp32 answer (`e_ref`) is the bf16 envelope: how much
the answer naturally moves at bf16 precision. A row passes when the p150a's distance from fp32 is at most 1.5 x
`e_ref` plus a small floor. The rule, the factor and the floors were fixed before anything was measured
([pre-registration](docs/GATES_V2_PREREG.md)). An [addendum](docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two
rules. It changed no constant and re-scored no result, and it discloses two ports measured before it. Every
reference was recomputed on the test PC.

- The five rows of NV-Segment-CT, the MONAI models, vSHARP and MedASR count the `accurate` profile of each port's own
  gate. NV-Segment-CT's 2 NO-DATA rows are its whole-volume rows, which have no bf16 CPU reference because the
  emulated bf16 convolution was not accepted. vSHARP is NO-DATA in strict v2 because torch has no
  bfloat16 FFT; its 8 rows are from the separate M4Raw check.
- A port is FAIL if any of its rows fails. Published rows are as measured.
- Several ports store `fast` weights in bfp8, which is less precise than bf16 by design. Their `fast` misses are
  shown with their agreement with fp32. RAD-DINO and MedSAM default to `fast` in Python, so their speed rows are
  `fast` numbers.
- H-optimus-0 (stand-in weights) also misses 2 rows in `accurate`, which uses bf16 weights. The cause is not
  established.
- NO-DATA: the bf16 CPU reference cannot run, because torch has no bf16 3D average pooling on the CPU (nnU-Net
  ResEnc, and one TotalSegmentator variant). HoloCT's 12 NO-DATA rows have another cause: its bf16 run produced the
  same tokens as fp32.
- NOT-GATED: a batch run compared with a single run, not with fp32. Reported, not gated.
- H-optimus-0 ran stand-in weights; its result says nothing about the real H-optimus-0 weights.
- MedGemma 2's `accurate` is not a bf16 profile: to fit the 26B model on one card, both profiles store the expert,
  attention and MLP weights in an 8-bit block format or smaller. Its verdict is the first complete run. Its page also
  gives a later, separate measurement of the fixed `accurate` profile (still FAIL, 39 of 64 rows pass), which does
  not replace the verdict. After that, a defect was found in its fp32 CPU reference (2026-12-23). Port v0.2.1 ships
  a separate re-score of the saved device outputs with corrected references: the first run gives FAIL, 28 of 64 rows
  pass (on record: 29 of 64), and the later measurement FAIL, 36 of 64 (on record: 39 of 64). Both re-scores are
  PARTIAL: the 8 rows of one sample cannot be re-scored. The recorded results stay as they are
  ([details](https://github.com/1c99/medgemma-2-p150/blob/main/docs/ACCURACY.md#reference-defect-found-after-the-release)).

[docs/VALIDATION.md](docs/VALIDATION.md) explains the method. Where a port's results are published, the page its
verdict links to (most often `docs/ACCURACY.md`) lists every row with its numbers and links its evidence; HoloCT's
page lists its failed rows and links `results.json`, which has all of them.

## Limitations

- **One card, one host.** Every device number comes from a single p150a. Multi-card runs are untested.
- **Batch 1, one request at a time, greedy decoding** for the language models. Qwen4's context is capped at 2048
  tokens.
- **Not traced everywhere.** The Cosmos-H-Dreams rollout and the MedSAM served path run op by op.
- **Gated weights.** MedGemma, MedGemma 2, H-optimus-0 and MedASR need your own Hugging Face login with their terms
  accepted. FleXray weights are non-commercial.
- **Model terms.** NV-Segment-CT weights are under the NVIDIA Open Model License, and NVIDIA says the model is for
  research purposes and not for clinical usage. The MONAI bundles are Apache-2.0 and call themselves examples, not for diagnostic use. MedASR is under
  the Health AI Developer Foundations terms, which restrict use. The vSHARP weights are tagged Apache-2.0 with no
  licence file; its training-data agreements were not read.
- **`cellgemma`, `fast-foundationstereo`, `nv-segment-ct`, `monai-swin-unetr`, `monai-retinanet-lung`, `vsharp`,
  `medasr` and `holoct`** have no tt-med adapter; run them through their ports. `tt-med info --model <name>` says why,
  and each port's README has its install and run commands.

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
  version = {0.6.2},
  url     = {https://github.com/1c99/tt-med}
}
```
