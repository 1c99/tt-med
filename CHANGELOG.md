# Changelog

All notable changes to tt-med are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- MedSAM: `docs/USAGE.md` gives the sample's box (`--box 77,186,140.5,292.5`, from MedSAM's own quickstart). MedSAM
  v0.3 ships no box file beside its sample, so `--input sample` alone stopped with "this model needs at least one
  --box". Its licence link now points to the authors' checkpoint folder, as MedSAM's card does; the GitHub repository
  it linked carries only the code's Apache-2.0 licence.
- Listed one more public medical port, HoloCT (`holoct`, 3D CT and text). Accuracy check v2: FAIL, 22 of 42 rows pass
  (8 fail, 12 NO-DATA). It has no tt-med adapter; run it through its port. Numbers are copied from its public page at
  v0.1.0.
- A scored result with rows that have no verdict now counts them apart from the failed rows (registry `v2_record`).
  Before, every row that did not pass would have been named a fail. No cell of another port changes.
- Fast-FoundationStereo speed cell now gives its v0.4.0 release: 135.31 ms `fast`, 331.85 ms `accurate` (it read
  134.2 and 135.3 ms under 0.3.0's profile names). Nothing was re-scored.
- Qwen4 and CellGemma: their accuracy check v2 rows are published on each port's page; the table links them and
  gives rows per profile (registry `v2_record` fields `page`, `accurate`, `fast`). Both stay FAIL.
- `docs/VALIDATION.md` says when the pre-registration first appears in the public history.
- Quickstart uses `midnight` (accuracy check v2 PASS) instead of `rad-dino` (FAIL).
- Listed four more public medical ports: NV-Segment-CT (`nv-segment-ct`), the MONAI pack (`monai-swin-unetr`,
  `monai-retinanet-lung`), vSHARP (`vsharp`) and MedASR (`medasr`). They have no tt-med adapter; run them through their
  ports. New listed-only tasks: `detect`, `reconstruct`, `transcribe`.
- Accuracy: NV-Segment-CT 11 rows PASS and 2 NO-DATA; Swin UNETR 6 PASS; RetinaNet 5 PASS with thin margins; vSHARP
  NO-DATA in strict v2 (its M4Raw check passes 8 of 8, its fastMRI check has not run); MedASR 14 PASS, with a word error
  rate of 0.47 on doctor-patient conversation. All are the `accurate` profile. Numbers are copied from each port's
  public page. New registry field `port_gate` for a v2 gate that a port ran itself.
- Docs wording only: the machine the numbers were measured on is now called "the test PC". No code, number or link changed.
- Docs and registry text only, no code: the MedSAM and RAD-DINO speed cells now give their v0.3.0 releases, 179.6 ms
  and 14.3 ms (they read 169.6 ms and 13.1 ms, from earlier releases), and the pages now say that Qwen4 and CellGemma,
  whose results are not published yet, are both FAIL in accuracy check v2 (8 of 12 and 25 of 50 rows pass). Nothing was
  re-scored.
- The model table, `tt-med list` and `tt-med info` show those two as "FAIL: n of m rows pass (k fail), results not published yet"
  instead of "in progress" (registry field `v2_record`; display only).

## [0.6.2] - 2026-12-24

### Added

- `hf_package` in the registry: the port's tt-model container package on the Hugging Face Hub (always
  `1c99/<port>`), shown by `tt-med info` as a URL. Set for the 8 packages on the Hub: `totalseg`, `nnunet-resenc`,
  `rad-dino`, `midnight`, `gr00t-h`, `cosmos-h-dreams`, `fast-foundationstereo` and `medgemma-2`
  (`1c99/medgemma-2-p150`, port v0.2.1).

### Changed

- MedGemma 2: the README gives the corrected-reference re-score that medgemma-2-p150 0.2.1 ships, a
  separate result next to the one on record. A defect in the fp32 CPU reference (`embed_scale` left in bf16) was
  found on 2026-12-23. Re-scored with corrected references, the first run gives FAIL, 28 of 64 rows pass (on
  record: 29 of 64), and the later measurement of the fixed `accurate` profile FAIL, 36 of 64 (on record: 39 of
  64); both PARTIAL, as the 8 rows of one sample cannot be re-scored. The verdict and the row counts in the model
  table stay the first run's.
- Fast-FoundationStereo speed cell: 134.2 ms `fast`, 135.3 ms `accurate` per traced 480 x 640 pair, measured on
  2026-12-22, from the three more custom kernels that fast-foundationstereo-p150 0.3.0 ships (181.8 and 183.0 ms
  before them). Its accuracy check v2 verdict stays the first run's.
- The speed dates under the model table now run to 2026-12-22.

## [0.6.1] - 2026-12-20

### Changed

- Fast-FoundationStereo speed cell: 181.8 ms `fast`, 183.0 ms `accurate` per traced 480 x 640 pair, from the fused
  geo-lookup kernel that fast-foundationstereo-p150 0.2.0 ships (240.9 and 242.1 ms before it, same A/B run). Its
  accuracy check v2 verdict stays the first run's.
- TotalSegmentator speed cell: served sample CT 916.2 ms `fast`, 855.6 ms `accurate`, with the device tile I/O and
  the swept conv3d output blocks that totalsegmentator-p150 0.2.4 ships (977.7 and 983.1 ms before them). Every
  device output is bit-identical.
- nnU-Net ResEnc speed cell: it also gives the `msd-spleen` tile forward on the device, 447.0 ms `fast` and 457.8
  ms `accurate`, with the swept conv3d output blocks that nnunet-resenc-p150 0.2.3 ships (527.0 and 535.0 ms
  before them). Every device output is bit-identical.
- The speed dates under the model table now run to 2026-12-19.
- CI installs `torch==2.11.0` and `torchvision==0.26.0` (CPU wheels), the versions of the test PC's reference
  environment and tt-metal `18b718f8`, instead of the newest wheels.

## [0.6.0] - 2026-12-18

### Added

- Fast-FoundationStereo (`fast-foundationstereo`, port fast-foundationstereo-p150): NVIDIA's C-Fast-FoundationStereo
  stereo disparity network, a general (not medical) model under the NVIDIA Open Model Agreement. Its accuracy check
  v2 result is **FAIL**, the first run of 2026-12-15, linked to the port's `docs/ACCURACY.md`: `accurate` 27 PASS,
  1 FAIL; `fast` 7 PASS, 21 FAIL. Speed: 241.0 ms `fast`, 242.2 ms `accurate` per traced 480 x 640 pair. tt-med has
  no adapter for its stereo call yet (new task `stereo`, listed only); run it through its port.
- A registry entry may read its accuracy check v2 rows from the port's `cleanroom-v2/results.tt-med.json`, the same
  rows in tt-med's schema, when the port's own runner writes another schema to `results.json`.
  `scripts/sync_accuracy.py` picks that file when the port ships it.

### Changed

- MedGemma 2 (`medgemma-2`) shows its accuracy check v2 result: **FAIL**, the first complete run of 2026-12-17 (29 of
  64 rows pass: `accurate` 17 PASS, 15 FAIL; `fast` 12 PASS, 20 FAIL), the verdict linked to the port's
  `docs/ACCURACY.md`. That page also gives a later, separate measurement of the fixed `accurate` profile (still FAIL,
  39 of 64), which does not replace this verdict.
- MedGemma 2 speed cell: `accurate` decode is 41.3 tok/s, the fixed `accurate` profile medgemma-2-p150 0.2.0 ships
  (it was 42.0 with the earlier settings); `fast` is unchanged at 43.3.
- The speed dates under the model table now run to 2026-12-18, when the newest speed rows were measured.

## [0.5.2] - 2026-12-18

### Added

- MedGemma and MedGemma 1.5 (one port, medgemma-4b-p150) show their accuracy check v2 result: **FAIL**, the first
  complete run of 2026-12-17, the verdict linked to the port's `docs/ACCURACY.md`. Each row counts its own
  checkpoint's rows (MedGemma: `gate` and `heldout`; MedGemma 1.5: `gate-1.5` and `heldout-1.5`). The port page also
  gives a separate post-fix measurement of its fixed `accurate` profile, which does not replace this verdict, and task
  accuracy against the dataset answers as context.
- `docs/GATES_V2_2_TASK_ADDENDUM.md` (the task-accuracy method for the language-model ports, registered before any
  task score) and `docs/GATES_V2_2_NOTE_2026-12-17.md` (the sha256 of medgemma-4b's post-fix outputs, recorded
  before they were scored), which that page cites.

### Changed

- MedGemma and MedGemma 1.5 speed cells: `accurate` decode is 32.2 and 32.1 ms/token, the fixed `accurate` profile
  medgemma-4b-p150 0.2.0 ships (it was 29.8 and 29.6 with the earlier settings). The MedGemma 1.5 evidence pointer
  names `packaging/evidence/p150/wavefive-r7-9700x/`, which holds both its speed folders.

## [0.5.1] - 2026-12-17

### Fixed

- The MedGemma 1.5 entry's evidence pointer named `packaging/evidence/p150/wavefive-r7-9700x/medgemma-1.5-4b-it/`,
  which medgemma-4b-p150 no longer ships since its v0.1.1; it now names the shipped
  `packaging/evidence/p150/wavefive-r7-9700x/speed/medgemma-1.5-4b-it/`, where its speed cell is read from.

## [0.5.0] - 2026-12-17

### Added

- Accuracy check v2 results for 9 ports (FleXray, H-optimus-0 with stand-in weights, MedSAM, Midnight, nnU-Net
  ResEnc, RAD-DINO, TotalSegmentator, GR00T-H, Cosmos-H-Dreams): the README model table gains the port verdict and the
  rows per profile; MedGemma, MedGemma 1.5, MedGemma 2, Qwen4 and CellGemma stay "in progress".
- Registry fields `validation: published` and `accuracy` per entry, filled from each port's `results.json` by
  `scripts/sync_accuracy.py`; a test keeps them equal. `tt-med list` shows the verdict and `tt-med info` the rows per
  profile, only for those entries.
- `tt-med ci-device`: runs every port's device suite from its `packaging/ci/suite.yaml` against the pinned tt-metal
  `18b718f8`, writes junit and a summary, and fails on any failure the port's card does not list.
- `tt-med bench`: the card's warm speed rows per port against a committed baseline (`packaging/ci/bench_baseline.json`),
  with a 15% regression threshold, AICLK and host load recorded per run, and an A/A noise floor.
- `docs/CI.md`: both commands, the manifest format, and a cron or systemd-timer schedule for a local device host.
- `docs/GATES_V2_PREREG.md` and `docs/GATES_V2_1_ADDENDUM.md`: the accuracy check v2 rule, registered before any v2
  measurement.

### Changed

- `docs/VALIDATION.md` and the README's Validation section describe accuracy check v2 in plain words. The v1 frozen
  gates are not part of the public release.

## [0.4.0] - 2026-12-15

### Added

- `tt-med preflight`: checks the tt-kmd driver, firmware bundle, visible cards, 1G hugepages, kernel command line,
  tt-metal commit and Python environment against the tested host, and prints PASS, WARN or FAIL with a fix.
- `tt-med list --markdown`: the README model table, rendered from the registry.
- Registry fields `speed` and `gates`, a top-level `validation` switch, and `public_label`, the one source of the
  status label every README shows.
- CI on GitHub Actions (ruff and host tests), `CONTRIBUTING.md`, `SECURITY.md`, this changelog.
- `docs/USAGE.md` and `docs/VALIDATION.md`.

### Changed

- README rewritten as a short landing page; command and flag reference moved to `docs/USAGE.md`.
- After `pip install`, tt-med looks for port clones in the current directory when `TT_MED_PORTS_ROOT` is unset.
- `tt-med list` and `tt-med info` print the public status label and the speed cell. Parity verdicts, gaps and the
  headline numbers appear only once the registry's `validation` switch is `published`.
- The CellGemma speed cell is in ms per token, as in its port README.
