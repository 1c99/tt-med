# Changelog

All notable changes to tt-med are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
