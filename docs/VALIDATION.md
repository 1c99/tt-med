# How validation works

Every port is checked with accuracy check v2: its output on the p150a is compared with the output of the same model
in fp32 on a CPU, with the same weights, the same pre-processing and the same inputs.

## The bf16 envelope

The p150a computes in lower precision than an fp32 CPU, so its answer always differs a little from the fp32 answer.
To judge how much difference is normal, the same model also runs in bf16 on the same CPU.

- `e_ref`: how far the bf16 CPU answer lands from the fp32 answer. This is the bf16 envelope: how much the answer
  naturally moves at bf16 precision.
- `d_device`: how far the p150a answer lands from the fp32 answer, measured the same way.
- A row passes when `d_device` is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The floor
  depends on the kind of metric and keeps a row from asking for more precision than a bf16 number carries.

The rule, the factor and the floors were registered before anything was measured
([GATES_V2_PREREG.md](GATES_V2_PREREG.md)). That file first appears in this repository's public history in a commit
dated 2026-12-17 (`ac97bd0`), after the first scores of 2026-12-15; the commit that added it on 2026-12-15 at 14:33
KST (`44dd8cb`) is in the development history, which is not public, so readers cannot check that date. The [addendum](GATES_V2_1_ADDENDUM.md) of 2026-12-16 adds two rules and
discloses how the ports measured before it applied them; it changed no constant, and no result already measured was
re-scored.

Commit hashes in the addendum and in the ports' accuracy pages are from the development history, which is not
public. Except for HoloCT (see below), each port's `results.json` records the commit of its run, and its
`build_info.json` records the sha256 of the `code/` folder a release ships.

## Where the numbers come from

- Every fp32 and bf16 reference was recomputed from scratch on the CPU of the test PC (AMD Ryzen 7 9700X),
  and every device row ran on its p150a. The evidence folders are named `cleanroom-v2` for this reason.
- Each port with published results, except HoloCT (see below), ships
  `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json` (every row with `d_device`, `e_ref`, the bound
  and the verdict), the logs of the run and `eval/v2/reference_manifest.v2.json` (the sha256 of every reference; the
  reference tensors themselves are not shipped).
- For those ports, `docs/ACCURACY.md` and the README are rendered from that `results.json`, and a check re-reads it
  before release.

NV-Segment-CT, the MONAI pack, vSHARP and MedASR do not ship a `cleanroom-v2` folder. Each ran the same rule as its
own gate, with references made on the test PC and its own result files. The registry names those files (`port_gate`),
and a test compares the row counts with them. Their pages say how the inputs, rows and floors were fixed.

HoloCT ships a `cleanroom-v2` folder in its own layout: `results.json` with every row, and the generated texts in
separate files. It has no run logs and no `docs/ACCURACY.md`. Its `results.json` records no commit and it ships no
`build_info.json`; its reference manifest (`eval/v2/reference_manifest.v2.json`) records the development commit of the
references. Its README gives the counts and the failed rows, and its `docs/GATES_PREREG.md` was registered before any
reference or device output existed. Two operations of its bf16 reference are the port's own definitions, registered
before the references were made: torch has no bf16 3D average pooling on the CPU, and its bf16 3D convolution was too
slow. The registry holds the record (`v2_record`), and a test compares it with that `results.json`.

vSHARP is the exception to the rule as written: torch has no bfloat16 FFT, so its strict v2 status is NO-DATA. Its
separate M4Raw check computes each FFT in complex64 and rounds it. It passes 8 of 8 rows, and the table keeps the
verdict NO-DATA. Its first registered check, on fastMRI, has not run.

## Verdicts

- **PASS** / **FAIL**: inside or outside the bound. A FAIL stays a FAIL.
- **NO-DATA**: the bf16 CPU reference cannot be computed, so there is no envelope. The p150a output is still
  compared with fp32, and that value is shown. A row is also NO-DATA when the bf16 run gives the same output as fp32
  (HoloCT's answer and token-agreement rows), since it then sets no envelope.
- **NOT-GATED**: the metric does not compare with fp32 (for example a batch run against a single run). It is
  reported, not gated.
- **INCONCLUSIVE**: a reference is missing or does not match its manifest.
- A port is FAIL if any row fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any row passes, else
  NO-DATA.

## Profiles

A port runs up to two precision profiles, `accurate` and `fast`. The ports with a `cleanroom-v2` folder report both.
vSHARP and MedASR ship `accurate` only, and the gates of NV-Segment-CT and the MONAI pack did not measure `fast`. Several ports store `fast`
weights in bfp8, which is less precise than bf16 by design, so a `fast` row can fall outside the bf16 envelope. Such
a row keeps its FAIL, and its agreement with fp32 is shown next to it. No separate envelope is made for `fast`.

Not every FAIL is a `fast` miss: H-optimus-0 (stand-in weights) also misses 2 rows in `accurate`, which uses bf16
weights. The cause is not established.

## What this does not measure

- **Agreement, not accuracy.** These checks measure agreement with fp32, not clinical accuracy against ground
  truth. Several evaluation sets may be in the models' training data.
- **Stand-in weights.** H-optimus-0 ran stand-in weights of the same architecture, because its weights are gated.
  Its result says nothing about the real H-optimus-0 weights.

## Results

The README model table gives each port's verdict. For a port whose results are published it also gives the rows per
profile, and every row with its numbers is on the page the verdict links to (most often `docs/ACCURACY.md`; for
HoloCT it is in `results.json`, which its README links). Qwen4 and CellGemma were scored on
2026-12-17 and both are FAIL (8 of 12 rows pass for Qwen4, 25 of 50 for CellGemma); their rows are in each port's
`docs/VALIDATION.md`. These two ports do not ship a `cleanroom-v2` folder.
