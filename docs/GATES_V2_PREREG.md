# Accuracy gates v2: pre-registration

Status: registered 2026-12-15, before any v2 measurement. This file fixes the rule, the constants and the
procedure. It holds no measured value. Changing `K`, a floor, a distance or a verdict rule after any v2 number
exists is forbidden. A later change needs a new pre-registration with a new version, committed before its own
measurements, and the v2 results stay published as they were.

## 1. What a v2 gate compares
For every gated metric of a port, three outputs exist for the same input, the same seed and the same noise
tensors:

- `ref_fp32`: the upstream model run in float32 on the CPU of the WAVEFIVE test PC (AMD Ryzen 7 9700X), in the
  canonical host environment of section 5.
- `ref_bf16`: the same upstream code on the same CPU and environment, with the weights and the floating-point
  inputs cast to bfloat16 and every op run in bfloat16 (`model.to(torch.bfloat16)`). Integer inputs (token ids,
  label maps) are unchanged. The output is cast back to float32 for the metric, which is exact.
- `device`: the port's output on the WAVEFIVE p150a, in each shipped precision profile.

`m(x, ref_fp32)` is the port's existing metric of output `x` against `ref_fp32` (PCC, NRMSE, Dice, token
agreement, PSNR, and so on), with its existing definition and aggregation over samples. A metric that does not
compare an output with `ref_fp32` (batch against single run, trace against eager, negative controls, scores
against ground truth labels) is not a v2 gate. It is still run and reported under its own rule.

## 2. The rule
Each metric has a type (section 3). The type maps a metric value to a distance `d >= 0`, where 0 means identical
to `ref_fp32`:

    e_ref = d(m(ref_bf16, ref_fp32))
    d_dev = d(m(device,   ref_fp32))
    PASS  iff  d_dev <= K * e_ref + floor(type)

with `K = 1.5` for every metric and every port. The bound is the cost a bfloat16 run of the upstream code pays,
plus half of it again, plus a fixed floor that keeps a gate from asking for more precision than a bfloat16 output
carries.

## 3. Metric types, distances and floors

| type | metrics | distance `d` | floor |
|---|---|---|---|
| `similarity` | Pearson correlation (PCC), cosine, Spearman rank correlation | `max(0, 1 - s)` | `1e-5` |
| `agreement` | fractions of matching units in [0, 1]: token match, top-k overlap, voxel, pixel and label agreement, Dice, matching prefix, near-tie agreement | `max(0, 1 - s)` | `1e-3` |
| `relative_error` | NRMSE and other errors relative to the reference spread | `v` | `2e-3` |
| `abs_unitless` | absolute errors of quantities in [0, 1] (probability, IoU, AUROC, Dice) and gripper commands | `v` | `2e-3` |
| `abs_mm` | absolute position errors in millimetres | `v` | `0.1` |
| `abs_deg` | absolute rotation errors in degrees | `v` | `0.1` |
| `psnr_db` | PSNR in dB against `ref_fp32` | `10^(-v/10)` (MSE over peak squared) | `1e-5` (50 dB) |

Why these floors. bfloat16 keeps 8 significant bits, so one rounding of an output changes it by up to `2^-9`
(about `2e-3`) of its value. A relative or unitless absolute error below that is the cost of returning a bfloat16
number at all, so `relative_error` and `abs_unitless` floor at `2e-3`. For `similarity` and `psnr_db` that error
enters squared, `(2^-9)^2` is about `4e-6`, and the floor is the next power of ten, `1e-5`. `agreement` counts
discrete units, so a bfloat16 rounding moves it only at a near tie; its floor allows one unit in a thousand.
`abs_mm` and `abs_deg` floor at a tenth of a millimetre and of a degree, below what a surgical robot arm resolves.

A metric's type is fixed by its name with the ordered table `METRIC_TYPE_RULES` in
`tt_med_common/gates_v2.py` (first match wins). A port whose metric needs another type, or is not a v2 gate
(section 1), lists it in a committed `gates_v2.metrics.json` with the reason, before that port's first v2
measurement.

## 4. Verdicts
Each gate row is one (port, profile, split, metric) as the port already reports it. Its verdict is the first that
applies:

1. **NO-DATA** when a reference is recorded as `not_computable` in the manifest (section 5, with the reason), or
   when `ref_bf16` and `ref_fp32` are the same computation: their output tensors have the same `tensor_sha256`,
   so `e_ref` measures nothing.
2. **INCONCLUSIVE** when a reference is missing, its file does not match the manifest sha256, its manifest
   was not made in the canonical environment, or `e_ref` is not a finite number.
3. **FAIL** when the device value is missing or not finite, or `d_dev` exceeds the bound.
4. **PASS** otherwise.

`e_ref = 0` from two different computations (for example all tokens agree) is not NO-DATA: the bound is then the
floor alone.

A port's v2 verdict is FAIL if any row fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any row
passes, else NO-DATA. Every row is published with `d_dev`, `e_ref`, the bound and its verdict. A FAIL stays a
FAIL.

## 5. References and their manifest
All references are recomputed on the WAVEFIVE CPU. No reference, golden, sample continuation or manifest made on
any other machine is an input to v2.

The canonical host environment, set before Python starts:

| setting | value |
|---|---|
| `ATEN_CPU_CAPABILITY` | `avx2` (and `torch.backends.cpu.get_cpu_capability()` must report `AVX2`) |
| `MKL_CBWR` | `AVX2,STRICT` |
| `ONEDNN_MAX_CPU_ISA` | `AVX2` |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `torch.get_num_threads()` | `8` |
| torch | `2.11.0+cpu`, the WAVEFIVE tt-metal Python environment. A port whose upstream code needs another version records it and why. |

Each port writes one manifest, `reference_manifest.v2.json`, in the format of
`tt_med_common/refmanifest.py` (`schema: tt-med/reference-manifest/v2`):

- `host`: a fixed host label, the CPU model, the OS, the Python, torch and numpy versions, the ATen CPU capability
  torch reports, its thread counts, whether MKL and oneDNN are available, the canonical environment variables as
  set, and whether every canonical setting held. No host name, user name, address or home path.
- `port` and `port_commit`: the port and the commit of its code that made the references.
- `entries`: one per reference output, with its repo-relative `path`, `sha256` and `bytes` of the file, its
  `role` (`fp32` or `bf16`), the `sample` and `split`, and `tensor_sha256`, the sha256 of the compared output as
  little-endian float32 bytes. A reference that cannot be computed is an entry with `status: not_computable` and
  the reason, instead of a file.

A reference that does not fit in the 60 GB of RAM is first tried streamed, layer by layer, still exact float32.
Only when that also fails is it `not_computable`, and its metrics are NO-DATA.

## 6. Procedure
1. Commit this file before any v2 measurement. Commit the gate code and the manifest code with their host tests.
2. For one port at a time: commit its `gates_v2.metrics.json` if it needs one, then recompute `ref_fp32` and
   `ref_bf16` under `flock ~/.ram.lock`, write and commit the manifest.
3. Run the port's device evaluation under `flock ~/.p150.lock` against the new references, every profile, the
   gate and held-out splits, and evaluate every row with this rule.
4. The first complete v2 run of a port is its result. A rerun is allowed only after an infrastructure fault (card
   hang, process killed for memory), and every run, the faulted one included, is kept in the evidence.
5. Publish every row as measured.

## 7. Relation to the v1 gates
The v1 gates were thresholds frozen at each port's first green run. They stay unedited in the source repositories'
history. The public release does not ship them and makes no claim from them; its accuracy claims are the v2
results of this file, measured on the WAVEFIVE test PC.

## 8. Constants (machine-readable)
The gate code's host tests compare these values with the code.

```json
{
  "version": 2,
  "K": 1.5,
  "floors": {
    "similarity": 1e-05,
    "agreement": 0.001,
    "relative_error": 0.002,
    "abs_unitless": 0.002,
    "abs_mm": 0.1,
    "abs_deg": 0.1,
    "psnr_db": 1e-05
  },
  "canonical_env": {
    "ATEN_CPU_CAPABILITY": "avx2",
    "MKL_CBWR": "AVX2,STRICT",
    "ONEDNN_MAX_CPU_ISA": "AVX2",
    "OMP_NUM_THREADS": "8",
    "MKL_NUM_THREADS": "8"
  },
  "torch_threads": 8,
  "torch": "2.11.0+cpu"
}
```
