# Accuracy gates v2.1: addendum to the v2 pre-registration

Status: registered 2026-12-16, before the device v2 run of any port that has not yet had one. It adds two rules to
`GATES_V2_PREREG.md` and discloses how the ports measured before it applied them. `K`, the floors, the metric
types, the distances and the verdict rules of v2 are unchanged, and no v2 result already published is re-scored.

## 1. What `ref_bf16` may change
`GATES_V2_PREREG.md` section 1 defines `ref_bf16` as the upstream code after `model.to(torch.bfloat16)`, every op
in bfloat16. One standard applies to every port:

- **Allowed:** a kernel or memory-layout choice that keeps every op's inputs and outputs in bfloat16, for example
  handing `torch.matmul` a column-major right operand. Only the order of the float32 accumulation inside a kernel
  may change. The adapter records the choice in the manifest's split inputs, with a measured probe of how many
  outputs it moves, and commits it before that port's first v2 reference run.
- **Not allowed:** running any op in a wider type than bfloat16 to stand in for a missing bfloat16 kernel
  (emulation). Such a reference is `not_computable` (section 2).

medgemma-4b and medgemma-2 use the allowed kind (`bf16_kernels`, column-major right operand; about 3 in 10,000
outputs move by one bfloat16 step). nnunet-resenc and totalsegmentator refused the forbidden kind.

## 2. When a reference is `not_computable`
`GATES_V2_PREREG.md` section 5 names one reason: the reference does not fit in RAM even streamed. A second reason
is added: an op of the upstream network has no bfloat16 CPU kernel in the canonical torch, so `ref_bf16` cannot
run. The evidence must hold at least one logged attempt per network that raised on the WAVEFIVE CPU in the
canonical environment, and the manifest entry carries the error as its reason.

## 3. Disclosure for the ports measured before this addendum
- **totalsegmentator** (`fbe23ef`). The first reference run raised `NotImplementedError` on the bf16 reference of
  `total_v3/fast:small` (`cleanroom-v2/refs.log`). The adapter entry that records it as `not_computable` was
  committed after that run, and before the manifest and any device run. The complete adapter was therefore not
  committed before every v2 reference run. The other references of that first run were kept only where their files
  still matched their entries (`refs --resume`).
- **nnunet-resenc** (`3ecd8e8`). The adapter declared every bf16 reference `not_computable` before any reference
  run, without a logged attempt. The attempt section 2 asks for was run on 2026-12-16
  (`cleanroom-v2/bf16_attempt.log`, `10df2b1`) and raised the same error.
