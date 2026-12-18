# Accuracy gates v2.2: task-accuracy addendum for the four language-model ports

Status: registered 2026-12-17, before any task score of the v2 outputs is computed. It adds a task-accuracy
report next to the v2 verdicts of medgemma-4b-p150, medgemma-2-p150, cellgemma-p150 and qwen4-35b-a3b-p150. It does
not touch `GATES_V2_PREREG.md` or `GATES_V2_1_ADDENDUM.md`: `K`, the floors, the metric types, the distances, the
verdict rules and every published v2 row and verdict are unchanged.

## 1. What this report is and is not
- **Context only.** The task report says how often each arm gets the answer right against ground truth. It is
  printed next to the strict v2 verdict and never replaces it. A v2 FAIL stays a FAIL whatever the task numbers say,
  and no task result is a gate.
- **The label.** A task row is labelled **"task parity"** when the 95 % paired-bootstrap CI of `acc(device) -
  acc(fp32)` lies inside `[-T, +T]`, with `T = max(1.5 * |acc(bf16) - acc(fp32)|, 0.02)` (2 percentage points). Any
  other result is labelled **"task parity not shown"**, with the CI printed. The 1.5 factor matches the v2 `K`. The
  card wording is: "Task accuracy vs ground truth (context, not the v2 verdict): ..."
- **Disclosure.** The device, `ref_fp32` and `ref_bf16` outputs listed in section 6 already existed when this
  addendum was written: they are the outputs of the committed clean-room v2 runs. No task score of them had been
  computed. Two caveats:
  1. medgemma-4b's shared `eval.py` (`run_vqa_rad`, `run_medqa`) prints one `row= gold= pred=` line per item. The
     committed device log (`cleanroom-v2/device.log`) therefore holds 1,600 such lines. Those functions also return
     an accuracy, which the clean-room adapter discards. Nobody aggregated, read or recorded a task score from these
     lines or from the reference runs. Writing this addendum took only a line count.
  2. Older v1-era task numbers in the repositories (for example medgemma-4b `eval/results_fp32_cpu.json`) come from
     other hosts and other code. They are not inputs to this report.

## 2. The three arms
For each scored item, all three arms come from the same saved v2 output files (section 6), with no new run:

- `fp32`: `ref_fp32` (CPU, float32, canonical WAVEFIVE environment)
- `bf16`: `ref_bf16` (CPU, bfloat16, the v2.1 kernel choice where recorded)
- `device`: the p150a output, once for each shipped profile (`accurate`, `fast`)

Answers are re-derived from the saved tensors with the port's existing extraction rule, never parsed from logs. A
file whose sha256 differs from section 6 voids its rows ("not scored: output changed").

## 3. Statistics (all ports)
- **Item set.** Every item of the v2 split, in split order. The N is fixed by the split. No item is dropped. An
  unparsable answer counts as wrong.
- **Point estimate.** The accuracy of each arm, and `D = acc(device) - acc(fp32)`. `acc(bf16) - acc(fp32)` is
  also reported.
- **CI.** Paired percentile bootstrap, 10,000 resamples.
  - Each resample draws N item indices with replacement and applies them to all three arms at once.
  - Generator: `numpy.random.default_rng(20261217)`, with one generator per row, created in the row order of
    section 5.
  - The 2.5th and 97.5th percentiles of `D` give the 95 % CI. The same resamples give the CI of `bf16 - fp32`.
- **McNemar.** Binary metrics get an exact McNemar test of device against fp32, and of bf16 against fp32: a
  two-sided binomial test on the discordant pairs with p = 0.5. The discordant counts (b, c) and the p-value are
  printed. A continuous metric (token F1) gets the bootstrap only.
- **No correction for multiplicity.** The labels are descriptive.
- **Reporting.** Every row is reported, whatever it shows. Pass = parity, not-shown and not-assessable rows are
  printed alike.

## 4. Per port

### 4.1 medgemma-4b-p150
- **Data.** Both datasets are local on the PC: MedQA test (`medqa/data/test-00000-of-00001.parquet`, 1,273 rows,
  label `Correct Option`) and VQA-RAD test (`vqa-rad/data/test-00000-of-00001-e5bc3d208bb4deeb.parquet`, 451 rows,
  label `answer`).
- **Samples.** The frozen v2 splits of `eval/splits.json` (seed 20261021): `gate` and `heldout`, 100 MedQA rows and
  100 VQA-RAD rows each.
  - `gate` and `heldout` run google/medgemma-4b-it.
  - `gate-1.5` and `heldout-1.5` run google/medgemma-1.5-4b-it on the same rows.
- **Metrics.** The existing `eval.py` rules:
  - `medqa_accuracy`: the argmax of the saved four letter logits (`medqa.<row>.letter_logits`, letters ABCD)
    equals `Correct Option`. Binary.
  - `vqa_rad_closed_accuracy`: over the items whose gold answer `post.is_closed` marks closed. The prediction
    `post.closed_prediction(post.decode(processor, tokens))` equals `post.normalize_answer(answer)`. Binary. The
    closed count is fixed by the dataset labels.
  - `vqa_rad_open_em` (binary) and `vqa_rad_open_f1` (continuous): `post.exact_match` and `post.token_f1` over the
    open items.
- **Primary rows.** Per checkpoint (4b-it, 1.5-4b-it) x metric x profile, pooled over gate and held-out (N = 200
  MedQA, and the closed or open subset of 200 VQA-RAD rows).
- **Secondary rows.** The same metrics per split.

### 4.2 medgemma-2-p150
The v2 set is 4 samples × 2 weight sources (`text_question`, `vqa_rad_test_0000`, `text_long`, `cxr_describe`). Only
`vqa_rad_test_0000` has a dataset label: VQA-RAD test row 0, in the local parquet above. `text_question`,
`text_long` and `cxr_describe` have no stored label, and adding one now would be a post-hoc choice.

**Label: "task parity not assessable (N = 1 labelled item)".** The only output is a descriptive line: for each
source and arm, whether `vqa_rad_test_0000`'s greedy answer (the saved `.tokens`, closed rule of 4.1) is right. It
has no CI and no McNemar test.

### 4.3 cellgemma-p150
The v2 set is 5 samples: `tahoe_panobinostat`, `k562_myc`, `k562_gata1`, `k562_myc_gata1` and
`tahoe_panobinostat_c1`, covering 3 distinct perturbations. Neither the PC nor the Mac holds measured
post-perturbation expression. The pinned google/cellgemma-e4b snapshot has only `controls_sample.json` (control
cells), `decoders/<dataset>/mean_delta_global.json`, `kg_sentences.json` and the decoders. The measured sources are
open: Replogle et al. 2022 K562 Perturb-seq for MYC and GATA1, and Tahoe-100M for Panobinostat on A549.

**Label: "task parity not assessable (no local measured data; 3 perturbations)".** No CellGemma task number is
reported under v2.2. A later addendum may add top-k overlap and Spearman against measured pseudobulk differential
expression. It must name the files, their sha256 and the gene mapping, and it must be committed before those files
are downloaded or read.

### 4.4 qwen4-35b-a3b-p150
The v2 set is 16 prompts with no labels: 8 raw-text completions (`samples/prompts.json`) and 8 chat questions
(`samples/heldout_chat.json`). **The existing outputs carry no task score: "task parity not assessable on the v2
outputs".**

An optional new arm is pre-registered here. It is not run by this addendum, needs new streamed fp32 and bf16 CPU
references and new device runs, and stays labelled as new evidence beside the v2 result.

- **Dataset.** MMLU, `cais/mmlu` config `all`, split `test` (MIT, open download).
- **Recording before any arm runs.** The revision sha and file sha256 are recorded in a separate commit before any
  arm runs.
- **Samples.** `numpy.random.default_rng(20261217).permutation(len(test))[:200]`, in that order, N = 200. No
  dropping.
- **Prompt.** Raw text, no chat template, zero-shot:

  ```
  The following is a multiple choice question about {subject with "_" replaced by " "}.

  {question}
  A. {choices[0]}
  B. {choices[1]}
  C. {choices[2]}
  D. {choices[3]}
  Answer:
  ```
- **Metric.** `mmlu_accuracy` is whether the argmax over the next-token logits of `" A"`, `" B"`, `" C"` and
  `" D"` after the prompt equals `answer`. Each letter must be a single token, or the arm is NO-DATA. The arms and
  statistics follow sections 2 and 3, with the device in both profiles.

## 5. Row order
The rows are scored in this order:

1. medgemma-4b primary rows: checkpoint 4b-it, then 1.5-4b-it; metric in the order of 4.1; profile `accurate`, then
   `fast`.
2. The medgemma-4b secondary rows, in the same order, split `gate` before `heldout`.
3. The descriptive line of medgemma-2.
4. The qwen4 MMLU rows, if that arm is ever run.

## 6. Files to be scored (sha256)
These are the clean-room v2 outputs on the WAVEFIVE PC, at `eval/cache/v2/` of each port. They are not committed
(ignored cache). Every fp32 and bf16 file matched its `eval/v2/reference_manifest.v2.json` entry on 2026-12-17, and
every device file matched `device_outputs` of its committed `results.json`.

**medgemma-4b-p150** (port commit `223d75a68a8bfdfc64875017f54a3f2ff4b0ad13`)

| file | sha256 |
|---|---|
| gate.fp32 | 43566951616cfb12a7df0a455de51100f51443529890176a75289a7291fa10b9 |
| gate.bf16 | 25f0f30e496e2111193bbbcf4a71e0e0218ed7d7b14e5dd543765af35804db08 |
| gate.device.accurate | bfbd758f42d42253d169e2829113f31ee0ddfbb2af83f8114b30b5c74ab61bc3 |
| gate.device.fast | 2938a1c6dd960061a1467df1aa883a07c9fd49e0d8e26067714da3b741041424 |
| heldout.fp32 | 985b4baa2cf74efee3571a61c3b11e862b11e3df29e8c2e5ce7215c5be561c80 |
| heldout.bf16 | bd3d2ca9c297d944a8213788ec8e75ff46591f80f6d94eb578046d5654e65bbc |
| heldout.device.accurate | 25a5fc398933d673b93efb406c21c61b788efe91d9fb12b41bf1d02aebd278b0 |
| heldout.device.fast | 2860add1096902503b4d7338fb94d713cd13f522b2117dbee0f20cade6e72af3 |
| gate-1.5.fp32 | 94c43bc4df604a4532f1b85962ceeb989fa20b7a43f4912cfb6a825808e9c882 |
| gate-1.5.bf16 | 5cdf693fc5fdca8bdefdf79a4c7fcbe807418cd47d5c5e28c5ec5d4b4ccb610b |
| gate-1.5.device.accurate | d3ad6409381b3d2dba1413ff8298f33633b5e37aa5d49f065a3a7578f99fe67d |
| gate-1.5.device.fast | 31df1f3c6e48b8a227fcbe00a6dd0fe9e9d401604715ac55634ef2ff06b1b907 |
| heldout-1.5.fp32 | ea004696d82f76778f523cb9992877c3baadfa21046620f3f8c7d4829f19319c |
| heldout-1.5.bf16 | 13bb2f1968fff6ddc32ad716c1f902cfa088d1412e5f03c1ea00688fb92d7d16 |
| heldout-1.5.device.accurate | 2e520c81e7c3243fdcce98979c27c87b2874a15f830da11ce63e13822f988655 |
| heldout-1.5.device.fast | a72b5739a20627465e1bbade5102d9036f873a6d6ec4c114fa9f7a3906355ca4 |
| medqa test parquet | 2e2634bd8320931ecdd6b1a5d3f0e5e2a92730ca37d10dd2336b03ee2e8db9eb |
| vqa-rad test parquet | eb520bdab1116dd4f420120da19049d2315389fa126d031f65ec42e153264ea7 |

**medgemma-2-p150** (port commit `20d1ac30673a6eb63a3cfa0dbbeb79ff2d9805c9`; only the `vqa_rad_test_0000` entries are
read)

| file | sha256 |
|---|---|
| gate.fp32 | 9d56db21a5418c03d181c20ccf95296e7af64386243678a920f78e6da4b308e8 |
| gate.bf16 | e69b729557912874b77e077d26df35689352abb29d49eadae45db56f9e407863 |
| gate.device.accurate | 2cce9103667f51d3b34584e446b28d0ecf1204a96b38142bbe18c32caec9526d |
| gate.device.fast | c6f257971b37423b2f352893182b40d56c7297f8d88baef81f7955952a2218a3 |
| gate-gemma4.fp32 | 4da7a0a2b194cdc60281e6d5858cf81c3e14fa64902cc0987ac790732b0b128b |
| gate-gemma4.bf16 | aa41c512c758fa8a196c75c0221d7c619fe07b232aaf6574a23444efe5ef4579 |
| gate-gemma4.device.accurate | 5767a69307ed3aed77db9e607224cc397ac7613415a82503e6b4f4c5dfcfc0ff |
| gate-gemma4.device.fast | f58146f296305f88c0ba0ed420a050be1c66ca92906e62da47471b3aada5365a |

**Not scored under v2.2, hashes recorded for completeness:**

- medgemma-2 held-out files:

  | file | sha256 |
  |---|---|
  | heldout.fp32 | a06287173b79bf4fdfd8de842563f2365f2d02a05d4e0334f623918ea667f9a8 |
  | heldout.bf16 | b911baef15586a9b79ac7697999ea74d9b00c9d2a45a20386c24b4261545811b |
  | heldout.device.accurate | d3f88aba134a724fe8a4d7c0e5e6e31e92896e807f2ddb0f95816aaf6719291c |
  | heldout.device.fast | d4de43af019101aeba586ccd3d0bbdefdd7194bb8ea498ac77ca8ace2ce8902f |
  | heldout-gemma4.fp32 | 28f7565e9fa7e7f07d915c41c3ab09c11b4eef1b259abd14536c2b5fac1d64d2 |
  | heldout-gemma4.bf16 | a0253d2e89466d2eea31810da8ac29132f54adc1264e3beb4593dd0f1984d0fe |
  | heldout-gemma4.device.accurate | 4e316df18bfc2c62273ef681959a9b40764ed5ba997c891d38a27de87831f1ae |
  | heldout-gemma4.device.fast | 3da975de050daeccc4bd581d540d8d0a7b20fdc59f84d3874dd604a531dd9f07 |

- cellgemma-p150 (`e867cfe8222fa6b6d92b87525343f18767ec195f`):

  | file | sha256 |
  |---|---|
  | gate.fp32 | 63229d8093eccc3960a931eb2c78b802dfe0a30298d1b692ab96aee07cdd797a |
  | gate.bf16 | 972891ef7f1d1b127ed400b543e99067a45aec8cda0cc29bdf00c3039665096b |
  | gate.device.accurate | 4cc1a104bb8d215737c643a61ba83465355c30429f5b1bd4354d45961cb7b12d |
  | gate.device.fast | a5260886ea431cb51a5074d2f12a10adc7a396036d782820b67ecb0eeb60b45e |
  | heldout.fp32 | 253f292a8cab0fe53b3d3dc11b7ca1443fbd2c8b38af57f26faaeed442e1257a |
  | heldout.bf16 | 23bed95a0c557f9e70ccb6d5a13d3d2411562b48812be7fc21cc5c039f66f052 |
  | heldout.device.accurate | 96ad4ead09108d1b494f1b7e5132013d1d4277a088903f7b4815ccbc96a13805 |
  | heldout.device.fast | 77840700fae3ad527506138a3997555ff077559111284925e6d30bad125a825c |

- qwen4-35b-a3b-p150 (`3befd7f97f218cac4e56ba5683318da2606609fd`):

  | file | sha256 |
  |---|---|
  | gate.fp32 | cead60cd4d3bea9f47779470f02171f1f60004cefdd072df731c6f57a91046ce |
  | gate.bf16 | 0046e711d1c58faf500eca5eb43ae941bf2204980296fd3953bb3e5d190484f9 |
  | gate.device.accurate | 2375c80122492129225d15da47dc82309af493e3152a62becd39eeb33206a264 |
  | gate.device.fast | 6f1d97e4917e13aafdc856ff6c2d498b5864213200ff9ae5f0f7696ae9fc6989 |
  | heldout.fp32 | fcf37396e8c6798b562f324635e175ca4dcec3dd4dcf130824373b85221f5cdd |
  | heldout.bf16 | 6f35638607c6a606bf9579e2b5d6fdc195741630cfbbbdb946d7c3b744fa9f91 |
  | heldout.device.accurate | 8bb3fbba20175e188e4ae958a255338a51942c5677b9dbbe76d985b409abf394 |
  | heldout.device.fast | ed577e65f5d434771ee4b7a4954aa372a2bbeb52c56498ccd4b277f928ed361a |

## 7. Re-runs after a fix
A device-side accuracy fix allowed by the validation rules writes new device outputs and a new v2 `results.json`
beside the old ones. The old FAIL stays in history. A task report for the new outputs uses this addendum unchanged:
it records the new files' sha256 in a dated note before scoring, and both the old and the new task rows are shown.
