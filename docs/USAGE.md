# Using tt-med

Reference for every command and flag. The [README](../README.md) has the short version.

## Commands

```bash
tt-med list                                            # every model, its task, status and licence
tt-med list --markdown                                 # the README model table
tt-med info     --model gr00t-h                        # evidence path, speed, licence, what blocks it
tt-med preflight                                       # is this host ready for the tt backend?
tt-med ci-device                                       # every port's device suite (p150a host; docs/CI.md)
tt-med bench                                           # every port's card speed rows against its baseline
tt-med segment  --model medsam   --input sample --box 77,186,140.5,292.5   # the port's shipped sample and its box
tt-med segment  --model totalseg --input ct.nii.gz --variant total/fast --seg-out seg.nii.gz
tt-med embed    --model midnight --input tile_224.png
tt-med describe --model medgemma --input cxr.png --prompt "Is there a pneumothorax?"
tt-med policy   --model gr00t-h  --input sample
tt-med worldmodel --model cosmos-h-dreams --input sample --frames-out frames.npy
tt-med llm      --model qwen4    --prompt "Summarise this in one line: ..." --weights-dir /path/to/Qwen4-35B-A3B
```

Every model command takes `--model` and `--backend cpu_fp32|tt`. The default backend is the port's. It also takes
`--profile fast|accurate`, whose default is the card's `default_profile`, and `--out FILE` to write the JSON to a
file. `--device-id`, `--weights-dir` and `--no-warmup` reach the port when its constructor takes them. `midnight`
and `h-optimus-0` take an open device, so for the `tt` backend tt-med opens the p150 itself (`--device-id` picks
it) and closes it afterwards.

Stdout holds only the JSON document: model, backend, profile, notice, and the port's own result under `result`.
Load and warm-up messages go to stderr. A flag that does not apply to the chosen model is refused with exit 2
before anything loads.

| command | `--input` | extra flags | result |
| --- | --- | --- | --- |
| `segment` | 2D PNG/JPEG (`medsam`, `flexray`) or 3D NIfTI (`totalseg`, `nnunet-resenc`) | `--box x0,y0,x1,y1` (medsam, repeatable); `--variant`, `--seg-out`, `--channel FILE` for a second channel such as isles2022's DWI (3D) | masks or label-map summary |
| `embed` | PNG/JPEG; `midnight` and `h-optimus-0` need a 224 x 224 tile | `--patch-tokens` (rad-dino) | embedding |
| `describe` | PNG/JPEG | `--prompt` (required), `--system`, `--max-new-tokens` | text |
| `policy` | JSON request: `images` (camera to image file next to the JSON), `state`, `instruction`, `seed` | | 50-step action chunk |
| `worldmodel` | JSON request: `frame` (image file next to the JSON), `seed`, `actions` (rows of one step) | `--frames-out frames.npy` | frame count and shape |
| `llm` | none | `--prompt` (required), `--system`, `--max-new-tokens` | text, token counts |

`--input sample` runs the shipped sample of the port. The `policy` and `worldmodel` samples are in exactly these
request formats. A model without a tt-med adapter (today `cellgemma`, `fast-foundationstereo`, `nv-segment-ct`,
`monai-swin-unetr`, `monai-retinanet-lung`, `vsharp`, `medasr` and `holoct`) is listed but not run; `tt-med info` says
why. Their install and run commands are in each port's README.

## Where tt-med finds the ports

tt-med holds no model code. It imports each port's package if it is installed. If not, it imports from
`<ports root>/<port>/code`. The ports root is `TT_MED_PORTS_ROOT` if set; otherwise `../ports` next to a source
checkout of tt-med; otherwise the current directory. `--input sample` and `tt-med list` read the port clone, so
clone a port even when you install it with pip.

## Preflight

`tt-med preflight` reads the host and compares it with the host every published number was measured on. It never
opens the card. A value different from the tested one is a WARN; a missing driver, card or hugepages is a FAIL and
the command exits 1. `--json` prints one row per check.

| check | reads | tested value |
| --- | --- | --- |
| `platform` | the OS | Linux (other systems run `cpu_fp32` only, and skip the device checks) |
| `driver` | `/sys/module/tenstorrent/version` | tt-kmd 2.11.0 |
| `firmware` | `/sys/class/tenstorrent/tenstorrent!*/tt_fw_bundle_ver` | 19.17.1.0 |
| `card` | `/dev/tenstorrent/<n>`, `tt-smi` on PATH | one p150a |
| `hugepages` | `/sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages` | 4 x 1G |
| `cmdline` | `/proc/cmdline` | `iommu=pt pcie_aspm=off` |
| `tt-metal` | `git -C $TT_METAL_HOME rev-parse HEAD` | v0.81.0-rc1, `18b718f8` |
| `python` | interpreter version, `ttnn` importable | 3.12 |
| `ports` | `*-p150` directories under the ports root | at least one |

## Weights

Weights are never in this repository or in the ports. Most ports download them from the Hugging Face Hub at a
pinned revision and check them. `totalseg` downloads from the upstream TotalSegmentator releases. `qwen4` reads a
local directory (`--weights-dir`).

- **Gated** models (`medgemma`, `medgemma-1.5-4b`, `medgemma-2`, `h-optimus-0`, `medasr`) need a Hugging Face login that has
  accepted the model's terms on its page (`HF_TOKEN` or a stored login).
- `flexray` weights are CC-BY-NC-4.0, so use them for non-commercial research only.
- `totalseg` downloads each variant's weights from the upstream TotalSegmentator GitHub releases on first use.
  `--weights-dir` or `TOTALSEG_WEIGHTS_DIR` points it at a local copy of the unpacked zips instead. Its
  `brain_aneurysm` variant is CC-BY-NC-4.0 and is served only when you opt in.
- `qwen4` needs `--weights-dir` pointing at the downloaded checkpoint (114 GB in bf16). It runs only on the `tt`
  backend.

## Troubleshooting

- `No core coordinate found at location: (0, 12, ETH, LOGICAL)`: the stock tt-metal `18b718f8` does not open a
  p150 with Ethernet dispatch. Use worker dispatch (`TT_DISPATCH_CORE_TYPE=worker`), as every p150a run did.
- `NOC0 is hung` or `Failed to set initial power state: -5` at device open: the card needs a reset. A warm reset
  (`tt-smi -r 0`) clears it only briefly. A cold power cycle is recommended.
- A gated model fails to download: accept its terms on the Hugging Face page, then run `hf auth login`.

## Adding a model

Add one entry to [`tt_med/registry.yaml`](../tt_med/registry.yaml). The file header lists the fields. A port that
tt-med cannot run yet goes in without an adapter, with `blocked_on`. A port whose call matches an existing adapter
in [`tt_med/adapters.py`](../tt_med/adapters.py) needs nothing else. A new call shape is one more `Adapter` row.
Then regenerate the README table with `tt-med list --markdown`; a test fails until the README matches.

## Credits

Some ports include or derive from third-party code that keeps its upstream licence: Meta's `segment_anything` in
medsam, the nnU-Net sliding-window code (DKFZ, Apache-2.0) in totalseg and nnunet-resenc, the TAEHV decoder (MIT)
in cosmos-h-dreams, and two patches to tt-metal's Gemma 3 model files in medgemma. Each port's `LICENSES.md` or
`NOTICE` lists them. Credit goes to the upstream authors named in each port's card: Microsoft (RAD-DINO), the
MedSAM authors, the TotalSegmentator authors, the FleXray authors, Bioptimus (H-optimus-0), kaiko.ai (Midnight),
MIC-DKFZ (nnU-Net), Google (MedGemma, Gemma, CellGemma, MedASR), NVIDIA (GR00T-H, Cosmos-H-Dreams, VISTA3D), the Qwen team (Qwen4,
and the Qwen3-VL-2B config and tokenizer GR00T-H uses), Wan2.1, lightx2v and TAEHV (the Cosmos-H-Dreams video
decoders), timm (the DINOv2 stand-in weights for H-optimus-0), Project MONAI (the Model Zoo
bundles), NKI-AI (DIRECT and vSHARP) and Alibaba DAMO Academy (HoloCT, on a Qwen3-VL-4B backbone). tt-metal and TTNN
are Tenstorrent's (Apache-2.0).
