"""One adapter per call shape. An adapter names its task, the CLI flags it reads, whether it takes --input, a check
that runs before any model loads, and the call that turns a loaded model plus a Request into the port's own JSON.

A new port whose call matches one of these shapes reuses it from its registry entry; a new shape is one more
Adapter row in ADAPTERS. Nothing here imports torch or a port package; numpy and Pillow load only inside a check or
call, where the port's own environment already has them.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

TASKS = {
    "segment": "label maps: 2D slice with boxes, 3D volume or X-ray",
    "embed": "image or pathology tile -> embedding",
    "describe": "image + prompt -> text",
    "policy": "robot observation request (JSON) -> action chunk",
    "worldmodel": "start frame + actions (JSON) -> generated frames",
    "llm": "text prompt -> text",
    "cell": "single-cell perturbation -> predicted expression",
    "stereo": "rectified stereo pair -> disparity map",
    "detect": "CT volume -> lung nodule box proposals",
    "reconstruct": "undersampled multi-coil k-space -> MRI image",
    "transcribe": "speech audio -> text",
}


class RequestError(ValueError):
    pass


@dataclass(frozen=True)
class Request:
    input: Path | None
    opts: dict = field(default_factory=dict)

    def get(self, name):
        return self.opts.get(name)


def check_box(values, where: str) -> tuple[float, float, float, float]:
    try:
        v = tuple(float(x) for x in values)
    except (TypeError, ValueError):
        raise RequestError(f"{where}: four numbers x0,y0,x1,y1") from None
    if len(v) != 4 or not (v[0] < v[2] and v[1] < v[3]):
        raise RequestError(f"{where}: four numbers x0,y0,x1,y1 with x0<x1, y0<y1")
    return v


def _box(text: str) -> tuple[float, float, float, float]:
    try:
        return check_box(text.split(","), f"box {text!r}")
    except RequestError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


FLAGS = {  # dest -> (flag, argparse keywords); an adapter lists the dests it reads
    "box": ("--box", dict(type=_box, action="append", default=[], help="x0,y0,x1,y1 in pixels; repeatable")),
    "variant": ("--variant", dict(help="served variant, e.g. total/fast or msd-spleen")),
    "seg_out": ("--seg-out", dict(help="write the label map (NIfTI) here")),
    "channel": ("--channel", dict(action="append", default=[],
                                  help="another channel file after --input, in the variant's channel order "
                                       "(isles2022: --input ADC --channel DWI); repeatable")),
    "patch_tokens": ("--patch-tokens", dict(action="store_true", help="also return the patch tokens")),
    "prompt": ("--prompt", dict(help="the user's text")),
    "system": ("--system", dict(help="system prompt")),
    "max_new_tokens": ("--max-new-tokens", dict(type=int)),
    "frames_out": ("--frames-out", dict(help="write the generated uint8 frames [T, H, W, 3] here (.npy)")),
}


def _empty(value) -> bool:
    return value in (None, (), [], False)


def sidecar_boxes(image: Path) -> tuple[tuple[float, ...], ...]:
    """The box of a shipped sample, from <stem>.reference.json next to it (MedSAM's sample format)."""
    ref = image.with_name(image.stem + ".reference.json")
    if not ref.is_file():
        return ()
    try:
        box = json.loads(ref.read_text()).get("box_xyxy")
    except (json.JSONDecodeError, AttributeError) as e:
        raise RequestError(f"{ref}: not a JSON object with box_xyxy ({e})") from None
    return (check_box(box, f"{ref} box_xyxy {box!r}"),) if box else ()


def served_variants(entry, port: Path) -> tuple[str, ...] | None:
    """Variant names from the port's variant file (entry option variants_file): a list of {name} objects
    (TotalSegmentator) or an object keyed by name (nnU-Net ResEnc). None if the port has no such file."""
    rel = entry.options.get("variants_file")
    if not rel or not (port / rel).is_file():
        return None
    variants = json.loads((port / rel).read_text())["variants"]
    return tuple(variants) if isinstance(variants, dict) else tuple(v["name"] for v in variants)


def _json_object(path: Path) -> dict:
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise RequestError(f"{path}: not JSON ({e})") from None
    if not isinstance(doc, dict):
        raise RequestError(f"{path}: expected a JSON object")
    return doc


def _rgb(path: Path):
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    if not path.is_file():
        raise RequestError(f"image {path} not found")
    try:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as e:
        raise RequestError(f"image {path} cannot be decoded: {e}") from None


def _finite_numbers(values, where: str) -> list[float]:
    if not isinstance(values, list) or not values:
        raise RequestError(f"{where}: a non-empty list of numbers")
    try:
        out = [float(x) for x in values]
    except (TypeError, ValueError):
        raise RequestError(f"{where}: a non-empty list of numbers") from None
    if not all(math.isfinite(x) for x in out):
        raise RequestError(f"{where}: holds a non-finite value")
    return out


def _check_boxes(entry, req: Request, port: Path) -> Request:
    if req.get("box"):
        return req
    boxes = sidecar_boxes(req.input)
    if not boxes:
        raise RequestError("this model needs at least one --box x0,y0,x1,y1 (image pixels)")
    return replace(req, opts={**req.opts, "box": list(boxes)})


def _check_variant(entry, req: Request, port: Path) -> Request:
    variant = req.get("variant")
    if variant is not None:
        known = served_variants(entry, port)
        if known is not None and variant not in known:
            raise RequestError(f"unknown variant {variant!r} for {entry.key!r}; known: {', '.join(known)}")
    return req


def _check_channels(entry, req: Request, port: Path) -> Request:
    files = [Path(c).expanduser() for c in req.get("channel") or ()]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise RequestError(f"channel file {', '.join(missing)} not found")
    return replace(req, opts={**req.opts, "channel": [str(f.resolve()) for f in files]})


def _seed(value, where: Path) -> int | None:
    if value is None or (isinstance(value, int) and not isinstance(value, bool)):
        return value
    raise RequestError(f"{where}: seed must be an integer, got {value!r}")


def _check_max_tokens(entry, req: Request, port: Path) -> Request:
    n = req.get("max_new_tokens")
    if n is not None and n < 1:
        raise RequestError(f"--max-new-tokens {n}: must be at least 1")
    return req


def _check_tile(entry, req: Request, port: Path) -> Request:
    tile = _rgb(req.input)
    if tile.shape[:2] != (224, 224):
        raise RequestError(f"{req.input}: a 224 x 224 tile is needed, got {tile.shape[1]} x {tile.shape[0]}")
    return replace(req, opts={**req.opts, "_tile": tile})


def _check_policy(entry, req: Request, port: Path) -> Request:
    """The port's /predict request, with each image given as a file next to the JSON instead of base64."""
    import numpy as np

    doc = _json_object(req.input)
    images, state, instruction = doc.get("images"), doc.get("state"), doc.get("instruction")
    if not isinstance(images, dict) or not images:
        raise RequestError(f"{req.input}: images must map each camera to an image file")
    if not isinstance(state, dict) or not state:
        raise RequestError(f"{req.input}: state must map each key to a list of numbers")
    if not isinstance(instruction, str) or not instruction.strip():
        raise RequestError(f"{req.input}: instruction is empty")
    frames = {cam: _rgb(req.input.parent / str(name)) for cam, name in images.items()}
    arrays = {k: np.asarray(_finite_numbers(v, f"state.{k}"), np.float32) for k, v in state.items()}
    return replace(req, opts={**req.opts, "_frames": frames, "_state": arrays, "_instruction": instruction,
                              "_seed": _seed(doc.get("seed"), req.input)})


def _check_rollout(entry, req: Request, port: Path) -> Request:
    """A start frame file next to the JSON, a seed, and the action rows of one rollout step."""
    import numpy as np

    doc = _json_object(req.input)
    if not isinstance(doc.get("frame"), str):
        raise RequestError(f"{req.input}: frame must name an image file")
    rows = doc.get("actions")
    if not isinstance(rows, list) or not rows:
        raise RequestError(f"{req.input}: actions must be a non-empty list of action rows")
    values = [_finite_numbers(r, f"actions[{i}]") for i, r in enumerate(rows)]
    if len({len(r) for r in values}) != 1:
        raise RequestError(f"{req.input}: actions rows must all have the same length")
    out = req.get("frames_out")
    if out and Path(out).suffix != ".npy":
        raise RequestError(f"--frames-out {out}: must end in .npy")
    seed = _seed(doc.get("seed", 1), req.input)
    return replace(req, opts={**req.opts, "_frame": _rgb(req.input.parent / doc["frame"]), "_seed": seed,
                              "_actions": np.asarray(values, np.float32)})


def segment_boxes(model, req: Request) -> dict:
    return model(str(req.input), [list(b) for b in req.get("box")]).to_dict()


def segment_volume(model, req: Request) -> dict:
    variant, seg_out, channels = req.get("variant"), req.get("seg_out"), req.get("channel")
    images = [str(req.input), *channels] if channels else str(req.input)
    out = model(images, variant=variant) if variant else model(images)
    if seg_out:
        Path(seg_out).parent.mkdir(parents=True, exist_ok=True)
        out.save(Path(seg_out))
    result = out.to_dict(include_segmentation=False)
    if seg_out:
        result["segmentation_file"] = str(seg_out)
    return result


def volume_load_kwargs(req: Request) -> dict:
    """Build only the requested variant, not the port's default one as well."""
    v = req.get("variant")
    return {"variant": v, "preload": [v]} if v else {}


def segment_xray(model, req: Request) -> dict:
    return model(req.input.read_bytes()).to_dict()


def embed_image(model, req: Request) -> dict:
    out = model(str(req.input), return_patch_tokens=True) if req.get("patch_tokens") else model(str(req.input))
    return out.to_dict()


def embed_tile(model, req: Request) -> dict:
    emb = model.embed_tiles([req.get("_tile")])[0]
    values = [float(x) for x in emb.tolist()]
    return {"embedding": values, "dim": len(values)}


def describe_image(model, req: Request) -> dict:
    kwargs = {"image": str(req.input)}
    if req.get("system"):
        kwargs["system"] = req.get("system")
    if req.get("max_new_tokens") is not None:
        kwargs["max_new_tokens"] = req.get("max_new_tokens")
    return model(req.get("prompt"), **kwargs).to_dict()


def policy_request(model, req: Request) -> dict:
    import numpy as np

    chunk = model(req.get("_frames"), req.get("_state"), req.get("_instruction"), seed=req.get("_seed"))
    return {"seed": chunk.seed,
            "actions": {k: np.asarray(v, np.float32).tolist() for k, v in chunk.actions.items()}}


def worldmodel_rollout(model, req: Request) -> dict:
    import numpy as np

    model.reset(req.get("_frame"), seed=req.get("_seed"))
    frames = np.asarray(model.step(req.get("_actions")))
    result = {"frames": int(frames.shape[0]), "frame_shape": list(frames.shape[1:]), "seed": req.get("_seed")}
    if req.get("frames_out"):
        out = Path(req.get("frames_out"))
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, frames)
        result["frames_file"] = str(out)
    return result


def llm_chat(model, req: Request) -> dict:
    messages = ([{"role": "system", "content": req.get("system")}] if req.get("system") else []) + [
        {"role": "user", "content": req.get("prompt")}]
    n = req.get("max_new_tokens")
    return model.chat(messages, max_tokens=n) if n is not None else model.chat(messages)


@dataclass(frozen=True)
class Adapter:
    task: str
    call: Callable[[object, Request], dict]
    flags: tuple[str, ...] = ()
    required: tuple[str, ...] = ()
    needs_input: bool = True
    checks: tuple[Callable, ...] = ()
    load_kwargs: Callable[[Request], dict] = lambda req: {}


ADAPTERS = {
    "segment_boxes": Adapter("segment", segment_boxes, ("box",), checks=(_check_boxes,)),
    "segment_volume": Adapter("segment", segment_volume, ("variant", "seg_out", "channel"),
                              checks=(_check_variant, _check_channels),
                              load_kwargs=volume_load_kwargs),
    "segment_xray": Adapter("segment", segment_xray),
    "embed_image": Adapter("embed", embed_image, ("patch_tokens",)),
    "embed_tile": Adapter("embed", embed_tile, checks=(_check_tile,)),
    "describe_image": Adapter("describe", describe_image, ("prompt", "system", "max_new_tokens"), ("prompt",),
                              checks=(_check_max_tokens,)),
    "policy_request": Adapter("policy", policy_request, checks=(_check_policy,)),
    "worldmodel_rollout": Adapter("worldmodel", worldmodel_rollout, ("frames_out",), checks=(_check_rollout,)),
    "llm_chat": Adapter("llm", llm_chat, ("prompt", "system", "max_new_tokens"), ("prompt",), needs_input=False,
                        checks=(_check_max_tokens,)),
}


def task_flags(task: str) -> list[str]:
    """Every flag dest any adapter of this task reads, in FLAGS order."""
    used = {f for a in ADAPTERS.values() if a.task == task for f in a.flags}
    return [f for f in FLAGS if f in used]


def task_required(task: str) -> set[str]:
    """Flags every adapter of this task requires (argparse makes them required)."""
    adapters = [a for a in ADAPTERS.values() if a.task == task]
    return set.intersection(*(set(a.required) for a in adapters)) if adapters else set()


def task_needs_input(task: str) -> bool:
    return any(a.needs_input for a in ADAPTERS.values() if a.task == task)


def prepare(entry, req: Request, port: Path) -> Request:
    """Complete and check a request before any model loads, so a bad request never costs a boot."""
    adapter = ADAPTERS[entry.adapter]
    for name, (flag, _) in FLAGS.items():
        if not _empty(req.get(name)) and name not in adapter.flags:
            raise RequestError(f"{flag} does not apply to model {entry.key!r}")
    for name in adapter.required:
        if _empty(req.get(name)):
            raise RequestError(f"model {entry.key!r} needs {FLAGS[name][0]}")
    for check in adapter.checks:
        req = check(entry, req, port)
    return req
