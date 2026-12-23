from __future__ import annotations

import csv
import json
import os
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from .common import digest, file_sha, read_json, write_json


def download_dataset(cfg):
    root = Path(cfg["data_root"])
    if (root / "Data" / "samples.csv").exists():
        print(f"Using dataset in place at {root} (no copy, no download)")
        return
    marker = root / ".local_copy_complete"
    if marker.exists():
        print(f"Dataset already present at {root}")
        return
    source = cfg.get("drive_data_root")
    if source and (Path(source) / "Data" / "samples.csv").exists():
        # Copy the Drive copy to fast local VM disk once per VM; resumable (skips same-size files).
        import shutil
        source = Path(source)
        files = [p for p in (source / "Data").rglob("*") if p.is_file()]
        for extra in ("README.md", "download_provenance.json"):
            if (source / extra).is_file():
                files.append(source / extra)
        for path in tqdm(files, desc="Copy HotSight from Drive to local disk"):
            target = root / path.relative_to(source)
            if target.exists() and target.stat().st_size == path.stat().st_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        marker.write_text("copied from " + str(source), encoding="utf-8")
        print(f"Copied {len(files)} files from {source} to {root}")
        return
    from huggingface_hub import HfApi, snapshot_download
    previous = root / "download_provenance.json"
    requested = read_json(previous)["revision"] if previous.exists() and cfg["dataset_revision"] == "main" else cfg["dataset_revision"]
    revision = HfApi().dataset_info("hotsightdataset/HotSight", revision=requested).sha
    snapshot_download(repo_id="hotsightdataset/HotSight", repo_type="dataset", revision=revision,
                      local_dir=str(root), allow_patterns=["Data/**", "README.md"], max_workers=4)
    write_json(root / "download_provenance.json", {"repo_id": "hotsightdataset/HotSight", "revision": revision})
    print(f"Downloaded original hand-labelled data to {root}; revision={revision}")


def read_mask(path, height, width):
    # Masks are ASCII labels 1..5, NOT binary image bytes or overlay colours.
    raw = Path(path).read_bytes().strip()
    labels = np.frombuffer(raw, dtype=np.uint8)
    if labels.size != height * width or not np.all((labels >= 49) & (labels <= 53)):
        raise ValueError(f"Invalid HotSight mask: {path}; expected {height * width} ASCII digits 1..5")
    return (labels - 49).reshape(height, width).copy()


def read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).copy()


def frame_number(name):
    return int(Path(name).stem.removeprefix("f"))


def supplied_homography(path, frame):
    record = read_json(path)
    number = frame_number(frame)
    matches = [s for s in record["subsets"]
               if frame_number(s["frame_start"]) <= number <= frame_number(s["frame_end"])]
    if len(matches) != 1:
        raise ValueError(f"Expected one homography range for {frame} in {path}, got {len(matches)}")
    matrix = np.asarray(matches[0]["matrix"], dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid homography in {path}")
    return matrix


def build_manifest(cfg):
    root = Path(cfg["data_root"]) / "Data"
    samples_path = root / "samples.csv"
    split_path = root / f"splits_{cfg['split']}.csv"
    if not samples_path.exists() or not split_path.exists():
        raise FileNotFoundError("Original Data/samples.csv or split CSV missing; run download first")
    with split_path.open(encoding="utf-8-sig", newline="") as f:
        split_rows = list(csv.DictReader(f))
    splits = {r["frame"].replace("\\", "/"): r["split"] for r in split_rows}
    if len(splits) != len(split_rows):
        raise ValueError("Duplicate frame keys in official split file")
    records, seen = [], set()
    with samples_path.open(encoding="utf-8-sig", newline="") as f:
        source_rows = list(csv.DictReader(f))
    for r in tqdm(source_rows, desc="Audit original data"):
        rgb_rel = Path(r["rgb_path"].replace("\\", "/"))
        clip_rel = rgb_rel.parent.parent
        frame = rgb_rel.stem
        key = (clip_rel / (frame + ".png")).as_posix()
        if key in seen or key not in splits:
            raise ValueError(f"Duplicate or unassigned sample: {key}")
        seen.add(key)
        split = {"validation": "val", "val": "val", "train": "train", "test": "test"}.get(splits[key])
        if split is None:
            raise ValueError(f"Invalid split for {key}")
        rgb_path = root / rgb_rel
        ir_path = root / r["ir_path"].replace("\\", "/")
        recovered = ir_path.with_name(frame + "_recovered.png")
        used_recovered = recovered.exists()
        if used_recovered:
            ir_path = recovered
        mask_path = root / clip_rel / "mask" / (frame + ".txt")
        homography_path = root / clip_rel / "homography" / "homography.json"
        for p in (rgb_path, ir_path, mask_path, homography_path):
            if not p.is_file():
                raise FileNotFoundError(p)
        with Image.open(rgb_path) as im:
            width, height = im.size
        with Image.open(ir_path) as im:
            ir_width, ir_height = im.size
            ir_mode = im.mode
        mask = read_mask(mask_path, height, width)
        supplied_homography(homography_path, frame)
        records.append({"id": key.removesuffix(".png").replace("/", "__"), "frame": frame,
                        "unit": r["unit"], "clip": clip_rel.name, "split": split,
                        "rgb": str(rgb_path.resolve()), "ir": str(ir_path.resolve()),
                        "mask": str(mask_path.resolve()), "homography": str(homography_path.resolve()),
                        "width": width, "height": height, "ir_width": ir_width, "ir_height": ir_height,
                        "ir_mode": ir_mode, "recovered_ir": used_recovered,
                        "sync_gap_s": float(r["nearest_gap_s"]),
                        "class_counts": np.bincount(mask.ravel(), minlength=5).tolist(),
                        "source_hashes": {"rgb": file_sha(rgb_path), "ir": file_sha(ir_path),
                                          "mask": file_sha(mask_path), "homography": file_sha(homography_path)}})
    if seen != set(splits):
        raise ValueError("Split CSV and samples.csv do not describe the same frames")
    counts = Counter(r["split"] for r in records)
    expected = {"graminoid": {"train": 427, "val": 69, "test": 455},
                "canopy": {"train": 406, "val": 49, "test": 496}}[cfg["split"]]
    if dict(counts) != expected:
        raise ValueError(f"Official split counts changed: {dict(counts)} != {expected}; inspect dataset revision")
    heldout = cfg["split"].capitalize()
    if any((r["unit"] == heldout) != (r["split"] == "test") for r in records):
        raise ValueError("Burn-held-out split leakage detected")
    cache = Path(cfg["cache_root"])
    audit = {"counts": dict(counts), "frames": len(records),
             "recovered_ir": sum(r["recovered_ir"] for r in records),
             "image_sizes": dict(Counter(f"{r['width']}x{r['height']}" for r in records)),
             "class_counts": np.sum([r["class_counts"] for r in records], axis=0).tolist()}
    portable = to_portable(records, cfg["data_root"])
    write_json(cache / f"manifest_{cfg['split']}.json", portable)
    write_json(cache / f"audit_{cfg['split']}.json", audit)
    # Persist the audit with the results too, so a reset or another machine does not re-audit 12 GB.
    saved = Path(cfg["output_root"]) / "manifests"
    write_json(saved / f"manifest_{cfg['split']}.json", portable)
    write_json(saved / f"audit_{cfg['split']}.json", audit)
    return records


PATH_FIELDS = ("rgb", "ir", "mask", "homography")


def to_portable(records, data_root):
    """Store file paths relative to data_root, so a saved audit works on any machine or mount point."""
    base = Path(data_root).resolve()
    return [{**r, **{k: Path(os.path.relpath(r[k], base)).as_posix() for k in PATH_FIELDS}} for r in records]


def resolve_paths(records, data_root):
    """Inverse of to_portable (absolute paths from older manifests are left unchanged)."""
    base = Path(data_root).resolve()
    return [{**r, **{k: (r[k] if os.path.isabs(r[k]) else str(base / r[k])) for k in PATH_FIELDS}} for r in records]


def load_manifest(cfg):
    return resolve_paths(read_json(Path(cfg["cache_root"]) / f"manifest_{cfg['split']}.json"), cfg["data_root"])


def resize_shape(height, width, longest):
    scale = min(1.0, longest / max(height, width)) if longest else 1.0
    return max(1, round(height * scale)), max(1, round(width * scale))


def load_cached(record):
    with np.load(record["cache"], allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def image_tensor(image):
    image = (image.astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))


SMOKE_AIRLIGHT = np.array([205, 205, 210], np.float32)
THERMAL_KINDS = ("thermal_off", "thermal_shift", "thermal_degrade")   # change the thermal input, not the RGB
SMOKE_KINDS = ("smoke", "dark_smoke", "smoke_tdeg")                  # RGB smoke with a known opacity map


def corrupt_thermal(ir, valid, kind, severity):
    """Test-time stress on the (already aligned) thermal input; returns (ir, valid). Never used in training.

    thermal_shift   : thermal and its valid mask moved `severity` px right and down (residual misalignment).
    thermal_degrade : blur (sigma 4 x severity) and contrast pulled toward the mean by `severity` (dense, hot smoke
                      attenuating / adding long-wave radiation).
    smoke_tdeg      : RGB smoke (corrupt_rgb) plus thermal_degrade at half the strength.
    thermal_off     : no thermal (valid all zero).
    """
    if kind == "thermal_off":
        return ir, np.zeros_like(valid)
    if kind == "thermal_shift":
        s = int(round(severity))
        moved_ir, moved_valid = np.zeros_like(ir), np.zeros_like(valid)
        if s > 0:
            moved_ir[s:, s:] = ir[:-s, :-s]
            moved_valid[s:, s:] = valid[:-s, :-s]
            return moved_ir, moved_valid
        return ir, valid
    if kind in ("thermal_degrade", "smoke_tdeg"):
        s = severity if kind == "thermal_degrade" else 0.5 * severity
        out = ir.astype(np.float32)
        if s > 0:
            out = cv2.GaussianBlur(out, (0, 0), max(0.1, 4 * s))
            mean = out[valid > 0].mean(axis=0) if valid.any() else out.reshape(-1, out.shape[-1]).mean(axis=0)
            out = mean + (1 - s) * (out - mean)
        return np.uint8(np.clip(out, 0, 255)), valid
    return ir, valid


def smoke_opacity(image, severity):
    """Opacity map (H, W) in [0, 0.97] of the TEST-time smoke: a spatially varying plume from 4 octaves of smooth
    noise. Seeded from the image content, so the same image always gets the same smoke (models are compared on
    identical smoke). Deliberately a different generator from the training-time synthetic_plume."""
    h, w = image.shape[:2]
    rng = np.random.default_rng(int(image[::97, ::89].astype(np.int64).sum()) % (2**32))
    density = np.zeros((h, w), np.float32)
    for cells, weight in ((3, 1.0), (6, 0.5), (12, 0.25), (24, 0.125)):
        noise = rng.random((cells, cells * 2)).astype(np.float32)
        density += weight * cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    density = (density - density.min()) / max(1e-6, float(density.max() - density.min()))
    return np.clip(severity * 1.6 * density, 0, 0.97).astype(np.float32)


def corrupt_rgb(image, kind, severity):
    """Synthetic stressors, not physical fog simulation or evidence of real-fog robustness.

    RGB kinds: smoke, fog, dark, blur, dark_smoke (smoke at `severity`, then darkness 0.5: smoke at dusk).
    Thermal kinds (THERMAL_KINDS) leave the RGB image unchanged; evaluate() applies them to the thermal input.
    """
    if kind == "none" or kind in THERMAL_KINDS:
        return image.copy()
    if kind == "smoke":
        # Scattering-style blend toward a light-grey airlight.
        opacity = smoke_opacity(image, severity)[..., None]
        return np.uint8(np.clip(image * (1 - opacity) + SMOKE_AIRLIGHT * opacity, 0, 255))
    if kind == "dark_smoke":
        return corrupt_rgb(corrupt_rgb(image, "smoke", severity), "dark", 0.5)
    if kind == "smoke_tdeg":   # dense smoke that also weakens the thermal image (see corrupt_thermal)
        return corrupt_rgb(image, "smoke", severity)
    if kind == "fog":
        return np.uint8(np.clip((1 - severity) * image + severity * 220, 0, 255))
    if kind == "dark":
        return np.uint8(np.clip(image * (1 - severity), 0, 255))
    if kind == "blur":
        return cv2.GaussianBlur(image, (0, 0), max(0.1, severity * 5))
    raise ValueError(kind)


def synthetic_plume(image, severity):
    """TRAINING-ONLY smoke augmentation for the RGB image (the thermal image is left untouched, as long-wave
    infrared passes through most smoke).

    Deliberately a different generator from the test-time corrupt_rgb("smoke") (fractal noise, fixed grey), so a model
    is never trained on the exact distortion it is tested on: 1-4 soft elliptical plumes, centred mostly in the upper
    part of the image (smoke rises), with a light texture and a random colour from white through grey to brownish.
    Uses numpy's global random state (seeded per DataLoader worker). severity in [0, 1] = peak opacity (max 0.95).
    Returns (smoky image, opacity map (H, W) float32): the opacity is the exact training target of the visibility head.
    """
    h, w = image.shape[:2]
    sh, sw = max(8, h // 8), max(8, w // 8)          # build the density at 1/8 size, then resize (fast)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    density = np.zeros((sh, sw), np.float32)
    for _ in range(np.random.randint(1, 5)):
        cy, cx = np.random.uniform(-0.1, 0.7) * sh, np.random.uniform(0, 1) * sw
        sy, sx = np.random.uniform(0.1, 0.45) * sh, np.random.uniform(0.15, 0.6) * sw
        density += np.exp(-((yy - cy) ** 2 / (2 * sy ** 2) + (xx - cx) ** 2 / (2 * sx ** 2)))
    texture = cv2.resize(np.random.rand(6, 6).astype(np.float32), (sw, sh), interpolation=cv2.INTER_CUBIC)
    density *= 0.7 + 0.3 * np.clip(texture, 0, 1)
    density /= max(1e-6, float(density.max()))
    density = cv2.resize(density, (w, h), interpolation=cv2.INTER_LINEAR)
    opacity = np.clip(severity * density, 0, 0.95).astype(np.float32)
    grey = np.random.uniform(110, 235)
    colour = np.clip(grey + np.array([np.random.uniform(0, 25), np.random.uniform(-5, 10),
                                      np.random.uniform(-25, 0)]), 0, 255).astype(np.float32)
    smoky = np.uint8(np.clip(image * (1 - opacity[..., None]) + colour * opacity[..., None], 0, 255))
    return smoky, opacity


def _random_smoke_colour():
    """White through grey to brownish smoke colour (RGB float32), numpy global random state."""
    grey = np.random.uniform(110, 235)
    return np.clip(grey + np.array([np.random.uniform(0, 25), np.random.uniform(-5, 10),
                                    np.random.uniform(-25, 0)]), 0, 255).astype(np.float32)


def _blend_smoke(image, opacity):
    colour = _random_smoke_colour()
    return np.uint8(np.clip(image * (1 - opacity[..., None]) + colour * opacity[..., None], 0, 255))


def synthetic_veil(image, severity):
    """TRAINING-ONLY smoke: a near-uniform veil over the whole image (the camera inside or above a smoke layer), with
    a gentle linear ramp in a random direction and a faint texture. Teaches the visibility head that smoke can cover
    everything, not only blobs. Returns (smoky image, opacity map (H, W) float32), peak opacity <= 0.95."""
    h, w = image.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = np.random.uniform(0, 2 * np.pi)
    ramp = np.cos(angle) * (xx / max(1, w - 1) - 0.5) + np.sin(angle) * (yy / max(1, h - 1) - 0.5)
    sh, sw = max(4, h // 32), max(4, w // 32)
    texture = cv2.resize(np.random.rand(sh, sw).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    density = np.random.uniform(0.6, 1.0) + np.random.uniform(0.0, 0.5) * ramp + 0.1 * (texture - 0.5)
    opacity = np.clip(severity * density, 0, 0.95).astype(np.float32)
    return _blend_smoke(image, opacity), opacity


def synthetic_billow(image, severity):
    """TRAINING-ONLY smoke: a broad, irregular drifting cloud. Gaussian-smoothed white noise (a different spectrum
    from the test generator's bicubic octave noise), stretched along a random wind direction and shaped by a random
    gamma, so the coverage ranges from patchy to almost full. Returns (smoky image, opacity map (H, W) float32)."""
    h, w = image.shape[:2]
    sh, sw = max(16, h // 8), max(16, w // 8)
    noise = np.random.randn(sh, sw).astype(np.float32)
    sigma = np.random.uniform(0.04, 0.15) * max(sh, sw)
    field = cv2.GaussianBlur(noise, (0, 0), sigmaX=sigma * np.random.uniform(1.0, 3.0), sigmaY=sigma)
    rotation = cv2.getRotationMatrix2D((sw / 2, sh / 2), np.random.uniform(0, 180), 1.0)
    field = cv2.warpAffine(field, rotation, (sw, sh), borderMode=cv2.BORDER_REFLECT)
    low, high = np.percentile(field, [2, 98])
    field = np.clip((field - low) / max(1e-6, float(high - low)), 0, 1) ** np.random.uniform(0.5, 1.5)
    density = cv2.resize(field.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    opacity = np.clip(severity * density, 0, 0.95).astype(np.float32)
    return _blend_smoke(image, opacity), opacity


TRAINING_SMOKE = {"plume": "synthetic_plume", "veil": "synthetic_veil", "billow": "synthetic_billow"}


def training_smoke(image, severity, kind="plume"):
    """TRAINING-ONLY smoke of the given kind (training.smoke_kinds): returns (smoky image, exact opacity map).
    None of these is the test-time generator (smoke_opacity), so the test smoke stays unseen. The generator is looked
    up by name at call time (so tests can replace it)."""
    if kind not in TRAINING_SMOKE:
        raise ValueError(f"Unknown training smoke kind {kind!r}; expected one of {sorted(TRAINING_SMOKE)}")
    return globals()[TRAINING_SMOKE[kind]](image, severity)


def clahe_rgb(image, clip_limit=2.0, grid=8):
    """CLAHE on the lightness channel of an RGB uint8 image (colours kept). Local contrast for low visibility."""
    lab = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def dark_channel(image, patch=15):
    """Dark-channel-prior haze cue (He et al., 2009) of an RGB uint8 image: the darkest colour channel, minimum-filtered
    over patch x patch pixels, in [0, 1]. Near 0 in clear outdoor scenes, lifted toward grey by smoke and haze."""
    dark = cv2.erode(np.ascontiguousarray(image).min(axis=2), np.ones((patch, patch), np.uint8))
    return dark.astype(np.float32) / 255


def model_inputs(rgb, ir, cfg):
    """The ONE preprocessing used by both training and inference, applied after any degradation (smoke, darkness):
    the haze cue from the raw RGB (before CLAHE, which would hide the haze), then RGB CLAHE if switched on, then the
    thermal representation (the thermal image is not contrast-enhanced). Returns (rgb, ir, haze HxW float32)."""
    haze = dark_channel(rgb)
    if cfg["data"].get("rgb_clahe", False):
        rgb = clahe_rgb(rgb)
    return rgb, thermal_representation(ir, cfg["data"].get("thermal_repr", "color")), haze


def palette_to_heat(ir):
    """Approximate heat (0 = cold, 1 = hottest) from HotSight's colour-palette thermal image (HxWx3 uint8 RGB).

    The palette (read off the images; HotSight does not document it): cooler areas are drawn in greyscale, warmer
    areas follow a colour ramp blue -> cyan -> green -> yellow -> red, and saturated hot cores are white. So:
    grey pixels -> 0 .. 0.25 by brightness; coloured pixels -> 0.25 .. 0.9 by hue along the ramp (blue = cool,
    red = hot); near-white pixels -> 1.0. Black (outside the thermal view) -> 0. The camera rescales colours per
    frame (automatic gain), so this is a relative heat, not a temperature."""
    hsv = cv2.cvtColor(np.ascontiguousarray(ir), cv2.COLOR_RGB2HSV).astype(np.float32)
    hue = hsv[..., 0] * 2.0                     # degrees, 0..360
    sat, val = hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    hue = np.where(hue > 300, 0.0, hue)         # magenta wraps to red
    ramp = np.clip((240.0 - hue) / 240.0, 0, 1)                            # blue 240 -> 0, red 0 -> 1
    heat = np.where(sat > 0.35, 0.25 + 0.65 * ramp, 0.25 * val)            # coloured ramp vs greyscale
    heat = np.where((sat <= 0.15) & (val > 0.9), 1.0, heat)                # saturated white core
    return heat.astype(np.float32)


def thermal_representation(ir, mode):
    """Optional thermal pre-processing ablation. Input/output: HxWx3 uint8 (already warped).

    gray_clahe = [grayscale, CLAHE(grayscale), gradient magnitude]. Grayscale of a colour
    palette is an image-processing feature, not a temperature; treat it as an ablation only.
    heat = palette_to_heat (one relative-heat channel) repeated over the three input channels.
    """
    if mode == "color":
        return ir
    if mode == "heat":
        h = np.uint8(np.round(palette_to_heat(ir) * 255))
        return np.stack([h, h, h], axis=2)
    gray = cv2.cvtColor(np.ascontiguousarray(ir), cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.uint8(np.clip(np.sqrt(gx * gx + gy * gy), 0, 255))
    return np.stack([gray, clahe, grad], axis=2)


WARM = 2                       # index of the Warm class (burned ground) in CLASSES
WARM_MIN_SHARE = 0.02          # a frame joins the Warm pool when at least this share of its pixels is Warm


def warm_pool(records):
    """{clip: [records with enough Warm pixels]} of the training records, for data.warm_crop_probability."""
    pool = {}
    for record in records:
        with np.load(record["cache"], allow_pickle=False) as z:
            share = float((z["label"] == WARM).mean())
        if share >= WARM_MIN_SHARE:
            pool.setdefault(record["clip"], []).append(record)
    return pool


def vary_appearance(rgb):
    """Random photometric change of an RGB crop (training only): colour temperature, brightness, contrast, saturation
    and gamma. One burn site has one kind of ash, soil and light; this keeps the model from memorising them."""
    x = rgb.astype(np.float32) / 255
    x = x * np.float32([random.uniform(0.95, 1.05) for _ in range(3)]) * random.uniform(0.75, 1.2)
    mean = float(x.mean())
    x = (x - mean) * random.uniform(0.7, 1.3) + mean
    grey = x.mean(2, keepdims=True)
    x = grey + (x - grey) * random.uniform(0.6, 1.25)
    x = np.clip(x, 0, 1) ** random.uniform(0.7, 1.4)
    return np.uint8(np.round(x * 255))


class TrainingDataset(Dataset):
    def __init__(self, records, cfg):
        self.records = [r for r in records if r["split"] == "train"]
        self.cfg = cfg
        if not self.records:
            raise ValueError("No training samples")
        # data.warm_crop_probability (absent = off): this share of the crops is centred on burned ground (Warm) from a
        # randomly drawn clip. Clips are weighted by sqrt(number of Warm frames): two of the Canopy clips hold about
        # 64% of all Warm training pixels, so drawing frames uniformly would mostly repeat those two.
        self.warm = warm_pool(self.records) if cfg["data"].get("warm_crop_probability", 0.0) > 0 else {}
        self.warm_clips = sorted(self.warm)
        self.warm_weights = [len(self.warm[c]) ** 0.5 for c in self.warm_clips]

    def __len__(self):
        return len(self.records) * self.cfg["data"]["patches_per_image"]

    def crop_around(self, mask, y, x):
        """Corner of a crop that contains one random pixel of `mask`; (y, x) unchanged when the mask is empty."""
        size, (h, w) = self.cfg["data"]["crop_size"], mask.shape
        ys, xs = np.where(mask)
        if len(ys):
            pos = random.randrange(len(ys))
            y = int(np.clip(ys[pos] - random.randrange(size), 0, h - size))
            x = int(np.clip(xs[pos] - random.randrange(size), 0, w - size))
        return y, x

    def __getitem__(self, index):
        record = self.records[index % len(self.records)]
        # Random numbers are drawn only when the option is on, so the random stream of every earlier run is unchanged.
        warm_crop = bool(self.warm) and random.random() < self.cfg["data"]["warm_crop_probability"]
        if warm_crop:
            record = random.choice(self.warm[random.choices(self.warm_clips, self.warm_weights)[0]])
        d = load_cached(record)
        rgb, ir, valid, target = d["rgb"], d["ir"], d["valid"], d["label"]
        low, high = self.cfg["data"].get("scale_range", (1.0, 1.0))
        if (low, high) != (1.0, 1.0):   # random scale: the two sites were flown at different altitudes (30 m / 61 m)
            s = random.uniform(low, high)
            h0, w0 = target.shape
            size_wh = (max(1, round(w0 * s)), max(1, round(h0 * s)))
            rgb = cv2.resize(rgb, size_wh, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            ir = cv2.resize(ir, size_wh, interpolation=cv2.INTER_LINEAR)
            valid = cv2.resize(valid, size_wh, interpolation=cv2.INTER_NEAREST)
            target = cv2.resize(target, size_wh, interpolation=cv2.INTER_NEAREST)
        size = self.cfg["data"]["crop_size"]
        ph, pw = max(0, size - target.shape[0]), max(0, size - target.shape[1])
        if ph or pw:
            rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="edge")
            ir = np.pad(ir, ((0, ph), (0, pw), (0, 0)), mode="constant")
            valid = np.pad(valid, ((0, ph), (0, pw)), constant_values=0)
            target = np.pad(target, ((0, ph), (0, pw)), constant_values=255)
        h, w = target.shape
        y, x = random.randint(0, h - size), random.randint(0, w - size)
        if random.random() < self.cfg["data"]["fire_crop_probability"]:
            y, x = self.crop_around(target < 2, y, x)
        if warm_crop:
            y, x = self.crop_around(target == WARM, y, x)
        arrays = [a[y:y+size, x:x+size].copy() for a in (rgb, ir, valid, target)]
        if self.cfg["data"].get("flip", True):
            if random.random() < 0.5:
                arrays = [np.flip(a, 1).copy() for a in arrays]
            if random.random() < 0.5:
                arrays = [np.flip(a, 0).copy() for a in arrays]
        rgb, ir, valid, target = arrays
        train_cfg = self.cfg["training"]
        # Where to supervise the visibility head: not on padding, and not where the RAW image probably already holds
        # real smoke (its opacity there is unknown, and the synthetic target would wrongly say "no smoke").
        supervise = target != 255
        if train_cfg.get("visibility_ignore_unknown", True):
            supervise &= target != 4
        if train_cfg.get("visibility_ignore_dark", 0.6) is not None:
            supervise &= dark_channel(rgb) <= train_cfg.get("visibility_ignore_dark", 0.6)
        if train_cfg.get("appearance_aug", 0.0) > 0 and random.random() < train_cfg["appearance_aug"]:
            rgb = vary_appearance(rgb)
        if random.random() < train_cfg["rgb_corruption_probability"]:
            rgb = corrupt_rgb(rgb, random.choice(["fog", "dark", "blur"]), random.uniform(0.1, 0.5))
        opacity = np.zeros(target.shape, np.float32)
        if random.random() < train_cfg.get("smoke_probability", 0.0):
            kinds = list(train_cfg.get("smoke_kinds", ["plume"]))
            kind = kinds[0] if len(kinds) == 1 else random.choice(kinds)   # one kind: same random stream as before
            rgb, opacity = training_smoke(rgb, random.uniform(*train_cfg.get("smoke_severity", (0.2, 0.9))), kind)
        if random.random() < train_cfg.get("dark_probability", 0.0):
            rgb = corrupt_rgb(rgb, "dark", random.uniform(*train_cfg.get("dark_severity", (0.2, 0.7))))
        # training.rgb_dropout (absent = off): the RGB is fully hidden, as by smoke of opacity 1 (uniform smoke colour);
        # the visibility head is told so (opacity target 1 on every supervised pixel) and the footprint rule below
        # removes the labels outside the thermal view. Thermal is never dropped on the same crop. The random draw is
        # made only when the key is set, so the random stream of every earlier run is unchanged.
        rgb_dropped = train_cfg.get("rgb_dropout", 0.0) > 0 and random.random() < train_cfg["rgb_dropout"]
        if rgb_dropped:
            rgb = np.full_like(rgb, 200)
            opacity = np.ones(target.shape, np.float32)
            supervise = target != 255
        view = valid.copy()   # the thermal view before dropout (training.dropout_keeps_view_labels)
        if random.random() < train_cfg["thermal_dropout"] and not rgb_dropped:
            valid[:] = 0
        if train_cfg.get("smoke_label_policy", "keep") == "footprint" or rgb_dropped:
            # Where dense smoke hides the RGB and there is no thermal, the material cannot be assessed: no loss there
            # (the dataset's own rule labels such regions "unknown"). Inside the thermal view the true class is kept.
            seen = view if train_cfg.get("dropout_keeps_view_labels", False) else valid
            target = target.copy()
            target[(opacity > train_cfg.get("smoke_ignore_opacity", 0.6)) & (seen == 0)] = 255
        rgb, ir, haze = model_inputs(rgb, ir, self.cfg)
        # training.thermal_gain_aug (probability, absent = off): random gain/offset on the thermal input, imitating
        # the camera's per-frame automatic gain so the model does not rely on exact palette values.
        if random.random() < train_cfg.get("thermal_gain_aug", 0.0):
            ir = np.uint8(np.clip(ir.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-25, 25), 0, 255))
        return {"rgb": image_tensor(rgb), "ir": image_tensor(ir),
                "valid": torch.from_numpy(valid[None].astype(np.float32)),
                "reliability": torch.tensor(float(d["reliability"]), dtype=torch.float32),
                "target": torch.from_numpy(target.astype(np.int64)),
                "smoke": torch.from_numpy(opacity[None]), "haze": torch.from_numpy(haze[None]),
                "smoke_mask": torch.from_numpy(supervise[None].astype(np.float32))}
