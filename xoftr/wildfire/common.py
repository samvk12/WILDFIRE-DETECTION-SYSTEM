from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def retry_io(action, attempts=5, delay=3.0):
    """Google Drive's mounted filesystem occasionally fails transiently; retry before giving up."""
    import time
    for attempt in range(attempts):
        try:
            return action()
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay * (attempt + 1))


def write_json(path, value):
    path = Path(path)
    text = json.dumps(value, indent=2, allow_nan=False)
    def action():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    retry_io(action)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_config(path):
    cfg = read_json(path)
    if cfg["split"] not in {"graminoid", "canopy"}:
        raise ValueError("split must be graminoid or canopy")
    return normalize_config(cfg)


REGISTRATION_METHODS = ("xoftr", "xoftr_fallback", "xoftr_pooled", "provided", "rgb")
XOFTR_METHODS = ("xoftr", "xoftr_fallback", "xoftr_pooled")
MODEL_NAMES = ("rgb", "thermal", "early", "cmx", "cmx_gated", "cmx_vis")
BACKBONES = ("mit_b0", "mit_b2")
THERMAL_REPRS = ("color", "gray_clahe", "heat")
SELECT_METRICS = ("mIoU", "active_recall")
# Settings used by every run inside an ablation study (final runs use the training section instead):
#   epochs                per run; seeds: each setting is trained once per seed and reported as mean ± spread;
#   select_metric         which validation score keeps the checkpoint (Active recall = the study's focus);
#   min_active_precision  precision floor for select_metric "active_recall".
STUDY_DEFAULTS = {"epochs": 15, "seeds": [42], "select_metric": "active_recall", "min_active_precision": 0.3}


def normalize_config(cfg):
    """Validate a config dictionary and fill defaults. Safe to call repeatedly."""
    if cfg["split"] not in {"graminoid", "canopy"}:
        raise ValueError("split must be graminoid or canopy")
    if cfg["registration"]["method"] not in REGISTRATION_METHODS:
        raise ValueError(f"registration.method must be one of {REGISTRATION_METHODS}")
    if cfg["model"]["name"] not in MODEL_NAMES:
        raise ValueError(f"model.name must be one of {MODEL_NAMES}")
    if cfg["model"]["backbone"] not in BACKBONES:
        raise ValueError(f"model.backbone must be one of {BACKBONES}")
    cfg["registration"].setdefault("weights", "pretrained")
    if cfg["registration"]["weights"] not in ("pretrained", "finetuned"):
        raise ValueError("registration.weights must be pretrained or finetuned")
    cfg["registration"]["checkpoint"] = (str(Path(cfg["output_root"]) / f"xoftr_finetune_{cfg['split']}" / "best.ckpt")
                                         if cfg["registration"]["weights"] == "finetuned"
                                         else "weights/weights_xoftr_640.ckpt")
    cfg["data"].setdefault("thermal_repr", "color")
    cfg["data"].setdefault("flip", True)                 # random flips (the only augmentation in the vanilla baseline)
    cfg["training"].setdefault("class_weights", True)    # False = plain unweighted cross-entropy
    cfg["training"].setdefault("select_metric", "mIoU")  # the original recipe keeps the best-mIoU checkpoint
    cfg["training"].setdefault("min_active_precision", 0.3)
    # Smoke augmentation (dataset.synthetic_plume): share of training crops that get a random smoke plume on RGB
    # (thermal untouched), and the range of its strength. A different generator from the test-time "smoke".
    cfg["training"].setdefault("smoke_probability", 0.0)
    cfg["training"].setdefault("smoke_severity", [0.2, 0.9])
    # Darkness augmentation (low light), same form as smoke.
    cfg["training"].setdefault("dark_probability", 0.0)
    cfg["training"].setdefault("dark_severity", [0.2, 0.7])
    for prob, rng in (("smoke_probability", "smoke_severity"), ("dark_probability", "dark_severity")):
        low, high = cfg["training"][rng]
        if not (0 <= cfg["training"][prob] <= 1 and 0 <= low <= high <= 1):
            raise ValueError(f"training.{prob} must be in [0, 1] and {rng} a [low, high] range in [0, 1]")
    # Labels under synthetic smoke. "keep": the true class everywhere. "footprint": keep it where thermal is available
    # (thermal sees through smoke), but ignore pixels outside the thermal view whose smoke opacity exceeds
    # smoke_ignore_opacity - there nothing can see the material, which is what the dataset labels "unknown".
    cfg["training"].setdefault("smoke_label_policy", "keep")
    cfg["training"].setdefault("smoke_ignore_opacity", 0.6)
    if cfg["training"]["smoke_label_policy"] not in ("keep", "footprint"):
        raise ValueError("training.smoke_label_policy must be keep or footprint")
    # Weight of the visibility (smoke-opacity) loss of model cmx_vis; 0 = the gate learns without supervision.
    cfg["training"].setdefault("visibility_weight", 0.0)
    if cfg["training"]["visibility_weight"] < 0:
        raise ValueError("training.visibility_weight must be >= 0")
    # The visibility target only knows the SYNTHETIC smoke; pixels that probably hold REAL smoke get no visibility
    # loss (otherwise the head would be taught "no smoke" there): the dataset's "unknown" pixels (smoke obstruction)
    # and pixels whose raw dark channel exceeds visibility_ignore_dark (null = do not use the dark channel).
    cfg["training"].setdefault("visibility_ignore_unknown", True)
    cfg["training"].setdefault("visibility_ignore_dark", 0.6)
    limit = cfg["training"]["visibility_ignore_dark"]
    if limit is not None and not 0 <= limit <= 1:
        raise ValueError("training.visibility_ignore_dark must be in [0, 1] or null")
    # Optional A2 keys, validated only when set (no defaults written, so the run names of existing runs do not change):
    #   training.smoke_kinds      training smoke generators drawn at random (dataset.TRAINING_SMOKE; absent = ["plume"])
    #   training.visibility_dice  weight of the soft-Dice term of the visibility loss (absent = 0)
    #   model.visibility_head     "light" (absent; the original 2-conv head) or "context" (dilated + image-level head)
    kinds = cfg["training"].get("smoke_kinds")
    if kinds is not None and (not kinds or not set(kinds) <= {"plume", "veil", "billow"}):
        raise ValueError('training.smoke_kinds must be a non-empty list of "plume", "veil", "billow"')
    if cfg["training"].get("visibility_dice", 0.0) < 0:
        raise ValueError("training.visibility_dice must be >= 0")
    if cfg["model"].get("visibility_head", "light") not in ("light", "context"):
        raise ValueError('model.visibility_head must be "light" or "context"')
    # Optional A3 (recall recipe) keys, validated only when set, for the same reason:
    #   training.active_tversky_weight  weight of a focal-Tversky term on the Active class (absent = 0)
    #   training.tversky_alpha / beta   its false-negative / false-positive weights (absent = 0.7 / 0.3)
    #   training.ema_decay              exponential moving average of the weights, used for validation and best.pt
    if cfg["training"].get("active_tversky_weight", 0.0) < 0:
        raise ValueError("training.active_tversky_weight must be >= 0")
    for key in ("tversky_alpha", "tversky_beta"):
        if key in cfg["training"] and not 0 <= cfg["training"][key] <= 1:
            raise ValueError(f"training.{key} must be in [0, 1]")
    if "ema_decay" in cfg["training"] and not 0 < cfg["training"]["ema_decay"] < 1:
        raise ValueError("training.ema_decay must be in (0, 1)")
    # Optional A5 (Warm diversity) keys, validated only when set, for the same reason:
    #   data.warm_crop_probability  share of crops centred on Warm pixels, balanced over clips (absent = 0)
    #   training.appearance_aug     probability of a random photometric change of the RGB crop (absent = 0)
    for section, key in (("data", "warm_crop_probability"), ("training", "appearance_aug")):
        if key in cfg[section] and not 0 <= cfg[section][key] <= 1:
            raise ValueError(f"{section}.{key} must be in [0, 1]")
    # Optional Phase 2 key, validated only when set: training.thermal_gain_aug = probability of a random
    # gain/offset on the thermal input (absent = off).
    if "thermal_gain_aug" in cfg["training"] and not 0 <= cfg["training"]["thermal_gain_aug"] <= 1:
        raise ValueError("training.thermal_gain_aug must be in [0, 1]")
    # Phase 2 step 3 (modality dropout + PLAN_V3 fusion changes), validated only when set:
    #   training.rgb_dropout               probability that a crop's RGB is fully hidden (uniform smoke, opacity 1);
    #                                      never together with thermal dropout on the same crop
    #   training.dropout_keeps_view_labels a crop whose thermal is dropped keeps the labels inside the thermal view
    #                                      (the footprint rule uses the view before dropout, as the RGB reference does)
    #   training.thermal_aux_weight        weight of an auxiliary Active/class loss on the THERMAL stream alone
    #                                      (cmx_vis), supervised inside the thermal view only
    #   training.gate_lr_mult              learning-rate multiplier for the gates' opacity scalars (no weight decay)
    #   model.fusion_feedforward           false: the next RGB stage gets the plain RGB features (no thermal leak
    #                                      outside the view); absent = true (the CMX behaviour)
    #   model.gate_opacity_term            true: gate logit += kappa * (opacity - 0.5), kappa = softplus(rho) >= 0
    for key in ("rgb_dropout",):
        if key in cfg["training"] and not 0 <= cfg["training"][key] < 1:
            raise ValueError(f"training.{key} must be in [0, 1)")
    if "rgb_dropout" in cfg["training"] and cfg["training"]["rgb_dropout"] + cfg["training"].get("thermal_dropout", 0.0) >= 1:
        raise ValueError("training.rgb_dropout + training.thermal_dropout must be < 1")
    if cfg["training"].get("thermal_aux_weight", 0.0) < 0:
        raise ValueError("training.thermal_aux_weight must be >= 0")
    if "gate_lr_mult" in cfg["training"] and cfg["training"]["gate_lr_mult"] <= 0:
        raise ValueError("training.gate_lr_mult must be > 0")
    for section, key in (("training", "dropout_keeps_view_labels"), ("model", "fusion_feedforward"),
                         ("model", "gate_opacity_term")):
        if key in cfg[section] and not isinstance(cfg[section][key], bool):
            raise ValueError(f"{section}.{key} must be true or false")
    if cfg["model"]["name"] != "cmx_vis":
        for section, key in (("training", "thermal_aux_weight"), ("training", "gate_lr_mult"),
                             ("model", "gate_opacity_term")):
            if key in cfg[section]:
                raise ValueError(f"{section}.{key} needs model.name = cmx_vis")
    # RGB-only CLAHE (lightness channel) on the network input, applied after any degradation. Random scale range.
    cfg["data"].setdefault("rgb_clahe", False)
    cfg["data"].setdefault("scale_range", [1.0, 1.0])
    low, high = cfg["data"]["scale_range"]
    if not 0.25 <= low <= high <= 4.0:
        raise ValueError("data.scale_range must be a [low, high] range within [0.25, 4]")
    # CLAHE before XoFTR matching: false, true/"both" (both images) or "rgb" (RGB only; thermal left as recorded).
    cfg["registration"].setdefault("clahe", False)
    if cfg["registration"]["clahe"] not in (False, True, "both", "rgb"):
        raise ValueError('registration.clahe must be false, true, "both" or "rgb"')
    # Trust passed to the fusion gate. "quality": XoFTR's own quality score (0-1), 0.5 for the manual fallback, 1.0
    # for the manual homography (original). "verified": 1.0 for any alignment that passed its checks (XoFTR accepted or
    # the manual homography), 0 otherwise - one scale for all sources; the quality score is still recorded.
    cfg["registration"].setdefault("trust", "quality")
    if cfg["registration"]["trust"] not in ("quality", "verified"):
        raise ValueError("registration.trust must be quality or verified")
    # Alarm threshold calibration on validation: "f1" (best pixel F1, original) or "recall_at_precision" (highest
    # Active/Smoldering recall whose precision stays >= calibration_min_precision). alarm_rule "argmax_and_threshold"
    # (original) or "threshold" (a pixel raises the alarm when its class probability reaches the threshold).
    ev = cfg.setdefault("evaluation", {})
    ev.setdefault("calibration_objective", "f1")
    ev.setdefault("calibration_min_precision", 0.3)
    ev.setdefault("alarm_rule", "argmax_and_threshold")
    if ev["calibration_objective"] not in ("f1", "recall_at_precision"):
        raise ValueError("evaluation.calibration_objective must be f1 or recall_at_precision")
    if ev["alarm_rule"] not in ("argmax_and_threshold", "threshold"):
        raise ValueError("evaluation.alarm_rule must be argmax_and_threshold or threshold")
    studies = cfg.setdefault("studies", {})
    for key, value in STUDY_DEFAULTS.items():
        studies.setdefault(key, copy.deepcopy(value))
    for section in (cfg["training"], studies):
        if section["select_metric"] not in SELECT_METRICS:
            raise ValueError(f"select_metric must be one of {SELECT_METRICS}")
    studies["seeds"] = [int(s) for s in studies["seeds"]]
    if not studies["seeds"]:
        raise ValueError("studies.seeds needs at least one seed")
    if cfg["data"]["thermal_repr"] not in THERMAL_REPRS:
        raise ValueError(f"data.thermal_repr must be one of {THERMAL_REPRS}")
    if cfg["model"].get("pretrained_file", "auto") in ("auto", "", None) or \
            Path(cfg["model"]["pretrained_file"]).name != f"{cfg['model']['backbone']}_imagenet.pth":
        cfg["model"]["pretrained_file"] = f"weights/{cfg['model']['backbone']}_imagenet.pth"
    crop, stride = cfg["data"]["crop_size"], cfg["data"]["stride"]
    if crop < 64 or crop % 32 or not 0 < stride <= crop:
        raise ValueError("crop_size must be >=64 and divisible by 32; 0<stride<=crop")
    for section, field in [("registration", "checkpoint"), ("model", "pretrained_file")]:
        p = Path(cfg[section][field])
        if not p.is_absolute():
            cfg[section][field] = str(PROJECT / p)
    return cfg


def select_device(cfg):
    requested = cfg.get("device", "cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. In Colab select Runtime > Change runtime type > GPU, or set device=cpu for tests.")
    return torch.device(requested)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_dir(cfg):
    return Path(cfg["output_root"]) / cfg["run_name"]


def atomic_torch_save(obj, path):
    path = Path(path)
    def action():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, path)
    retry_io(action)
