"""Shared helpers for the ablation studies in ablations/ (one folder per study).

Holds only what the studies have in common:
  - VANILLA / BASELINE_RGB: the plain starting settings (no special techniques);
  - configure(): config + a run name that is identical whenever the training settings and seed are identical,
    so a setting reached again in a later study is reused, not retrained;
  - summary() / run() / run_seeds(): train + evaluate one setting (once per seed) and read back the numbers every
    table shows, as mean ± spread over the seeds;
  - StudyRecord: what each study ran and carried forward, one record per held-out site
    (<results>/studies/<split>/studies_state.json);
  - write_table(): the comparison table each study writes.

Focus metric: Active-fire RECALL (a missed fire is the dangerous error), reported two ways:
  - pixel recall: share of Active-fire pixels found (how well the fire is outlined);
  - frame recall: share of images containing Active fire in which an Active region was raised (was the fire noticed).
Both are shown next to Active precision, mIoU and Dice so a recall gain bought with false alarms is visible.
Checkpoints inside a study are kept by validation Active recall (with a precision floor, see train.selection_score).
Choices use VALIDATION scores; test scores are reported only.
"""
from __future__ import annotations

import math
from pathlib import Path

from . import study
from .common import digest, normalize_config, read_json, run_dir, write_json

# ----------------------------------------------------------------------------- starting settings
VANILLA = {                                   # "no special techniques"
    "model.name": "early",                    # plain RGB + thermal stacked at the input
    "model.backbone": "mit_b0",
    "registration.method": "provided",        # the dataset's own homography
    "data.thermal_repr": "color",
    "data.fire_crop_probability": 0.0,        # random crops only
    "data.flip": True,                        # flips are the only augmentation
    "training.class_weights": False,          # plain, unweighted cross-entropy ...
    "training.dice_weight": 0.0,              # ... with no Dice term
    "training.thermal_dropout": 0.0,
    "training.rgb_corruption_probability": 0.0,
}
BASELINE_RGB = {**VANILLA, "model.name": "rgb"}   # every "Δ vs baseline" is measured against this


def configure(base, overrides, split, epochs, seed=None):
    """Config for one study run. The name ends in a digest of every training-relevant setting (seed included).

    Every study run keeps its checkpoint by the study's selection rule (studies.select_metric, default Active
    recall with a precision floor), not by the final-run rule in the training section.
    """
    cfg = study.apply(base, overrides)
    cfg["split"] = split
    cfg["training"]["epochs"] = int(epochs)
    cfg["run_name"] = "pending"
    cfg = normalize_config(cfg)
    rules = cfg["studies"]
    cfg["seed"] = int(rules["seeds"][0] if seed is None else seed)
    cfg["training"]["select_metric"] = rules["select_metric"]
    cfg["training"]["min_active_precision"] = rules["min_active_precision"]
    key = {"seed": cfg["seed"], "training": cfg["training"],
           "data": {k: v for k, v in cfg["data"].items() if k != "num_workers"},
           "model": {k: v for k, v in cfg["model"].items() if k != "pretrained_file"},
           "registration": {k: v for k, v in cfg["registration"].items() if k != "checkpoint"},
           # calibration and alarm rule change the stored results, so they are part of the name
           "evaluation": {k: v for k, v in cfg["evaluation"].items() if k not in ("save_overlays", "save_probabilities")}}
    reg = cfg["registration"]["method"] + ("-ft" if cfg["registration"].get("weights") == "finetuned" else "")
    cfg["run_name"] = "_".join(["S", split, cfg["model"]["name"], reg, cfg["model"]["backbone"].replace("mit_", ""),
                                cfg["data"]["thermal_repr"], f"e{epochs}", f"s{cfg['seed']}", digest(key)[:8]])
    return cfg


# ----------------------------------------------------------------------------- metrics
def metrics_file(cfg, label):
    path = run_dir(cfg) / "evaluation" / label / "metrics.json"
    return read_json(path) if path.exists() else None


def warm_and_burning(full):
    """Warm scores, and "burning" = Active and Smoldering merged into one class (rows = true, columns = predicted).
    Empty for a scores file without a confusion matrix."""
    if "confusion_matrix" not in full:
        return {}
    cm, warm = full["confusion_matrix"], full["per_class"]["warm"]
    hit = sum(cm[i][j] for i in (0, 1) for j in (0, 1))
    true, predicted = sum(map(sum, cm[:2])), sum(row[0] + row[1] for row in cm)
    return {"warm_recall": warm["recall"], "warm_precision": warm["precision"], "warm_IoU": warm["IoU"],
            "burning_recall": hit / true if true else None, "burning_precision": hit / predicted if predicted else None,
            "burning_IoU": hit / (true + predicted - hit) if true + predicted - hit else None}


def summary(metrics):
    """The numbers every comparison table shows, from one evaluation metrics.json."""
    if metrics is None:
        return None
    full = metrics["full_rgb"]
    active, smoldering = full["per_class"]["active"], full["per_class"]["smoldering"]
    frames = metrics["frame_detection"]["active"]
    fire_frames, raised = frames["TP"] + frames["FN"], frames["TP"] + frames["FP"]
    inside = (metrics.get("supplied_reference_footprint") or {}).get("per_class", {}).get("active", {})
    outside = (metrics.get("outside_reference_footprint") or {}).get("per_class", {}).get("active", {})
    op = (metrics.get("operating_point") or {}).get("active") or {}
    vis = metrics.get("visibility_estimation") or {}
    return {"active_recall": active["recall"], "active_precision": active["precision"], "active_F1": active["F1"],
            "active_IoU": active["IoU"], "smoldering_recall": smoldering["recall"], "smoldering_IoU": smoldering["IoU"],
            **warm_and_burning(full),
            "mIoU": full["mIoU"], "macro_Dice": full["macro_Dice"],
            "active_frame_recall": frames["TP"] / fire_frames if fire_frames else None,
            "active_frame_precision": frames["TP"] / raised if raised else None,
            "missed_fire_frames": frames["FN"] / fire_frames if fire_frames else None,
            # inside / outside the thermal camera's view (fusion can only help inside)
            "active_recall_in_thermal": inside.get("recall"), "active_recall_outside_thermal": outside.get("recall"),
            # detection operating point: probability >= the threshold calibrated on validation
            "active_op_recall": op.get("recall"), "active_op_precision": op.get("precision"),
            "visibility_mae": vis.get("mean_abs_error"), "visibility_smoke_IoU": vis.get("smoke_IoU_at_0.3"),
            "seconds_per_frame": metrics.get("segmentation_seconds_per_frame")}


def aggregate(summaries):
    """Mean and sample standard deviation per metric over seeds (None values skipped).

    Returns (mean, spread); spread is None for a metric seen in fewer than two seeds.
    """
    summaries = [s for s in summaries if s]
    if not summaries:
        return None, None
    mean, spread = {}, {}
    for key in summaries[0]:
        values = [s[key] for s in summaries if s.get(key) is not None]
        if not values:
            mean[key], spread[key] = None, None
            continue
        m = sum(values) / len(values)
        mean[key] = m
        spread[key] = math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else None
    return mean, spread


def condition_label(split, kind, level):
    """Folder name of an extra evaluation, e.g. ('val', 'smoke', 0.8) -> 'val_smoke_0.8' (as evaluate() names it)."""
    return f"{split}_{kind}_{level:g}"


def evaluate_conditions(cfg, conditions):
    """Score a trained run under extra conditions [(split, corruption, level), ...]; skips ones already scored.

    Validation conditions use the plain 0.5 alarm threshold (like val_calibration); test conditions use the
    thresholds calibrated on clean validation. Returns {label: summary or None}.
    """
    import traceback
    from .evaluate import evaluate
    out, records = {}, None
    for split, kind, level in conditions:
        label = condition_label(split, kind, level)
        if metrics_file(cfg, label) is None:
            try:
                records = records or study.prepare(cfg)
                evaluate(cfg, records, split=split, corruption=kind, severity=level, save_outputs=False,
                         use_calibrated=split == "test")
            except Exception as error:
                traceback.print_exc()
                study.log_error(cfg["output_root"], cfg["run_name"], label, f"{type(error).__name__}: {error}")
            finally:
                study.free_memory()
        out[label] = summary(metrics_file(cfg, label))
    return out


def run(cfg, conditions=()):
    """Train (if needed) and evaluate one setting with one seed on validation and test (plus any extra conditions,
    see evaluate_conditions); returns its numbers."""
    score = study.run_experiment(cfg, stage="all")
    val = summary(metrics_file(cfg, "val_calibration"))   # written by the validation pass of the evaluate stage
    entry = {"run_name": cfg["run_name"], "seed": cfg["seed"], "ok": score is not None and val is not None,
             "val": val, "test": summary(metrics_file(cfg, "test"))}
    if entry["ok"] and conditions:
        entry.update(evaluate_conditions(cfg, conditions))
    return entry


def run_seeds(base, overrides, split, epochs, seeds, conditions=()):
    """Run one setting once per seed. For 'val', 'test' and each extra condition label, the entry holds the mean over
    seeds under that name and the spread under '<name>_sd'."""
    per_seed = [run(configure(base, overrides, split, epochs, seed), conditions) for seed in seeds]
    out = {"run_names": [e["run_name"] for e in per_seed], "seeds": [int(s) for s in seeds],
           "ok": all(e["ok"] for e in per_seed), "per_seed": per_seed}
    for part in ("val", "test", *[condition_label(*c) for c in conditions]):
        out[part], out[part + "_sd"] = aggregate([e.get(part) for e in per_seed])
    return out


def short(entry):
    v = entry.get("val") or {}
    n = len(entry.get("seeds") or [1])
    return (f"val Active recall {v.get('active_recall')}, frame recall {v.get('active_frame_recall')}, "
            f"mIoU {v.get('mIoU')} (mean of {n} seed(s))") if entry["ok"] else "failed"


def delta(a, b):
    return None if a is None or b is None else a - b


def clear_difference(a, a_sd, b, b_sd):
    """'yes' when two seed means differ by more than their spreads added together, 'no' when not,
    'n/a' with a single seed (the spread is unknown, so the difference cannot be judged)."""
    if a is None or b is None:
        return "n/a"
    if a_sd is None or b_sd is None:
        return "n/a"
    return "yes" if abs(a - b) > a_sd + b_sd else "no"


# ----------------------------------------------------------------------------- what each study did
class StudyRecord:
    """<results>/studies/<split>/studies_state.json: per study, what ran and which setting it carries forward.

    Each held-out site has its own record and folders, so a study can be run in both directions
    (train Canopy / test Graminoid and train Graminoid / test Canopy) without mixing them.
    """

    def __init__(self, base, split):
        self.base, self.split = base, split
        self.root = Path(base["output_root"]) / "studies" / split
        self.path = self.root / "studies_state.json"
        self.data = read_json(self.path) if self.path.exists() else {}
        self.data.setdefault("split", split)
        self.data.setdefault("studies", {})

    def save(self):
        write_json(self.path, self.data)

    def epochs(self):
        return int(self.base["studies"]["epochs"])

    def seeds(self):
        return [int(s) for s in self.base["studies"]["seeds"]]

    def folder(self, name):
        path = self.root / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def require(self, study_id, hint):
        if not self.data["studies"].get(study_id, {}).get("done"):
            raise SystemExit(f"Study {study_id} has not finished yet for split {self.split}. Run first:  {hint}")

    def baseline(self):
        a1 = self.data["studies"].get("A1", {})
        return next((c for c in a1.get("runs", []) if c.get("role") == "baseline"), None) or {}

    def baseline_val(self):
        return self.baseline().get("val")


# ----------------------------------------------------------------------------- comparison tables
COLUMNS = [("val", "active_recall", "Val Active recall"), ("val", "active_frame_recall", "Val Active frame recall"),
           ("val", "active_precision", "Val Active precision"), ("val", "active_F1", "Val Active F1/Dice"),
           ("val", "active_IoU", "Val Active IoU"), ("val", "smoldering_recall", "Val Smoldering recall"),
           ("val", "mIoU", "Val mIoU"), ("val", "macro_Dice", "Val macro Dice"),
           ("test", "active_recall", "Test Active recall"), ("test", "active_frame_recall", "Test Active frame recall"),
           ("test", "active_precision", "Test Active precision"), ("test", "mIoU", "Test mIoU")]


def fmt(value):
    return "n/a" if value is None else f"{value:.4f}"


def fmt_sd(value, sd):
    """'0.7835 ± 0.0120' over several seeds, plain '0.7835' for one seed."""
    return fmt(value) if value is None or sd is None else f"{value:.4f} ± {sd:.4f}"


def signed(value):
    return "n/a" if value is None else f"{value:+.4f}"


def write_table(folder, title, intro, rows, columns=None, delta_label="Δ val recall vs baseline"):
    """rows: dicts with group, change, run_names, seeds, <part>, <part>_sd for every part named in the columns,
    d_baseline, clear, status. columns: [(part, metric, label)], default COLUMNS (clean val and test)."""
    columns = columns or COLUMNS
    head = ["Group", "What changed", "Seeds", *[c[2] for c in columns], delta_label,
            "Beyond seed spread?", "Status", "Runs"]
    lines = [f"# {title}", "", *intro, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    csv_rows = []
    for r in rows:
        values = [(r.get(part) or {}).get(key) for part, key, _ in columns]
        spreads = [(r.get(part + "_sd") or {}).get(key) for part, key, _ in columns]
        lines.append("| " + " | ".join([r["group"], r["change"], str(len(r.get("seeds") or [])),
                                        *[fmt_sd(v, s) for v, s in zip(values, spreads)], signed(r.get("d_baseline")),
                                        r.get("clear", "n/a"), r["status"],
                                        ", ".join(f"`{n}`" for n in r.get("run_names", []))]) + " |")
        row = {"group": r["group"], "change": r["change"], "seeds": " ".join(map(str, r.get("seeds") or []))}
        for (_, _, label), v, s in zip(columns, values, spreads):
            row[label], row[label + " (sd)"] = v, s
        row.update(delta_val_recall_vs_baseline=r.get("d_baseline"), beyond_seed_spread=r.get("clear", "n/a"),
                   status=r["status"], run_names=" ".join(r.get("run_names", [])))
        csv_rows.append(row)
    lines += ["", "Validation scores are used for choices; test scores are for information only. Values are the mean "
              "over the seeds, ± the sample standard deviation when there are two or more. 'Beyond seed spread?' is "
              "'yes' when the difference from the baseline is larger than the two spreads added together; with one "
              "seed it cannot be judged ('n/a'), and differences below about 0.04 may be noise. "
              "'Active recall' counts pixels (how much of the fire is outlined); 'Active frame recall' counts images "
              "with Active fire in which an Active region was raised (was the fire noticed). Checkpoints are kept by "
              "validation Active recall with a minimum Active precision."]
    (Path(folder) / "comparison_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    study.write_csv(Path(folder) / "comparison_table.csv", csv_rows)
    print(f"\nComparison table: {Path(folder) / 'comparison_table.md'}")
