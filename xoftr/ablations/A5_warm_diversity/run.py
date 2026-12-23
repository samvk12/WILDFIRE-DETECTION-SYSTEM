"""A5 - Warm diversity: do more varied burned-ground samples stop the models from calling burned ground Background?

  python ablations/A5_warm_diversity/run.py --seeds 42 43 44            # all settings (the A1 runs are reused)
  python ablations/A5_warm_diversity/run.py --only rgb_warm early_warm   # a subset (their references are added)

Settings: a5_settings.py. Writes <results>/studies/<split>/A5_warm_diversity/comparison_table.md.
The validation clips contain almost no burned ground (1.4% of pixels), so validation can only check that Active fire
does not get worse; the Warm gain itself is visible on the test site only. Confirm it with --split canopy.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import a5_settings as A5
from wildfire import study, studies

STUDY_ID, FOLDER, TITLE = "A5", "A5_warm_diversity", "More diverse Warm (burned ground) samples"
COLUMNS = [("val", "active_recall", "Val Active recall"), ("val", "active_precision", "Val Active precision"),
           ("test", "warm_recall", "Test Warm recall"), ("test", "warm_precision", "Test Warm precision"),
           ("test", "warm_IoU", "Test Warm IoU"), ("test", "active_recall", "Test Active recall"),
           ("test", "active_precision", "Test Active precision"), ("test", "burning_recall", "Test burning recall"),
           ("test", "burning_IoU", "Test burning IoU"), ("test", "mIoU", "Test mIoU")]


def run_split(base, split, seeds, only):
    record = studies.StudyRecord(base, split)
    wanted = [s for s in A5.SETTINGS if not only or s[0] in only or any(s[0] == o[1] for o in A5.SETTINGS if o[0] in only)]
    runs, rows = {}, []
    for name, reference, label, overrides in wanted:
        entry = studies.run_seeds(base, overrides, split, record.epochs(), seeds)
        entry.update(name=name, label=label, overrides=dict(overrides), reference=reference)
        runs[name] = entry
        ref = runs.get(reference)
        val, ref_val = entry["val"] or {}, (ref or {}).get("val") or {}
        change = studies.delta(val.get("active_recall"), ref_val.get("active_recall"))
        status = ("failed" if not entry["ok"] else "reference" if ref is None else "Active recall kept"
                  if change is not None and change >= -A5.ACTIVE_LOSS_ALLOWED else "Active recall lost")
        test, sd, ref_test = entry["test"] or {}, entry["test_sd"] or {}, (ref or {}).get("test") or {}
        rows.append({"group": "reference" if ref is None else "change", "change": label, "run_names": entry["run_names"],
                     "seeds": entry["seeds"], "val": entry["val"], "val_sd": entry["val_sd"], "test": entry["test"],
                     "test_sd": entry["test_sd"], "d_baseline": studies.delta(test.get("warm_IoU"), ref_test.get("warm_IoU")),
                     "clear": "n/a" if ref is None else studies.clear_difference(
                         test.get("warm_IoU"), sd.get("warm_IoU"), ref_test.get("warm_IoU"),
                         (ref["test_sd"] or {}).get("warm_IoU")), "status": status})
    intro = [f"Held-out (test) site: **{split.capitalize()}**. {record.epochs()} epochs per run, seeds "
             f"{', '.join(map(str, seeds))}. Each change is compared with the A1 model it is built on.", "",
             "Burning = Active and Smoldering merged. Validation holds almost no Warm pixels, so it only guards Active "
             "recall; the Warm gain is read on the test site and needs confirming in the other direction."]
    studies.write_table(record.folder(FOLDER), f"{STUDY_ID} - {TITLE} (held out: {split})", intro, rows, columns=COLUMNS,
                        delta_label="Δ test Warm IoU vs reference")
    done = all(r["ok"] for r in runs.values())
    record.data["studies"][STUDY_ID] = {"title": TITLE, "runs": list(runs.values()), "seeds": seeds, "done": done}
    record.save()
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="local_config.json")
    parser.add_argument("--split", default="graminoid", help="held-out site: graminoid, canopy or both")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--only", nargs="+", choices=[s[0] for s in A5.SETTINGS], default=None)
    args = parser.parse_args()
    base = study.load_base(args)
    seeds = args.seeds or [int(s) for s in base["studies"]["seeds"]]
    failed = [s for s in study.split_list(args.split) if not run_split(base, s, seeds, args.only)]
    if failed:
        raise SystemExit(f"A5 did not finish for {', '.join(failed)} (see ablation_errors.csv)")


if __name__ == "__main__":
    main()
