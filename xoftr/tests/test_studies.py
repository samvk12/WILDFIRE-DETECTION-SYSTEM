"""Tests for the ablation studies (ablations/, wildfire/studies.py): so far the A1 baseline study and the
evaluation rules every study uses (checkpoint by Active recall, frame recall, several seeds, both directions)."""
import copy
import random
from pathlib import Path

import pytest
import torch

from test_pipeline import fake_xoftr_checkpoint, make_records, run_script
from wildfire import studies
from wildfire.common import PROJECT, load_config, normalize_config, read_json, write_json
from wildfire.train import selection_score


@pytest.fixture
def scfg(tmp_path):
    cfg = load_config(PROJECT / "config.json")
    cfg.update(device="cpu", cache_root=str(tmp_path / "cache"), output_root=str(tmp_path / "runs"), run_name="smoke")
    cfg["registration"]["method"] = "provided"
    cfg["model"].update(pretrained=False, decoder_dim=32)
    cfg["data"].update(crop_size=64, stride=48, num_workers=0, working_long_side=0, patches_per_image=1)
    cfg["training"].update(epochs=1, batch_size=2, amp=False)
    cfg["studies"]["epochs"] = 1
    return cfg


def test_new_switches_default_to_the_original_recipe(scfg):
    cfg = normalize_config(copy.deepcopy(scfg))
    assert cfg["training"]["class_weights"] is True and cfg["data"]["flip"] is True
    assert cfg["training"]["select_metric"] == "mIoU"           # final runs keep the original rule
    old = copy.deepcopy(scfg)                       # a settings file written before these keys existed
    old["training"].pop("class_weights")
    old["training"].pop("select_metric")
    old["training"].pop("min_active_precision")
    old["data"].pop("flip")
    old.pop("studies")
    old = normalize_config(old)
    assert old["training"]["class_weights"] is True and old["data"]["flip"] is True and old["studies"]["epochs"] == 15
    assert old["training"]["select_metric"] == "mIoU" and old["training"]["min_active_precision"] == 0.3
    assert old["studies"]["seeds"] == [42] and old["studies"]["select_metric"] == "active_recall"


def test_unknown_selection_rule_and_empty_seeds_are_rejected(scfg):
    bad = copy.deepcopy(scfg)
    bad["studies"]["select_metric"] = "accuracy"
    with pytest.raises(ValueError):
        normalize_config(bad)
    bad = copy.deepcopy(scfg)
    bad["studies"]["seeds"] = []
    with pytest.raises(ValueError):
        normalize_config(bad)


def test_vanilla_settings_switch_every_technique_off(scfg):
    cfg = studies.configure(scfg, studies.VANILLA, "canopy", 3)
    t, d = cfg["training"], cfg["data"]
    assert cfg["model"]["name"] == "early" and cfg["model"]["backbone"] == "mit_b0"
    assert cfg["registration"]["method"] == "provided" and d["thermal_repr"] == "color"
    assert t["class_weights"] is False and t["dice_weight"] == 0.0
    assert t["thermal_dropout"] == 0.0 and t["rgb_corruption_probability"] == 0.0
    assert d["fire_crop_probability"] == 0.0 and d["flip"] is True and t["epochs"] == 3
    assert studies.configure(scfg, studies.BASELINE_RGB, "canopy", 3)["model"]["name"] == "rgb"


def test_study_runs_keep_the_checkpoint_by_active_recall(scfg):
    cfg = studies.configure(scfg, studies.VANILLA, "canopy", 3)
    assert cfg["training"]["select_metric"] == "active_recall"
    assert cfg["training"]["min_active_precision"] == scfg["studies"]["min_active_precision"]
    other = copy.deepcopy(scfg)
    other["studies"]["min_active_precision"] = 0.5
    assert studies.configure(other, studies.VANILLA, "canopy", 3)["run_name"] != cfg["run_name"]   # rule is in the name


def test_identical_settings_share_one_run_name(scfg):
    a = studies.configure(scfg, {**studies.VANILLA, "training.learning_rate": 1e-4}, "canopy", 3)
    b = studies.configure(scfg, {"training.learning_rate": 1e-4, **studies.VANILLA}, "canopy", 3)
    assert a["run_name"] == b["run_name"] and a["run_name"].startswith("S_canopy_early_provided_b0_color_e3_s42_")
    assert studies.configure(scfg, studies.VANILLA, "canopy", 4)["run_name"] != a["run_name"]    # epochs differ
    assert studies.configure(scfg, studies.VANILLA, "canopy", 3)["run_name"] != a["run_name"]    # learning rate differs
    moved = copy.deepcopy(scfg)                     # the worker count does not change the name
    moved["data"]["num_workers"] = 7
    assert studies.configure(moved, studies.VANILLA, "canopy", 3)["run_name"] == \
           studies.configure(scfg, studies.VANILLA, "canopy", 3)["run_name"]


def test_each_seed_gets_its_own_run(scfg):
    a = studies.configure(scfg, studies.VANILLA, "canopy", 3, seed=1)
    b = studies.configure(scfg, studies.VANILLA, "canopy", 3, seed=2)
    assert a["seed"] == 1 and b["seed"] == 2 and "_s1_" in a["run_name"] and "_s2_" in b["run_name"]
    assert a["run_name"] != b["run_name"]
    assert studies.configure(scfg, studies.VANILLA, "canopy", 3)["seed"] == scfg["studies"]["seeds"][0]


def _val(recall, precision, miou=0.4):
    return {"mIoU": miou, "per_class": {"active": {"recall": recall, "precision": precision}}}


def test_selection_score_rules():
    assert selection_score(_val(0.9, 0.1, miou=0.33), {}) == 0.33                      # default: mIoU
    rule = {"select_metric": "active_recall", "min_active_precision": 0.3}
    assert selection_score(_val(0.7, 0.5), rule) == 0.7
    flooded = selection_score(_val(0.99, 0.1), rule)                                    # below the precision floor
    assert flooded < selection_score(_val(0.2, 0.5), rule)                              # ranks under every valid epoch
    assert selection_score(_val(0.6, 0.1), rule) < flooded                              # still ordered by recall
    with pytest.raises(RuntimeError):
        selection_score(_val(None, None), rule)


def test_summary_reads_pixel_and_frame_recall():
    per_class = {n: {"recall": 0.4, "precision": 0.5, "F1": 0.44, "IoU": 0.3} for n in ("active", "smoldering")}
    metrics = {"full_rgb": {"per_class": per_class, "mIoU": 0.3, "macro_Dice": 0.42},
               "frame_detection": {"active": {"TP": 6, "FN": 2, "FP": 1, "TN": 3}}}
    s = studies.summary(metrics)
    assert s["active_recall"] == 0.4 and s["mIoU"] == 0.3
    assert s["active_frame_recall"] == pytest.approx(0.75) and s["active_frame_precision"] == pytest.approx(6 / 7)
    assert s["missed_fire_frames"] == pytest.approx(0.25)
    assert studies.summary(None) is None


def test_aggregate_gives_mean_and_spread():
    mean, sd = studies.aggregate([{"r": 0.7, "p": None}, {"r": 0.8, "p": None}, {"r": 0.9, "p": 0.5}])
    assert mean["r"] == pytest.approx(0.8) and sd["r"] == pytest.approx(0.1)
    assert mean["p"] == 0.5 and sd["p"] is None                     # one value: no spread
    one, one_sd = studies.aggregate([{"r": 0.7}, None])
    assert one["r"] == 0.7 and one_sd["r"] is None
    assert studies.aggregate([]) == (None, None)


def test_clear_difference_needs_a_gap_beyond_the_spreads():
    assert studies.clear_difference(0.80, 0.01, 0.75, 0.01) == "yes"
    assert studies.clear_difference(0.78, 0.02, 0.75, 0.02) == "no"
    assert studies.clear_difference(0.80, None, 0.75, None) == "n/a"     # one seed: cannot judge
    assert studies.fmt_sd(0.5, 0.01) == "0.5000 ± 0.0100" and studies.fmt_sd(0.5, None) == "0.5000"


def test_a1_reanalysis_uses_only_the_exported_values(tmp_path):
    import shutil
    source = PROJECT / "ablations" / "A1_baseline" / "results"
    if not (source / "baseline" / "history.csv").exists():
        pytest.skip("A1 results are not exported in this checkout")
    results = tmp_path / "results"
    shutil.copytree(source, results)
    run_script("ablations/A1_baseline/reanalyse.py", "--results", str(results))
    report = (results / "REANALYSIS.md").read_text(encoding="utf-8")
    for needle in ("Pixel recall and frame recall", "Which epoch the recall rule would keep", "How noisy is validation",
                   "Test confidence intervals", "alarm threshold alone", "What still needs training"):
        assert needle in report, needle
    out = read_json(results / "reanalysis.json")
    for role in ("baseline", "multimodal"):
        choice = out["epoch_choice"][role]
        assert choice["recall_rule"]["val_active_recall"] >= choice["kept_by_mIoU"]["val_active_recall"]
        assert choice["recall_rule"]["val_active_precision"] >= out["min_precision"]
        interval = out["test_interval"][role]["active_IoU"]
        assert interval["low"] <= interval["mean"] <= interval["high"]
        assert 0 <= out["recall"][role]["test"]["active_frame_recall"] <= 1
    assert out["noise_band"]["baseline_sd"]["val_active_recall"] > 0


# ----------------------------------------------------------------------------- A2: smoke-aware fusion
def _normalised(images):
    from wildfire.dataset import image_tensor
    return torch.stack([image_tensor(i) for i in images])


def test_haze_map_rises_under_smoke():
    import numpy as np
    from wildfire.dataset import corrupt_rgb
    from wildfire.model import haze_map
    rng = np.random.default_rng(0)
    clear = rng.integers(0, 120, (64, 96, 3), dtype=np.uint8)
    smoky = corrupt_rgb(clear, "fog", 0.7)
    h_clear, h_smoky = haze_map(_normalised([clear])), haze_map(_normalised([smoky]))
    assert h_clear.shape == (1, 1, 64, 96)
    assert 0 <= float(h_clear.min()) and float(h_smoky.max()) <= 1
    assert float(h_smoky.mean()) > float(h_clear.mean()) + 0.3


def test_visibility_gate_starts_like_the_alignment_gate_and_respects_it():
    from wildfire.model import VisibilityGate
    gate = VisibilityGate(8)
    rgb, ir, haze = torch.randn(2, 8, 4, 4), torch.randn(2, 8, 4, 4), torch.rand(2, 1, 4, 4)
    trust = torch.ones(2, 1, 4, 4)
    trust[1] = 0
    out = gate(rgb, ir, haze, trust)
    assert out.shape == (2, 1, 4, 4)
    assert torch.allclose(out[0], torch.full_like(out[0], torch.sigmoid(torch.tensor(2.0)).item()))
    assert torch.all(out[1] == 0)                        # never uses thermal where alignment is invalid


def test_cmx_vis_model_runs_and_trains_its_gates(scfg):
    from wildfire.model import WildfireCMX, segmentation_loss
    cfg = copy.deepcopy(scfg)
    cfg["model"]["name"] = "cmx_vis"
    model = WildfireCMX(normalize_config(cfg), initialize_pretrained=False)
    rgb, ir = torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)
    valid, reliability = torch.ones(2, 1, 64, 64), torch.ones(2)
    logits = model(rgb, ir, valid, reliability)
    assert logits.shape == (2, 5, 64, 64)
    segmentation_loss(logits, torch.randint(0, 5, (2, 64, 64)), None, 0.0).backward()
    assert len(model.gate_heads) == 4
    assert all(p.grad is not None for p in model.gate_heads.parameters())
    assert not hasattr(WildfireCMX({**cfg, "model": {**cfg["model"], "name": "cmx_gated"}}, False), "gate_heads")


def test_training_plume_returns_its_exact_opacity_and_differs_from_the_test_smoke():
    import numpy as np
    from wildfire.dataset import corrupt_rgb, synthetic_plume
    image = np.full((64, 96, 3), 40, np.uint8)
    np.random.seed(0)
    same, none = synthetic_plume(image, 0.0)
    assert np.array_equal(same, image) and none.max() == 0                # strength 0 changes nothing
    np.random.seed(0)
    plume, opacity = synthetic_plume(image, 0.9)
    assert plume.shape == image.shape and plume.dtype == np.uint8 and opacity.shape == image.shape[:2]
    assert 0 <= opacity.min() and opacity.max() <= 0.95 and opacity.max() > 0.5
    assert np.array_equal(plume[opacity == 0], image[opacity == 0])      # untouched where there is no smoke
    assert plume[opacity > 0.5].mean() > image.mean() + 20                # lighter where the smoke is dense
    assert not np.array_equal(plume, corrupt_rgb(image, "smoke", 0.9))


def test_new_training_smokes_return_exact_opacity_and_differ_from_the_test_smoke():
    import numpy as np
    from wildfire.dataset import TRAINING_SMOKE, corrupt_rgb, smoke_opacity, training_smoke
    image = np.full((96, 160, 3), 40, np.uint8)
    test = smoke_opacity(image, 0.8)
    for kind in TRAINING_SMOKE:
        np.random.seed(3)
        smoky, opacity = training_smoke(image, 0.8, kind)
        assert smoky.shape == image.shape and smoky.dtype == np.uint8 and opacity.shape == image.shape[:2], kind
        assert opacity.dtype == np.float32 and 0 <= opacity.min() and opacity.max() <= 0.95, kind
        assert opacity.max() > 0.3, kind                                       # visible smoke at level 0.8
        assert np.abs(opacity - test).mean() > 0.05, kind                      # not the test generator
        assert not np.array_equal(smoky, corrupt_rgb(image, "smoke", 0.8)), kind
        np.random.seed(3)
        assert np.array_equal(training_smoke(image, 0.8, kind)[1], opacity), kind   # reproducible from the seed
        np.random.seed(3)
        assert training_smoke(image, 0.0, kind)[1].max() == 0, kind           # level 0 = no smoke
    np.random.seed(0)
    veil = training_smoke(image, 0.8, "veil")[1]
    assert (veil > 0.15).mean() > 0.95 and (veil > 0.3).mean() > 0.6         # a veil covers almost everything
    with pytest.raises(ValueError):
        training_smoke(image, 0.5, "fog")


def test_smoke_kinds_default_keeps_the_plume_and_a_mix_uses_every_kind(tmp_path, scfg, monkeypatch):
    import numpy as np
    from wildfire import dataset
    from wildfire.registration import prepare_cache
    records = prepare_cache(scfg, make_records(tmp_path))
    used = []
    for name in ("synthetic_plume", "synthetic_veil", "synthetic_billow"):
        monkeypatch.setattr(dataset, name, lambda image, s, name=name: (used.append(name), (image, np.zeros(image.shape[:2], np.float32)))[1])
    cfg = copy.deepcopy(scfg)
    cfg["training"].update(smoke_probability=1.0)
    for i in range(6):
        dataset.TrainingDataset(records, cfg)[i % len(records)]
    assert set(used) == {"synthetic_plume"}                                    # absent smoke_kinds = v1 behaviour
    used.clear()
    cfg["training"]["smoke_kinds"] = ["plume", "veil", "billow"]
    random.seed(0)
    for i in range(30):
        dataset.TrainingDataset(records, cfg)[i % len(records)]
    assert set(used) == {"synthetic_plume", "synthetic_veil", "synthetic_billow"}


def test_new_a2_keys_are_validated_but_leave_existing_run_names_alone(scfg):
    old = studies.configure(scfg, studies.VANILLA, "graminoid", 1)
    assert "smoke_kinds" not in old["training"] and "visibility_head" not in old["model"]   # no new defaults
    for key, value in (("training.smoke_kinds", ["fog"]), ("training.smoke_kinds", []),
                       ("training.visibility_dice", -1), ("model.visibility_head", "huge")):
        with pytest.raises(ValueError):
            studies.configure(scfg, {**studies.VANILLA, key: value}, "graminoid", 1)
    new = studies.configure(scfg, {**studies.VANILLA, "model.visibility_head": "context"}, "graminoid", 1)
    assert new["run_name"] != old["run_name"]


def test_new_a3_keys_are_validated_but_leave_existing_run_names_alone(scfg):
    old = studies.configure(scfg, studies.VANILLA, "graminoid", 1)
    assert not {"active_tversky_weight", "tversky_alpha", "ema_decay"} & set(old["training"])   # no new defaults
    for key, value in (("training.active_tversky_weight", -1), ("training.tversky_alpha", 1.5),
                       ("training.ema_decay", 1.0), ("training.ema_decay", 0)):
        with pytest.raises(ValueError):
            studies.configure(scfg, {**studies.VANILLA, key: value}, "graminoid", 1)
    new = studies.configure(scfg, {**studies.VANILLA, "training.ema_decay": 0.999}, "graminoid", 1)
    assert new["run_name"] != old["run_name"]


def test_focal_tversky_punishes_missed_fire_more_than_false_alarms():
    from wildfire.model import focal_tversky_loss
    target = torch.full((1, 8, 8), 3, dtype=torch.long)
    target[:, :4, :4] = 0                                            # 16 Active pixels
    target[:, 7, 7] = 255                                            # ignored pixel

    def logits_for(active_mask):
        out = torch.full((1, 5, 8, 8), -8.0)
        out[:, 3] = 8.0
        out[:, 0][active_mask] = 16.0
        return out
    perfect = target == 0
    missed = perfect.clone()
    missed[:, :2, :4] = False                                        # 8 Active pixels missed
    extra = perfect.clone()
    extra[:, 4:6, :4] = True                                         # 8 false Active pixels
    assert focal_tversky_loss(logits_for(perfect), target) < 0.01
    assert focal_tversky_loss(logits_for(missed), target) > focal_tversky_loss(logits_for(extra), target)
    none = torch.full((1, 8, 8), 3, dtype=torch.long)
    assert focal_tversky_loss(logits_for(torch.zeros_like(perfect)), none) < 0.02   # no fire, none predicted
    logits = logits_for(missed).requires_grad_()
    focal_tversky_loss(logits, target).backward()
    assert torch.isfinite(logits.grad).all()


def test_ema_weights_are_validated_saved_and_resumed(tmp_path, scfg):
    from wildfire.registration import prepare_cache
    from wildfire.train import train
    torch.set_num_threads(2)
    cfg = copy.deepcopy(scfg)
    cfg["training"].update(epochs=2, ema_decay=0.5, active_tversky_weight=1.0, class_weights=True)
    cfg = normalize_config(cfg)
    records = prepare_cache(cfg, make_records(tmp_path))
    best = train(cfg, records)
    out = best.parent
    saved, last = torch.load(best, weights_only=False), torch.load(out / "last.pt", weights_only=False)
    assert saved["weights"] == "ema" and "ema" in last
    ema_model = {k[len("module."):]: v for k, v in last["ema"].items() if k.startswith("module.")}
    if saved["epoch"] == last["epoch"]:                              # best.pt holds the average, not the raw weights
        assert all(torch.equal(ema_model[k], v) for k, v in saved["model"].items())
        assert any(not torch.equal(last["model"][k], v) for k, v in saved["model"].items() if v.is_floating_point())
    cfg["training"]["epochs"] = 3
    write_json(out / "config.json", cfg)
    train(cfg, records, resume=True)                                 # resume restores the average too
    assert torch.load(out / "last.pt", weights_only=False)["epoch"] == 2


def test_a3_settings_reuse_the_a2_reference_and_change_only_the_recipe():
    import importlib.util
    path = PROJECT / "ablations" / "A3_recall_recipe" / "a3_settings.py"
    spec = importlib.util.spec_from_file_location("a3_settings", path)
    A3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A3)
    changed = {k for k in A3.RECIPE if A3.RECIPE[k] != A3.REFERENCE.get(k)}
    assert changed == {"training.class_weights", "training.active_tversky_weight", "data.scale_range",
                       "training.ema_decay"}
    assert A3.REFERENCE_EPOCHS == 15 and A3.RECIPE_EPOCHS == 30


def test_context_visibility_head_starts_from_the_dark_channel_prior(scfg):
    from wildfire.model import ContextVisibilityHead, WildfireCMX
    from wildfire.train import visibility_loss
    head = ContextVisibilityHead(32)
    features = torch.randn(2, 32, 16, 16)
    clear, hazy = torch.zeros(2, 1, 16, 16), torch.full((2, 1, 16, 16), 0.7)
    assert torch.sigmoid(head(features, clear)).max() < 0.1                    # clear scene: little smoke
    assert torch.sigmoid(head(features, hazy)).min() > 0.85                    # dense haze: smoke, before training
    cfg = copy.deepcopy(scfg)
    cfg["model"].update(name="cmx_vis", visibility_head="context")
    torch.manual_seed(0)
    model = WildfireCMX(normalize_config(cfg), initialize_pretrained=False)
    assert isinstance(model.visibility_head, ContextVisibilityHead)
    rgb, ir = torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)
    valid, reliability, haze = torch.ones(2, 1, 64, 64), torch.ones(2), torch.rand(2, 1, 64, 64)
    smoke = torch.zeros(2, 1, 64, 64)
    smoke[:, :, :32] = 0.9
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(25):
        optimizer.zero_grad()
        _, aux = model(rgb, ir, valid, reliability, haze=haze, return_aux=True)
        loss = visibility_loss(aux, smoke, dice_weight=1.0)
        loss.backward()
        optimizer.step()
        losses.append(float(loss))
    assert aux["opacity_logits"].shape == (2, 1, 16, 16) and losses[-1] < 0.8 * losses[0]
    assert model.visibility_head.out.weight.grad is not None                    # the correction path learns


def test_visibility_dice_term_punishes_predicting_no_smoke():
    from wildfire.train import visibility_loss
    smoke = torch.zeros(1, 1, 64, 64)
    smoke[..., :16, :] = 0.9                                                   # smoke on a quarter of the image
    nothing = {"opacity_logits": torch.full((1, 1, 16, 16), -4.0)}
    right = {"opacity_logits": torch.full((1, 1, 16, 16), -4.0)}
    right["opacity_logits"][..., :4, :] = 3.0
    assert visibility_loss(nothing, smoke, dice_weight=0.0) == visibility_loss(nothing, smoke)   # default unchanged
    gap_bce = visibility_loss(nothing, smoke) - visibility_loss(right, smoke)
    gap_dice = visibility_loss(nothing, smoke, dice_weight=1.0) - visibility_loss(right, smoke, dice_weight=1.0)
    assert gap_dice > gap_bce + 0.5                                            # Dice adds ~1 for missing all smoke
    mask = torch.zeros(1, 1, 64, 64)
    mask[..., 32:, :] = 1                                                      # supervise only the smoke-free half
    assert visibility_loss(nothing, smoke, mask, dice_weight=1.0) < 0.1        # nothing to find there: no penalty
    # Dice uses the binarised target (opacity > 0.3), so light smoke is calibrated by BCE alone: for a faint veil
    # the Dice term is off and the optimum stays at the exact opacity (soft Dice would push it upward)
    faint = torch.full((1, 1, 64, 64), 0.2)
    exact = {"opacity_logits": torch.full((1, 1, 16, 16), float(torch.logit(torch.tensor(0.2))))}
    assert torch.isclose(visibility_loss(exact, faint, dice_weight=1.0), visibility_loss(exact, faint))


def test_footprint_label_rule_ignores_dense_smoke_only_outside_the_thermal_view(tmp_path, scfg, monkeypatch):
    import numpy as np
    from wildfire import dataset
    from wildfire.registration import prepare_cache
    records = prepare_cache(scfg, make_records(tmp_path))
    cfg = copy.deepcopy(scfg)
    cfg["data"].update(fire_crop_probability=0.0, flip=False)
    cfg["training"].update(rgb_corruption_probability=0.0, thermal_dropout=0.0, smoke_probability=1.0,
                           smoke_severity=[0.9, 0.9], smoke_label_policy="footprint", smoke_ignore_opacity=0.6)
    dense = np.full((64, 64), 0.9, np.float32)
    monkeypatch.setattr(dataset, "synthetic_plume", lambda image, s: (image, dense))
    with_thermal = dataset.TrainingDataset(records, cfg)[0]
    ignored, seen = with_thermal["target"] == 255, with_thermal["valid"][0] > 0
    assert seen.float().mean() > 0.8 and not (ignored & seen).any()      # kept wherever thermal sees
    assert torch.equal(ignored, ~seen)                                    # ignored exactly where it does not
    cfg["training"]["thermal_dropout"] = 1.0                              # no thermal at all
    without = dataset.TrainingDataset(records, cfg)[0]
    assert (without["target"] == 255).all()                               # dense smoke, nothing sees: ignored
    cfg["training"]["smoke_label_policy"] = "keep"
    assert not (dataset.TrainingDataset(records, cfg)[0]["target"] == 255).any()


def test_clahe_touches_only_rgb_and_haze_comes_from_the_raw_rgb(scfg):
    import numpy as np
    from wildfire.dataset import clahe_rgb, dark_channel, model_inputs
    rng = np.random.default_rng(1)
    rgb = (90 + rng.integers(0, 30, (64, 96, 3))).astype(np.uint8)       # low contrast
    ir = rng.integers(0, 255, (64, 96, 3), dtype=np.uint8)
    enhanced = clahe_rgb(rgb)
    assert enhanced.shape == rgb.shape and enhanced.dtype == np.uint8 and enhanced.std() > rgb.std()
    cfg = copy.deepcopy(scfg)
    cfg["data"]["rgb_clahe"] = False
    r0, t0, h0 = model_inputs(rgb, ir, cfg)
    cfg["data"]["rgb_clahe"] = True
    r1, t1, h1 = model_inputs(rgb, ir, cfg)
    assert np.array_equal(r0, rgb) and np.array_equal(r1, enhanced)
    assert np.array_equal(t0, ir) and np.array_equal(t1, ir)              # thermal never enhanced
    assert np.array_equal(h0, h1) and np.array_equal(h1, dark_channel(rgb))   # haze from the raw RGB


def test_training_sample_carries_the_smoke_target_and_haze(tmp_path, scfg):
    import numpy as np
    from wildfire.dataset import TrainingDataset
    from wildfire.registration import prepare_cache
    records = prepare_cache(scfg, make_records(tmp_path))
    cfg = copy.deepcopy(scfg)
    cfg["training"].update(smoke_probability=1.0, dark_probability=1.0)
    cfg["data"].update(rgb_clahe=True, scale_range=[0.8, 1.2])
    np.random.seed(0)
    sample = TrainingDataset(records, cfg)[0]
    assert {"smoke", "haze"} <= set(sample)
    assert sample["smoke"].shape == sample["haze"].shape == (1, 64, 64) == (1, *sample["target"].shape)
    assert 0 <= float(sample["smoke"].min()) and float(sample["smoke"].max()) <= 0.95
    assert 0 <= float(sample["haze"].min()) and float(sample["haze"].max()) <= 1
    assert float(sample["smoke"].max()) > 0


def test_visibility_head_learns_the_smoke_opacity(scfg):
    from wildfire.model import WildfireCMX
    from wildfire.train import visibility_loss
    cfg = copy.deepcopy(scfg)
    cfg["model"]["name"] = "cmx_vis"
    torch.manual_seed(0)
    model = WildfireCMX(normalize_config(cfg), initialize_pretrained=False)
    rgb, ir = torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)
    valid, reliability, haze = torch.ones(2, 1, 64, 64), torch.ones(2), torch.rand(2, 1, 64, 64)
    smoke = torch.zeros(2, 1, 64, 64)
    smoke[:, :, :32] = 0.9                                                # smoke over the top half
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(25):
        optimizer.zero_grad()
        _, aux = model(rgb, ir, valid, reliability, haze=haze, return_aux=True)
        loss = visibility_loss(aux, smoke)
        loss.backward()
        optimizer.step()
        losses.append(float(loss))
    assert losses[-1] < 0.8 * losses[0]
    assert len(aux["gates"]) == 4 and aux["opacity_logits"].shape == (2, 1, 16, 16)
    rgb_model = WildfireCMX({**cfg, "model": {**cfg["model"], "name": "rgb"}}, False)
    assert visibility_loss(rgb_model(rgb, ir, valid, reliability, return_aux=True)[1], smoke) is None


def test_visibility_loss_skips_pixels_with_probable_real_smoke(tmp_path, scfg):
    import numpy as np
    from wildfire.dataset import TrainingDataset, load_cached
    from wildfire.registration import prepare_cache
    from wildfire.train import visibility_loss
    logits = torch.full((1, 1, 4, 4), 3.0)                               # predicts dense smoke everywhere
    smoke = torch.zeros(1, 1, 16, 16)                                    # no synthetic smoke
    mask = torch.zeros(1, 1, 16, 16)
    mask[..., :, :8] = 1                                                 # supervise the left half only
    aux = {"opacity_logits": logits}
    full = visibility_loss(aux, smoke)
    assert visibility_loss(aux, smoke, mask) == pytest.approx(float(full), rel=1e-5)   # uniform: same mean
    logits[..., :, 2:] = -3.0                                            # right half now says "no smoke"
    assert visibility_loss(aux, smoke, mask) > visibility_loss(aux, smoke)             # only the wrong half counts
    assert visibility_loss(aux, smoke, torch.zeros_like(mask)) == 0                   # nothing supervised
    # the dataset marks 'unknown' pixels (real smoke obstruction) and padding as not supervised
    records = prepare_cache(scfg, make_records(tmp_path))
    cfg = copy.deepcopy(scfg)
    cfg["data"].update(flip=False, fire_crop_probability=0.0)
    cfg["training"].update(visibility_ignore_dark=None, rgb_corruption_probability=0.0, thermal_dropout=0.0)
    np.random.seed(0)
    sample = TrainingDataset(records, cfg)[0]
    target, supervised = sample["target"], sample["smoke_mask"][0] > 0
    assert not (supervised & (target == 4)).any() and supervised[target < 4].all()
    cfg["training"]["visibility_ignore_unknown"] = False
    assert (TrainingDataset(records, cfg)[0]["smoke_mask"] > 0).all()


def test_verified_trust_puts_every_checked_alignment_on_one_scale(tmp_path, scfg):
    from wildfire.registration import register_record
    record = make_records(tmp_path)[0]
    cfg = copy.deepcopy(scfg)
    cfg["registration"]["method"] = "provided"
    _, quality = register_record(normalize_config(cfg), record)
    assert quality["accepted"] and quality["reliability"] == 1.0 and "quality_score" not in quality
    cfg["registration"]["method"] = "xoftr_pooled"
    for trust, expected in (("quality", 0.5), ("verified", 1.0)):
        cfg["registration"]["trust"] = trust
        _, report = register_record(normalize_config(cfg), record, pooled={})       # no pooled estimate -> fallback
        assert report["fallback"] and report["reliability"] == expected
    late = {**record, "sync_gap_s": 0.5}
    assert register_record(normalize_config(cfg), late, pooled={})[1]["reliability"] == 0.0   # bad sync: no trust


def test_predict_tiled_returns_the_smoke_map_only_for_cmx_vis(scfg):
    import numpy as np
    from wildfire.inference import predict_tiled
    from wildfire.model import WildfireCMX
    data = {"rgb": np.full((80, 100, 3), 120, np.uint8), "ir": np.full((80, 100, 3), 60, np.uint8),
            "valid": np.ones((80, 100), np.uint8), "reliability": np.float32(1.0)}
    for name, has_map in (("cmx_vis", True), ("rgb", False)):
        cfg = copy.deepcopy(scfg)
        cfg["model"]["name"] = name
        model = WildfireCMX(normalize_config(cfg), initialize_pretrained=False)
        probs, opacity = predict_tiled(model, data, cfg, torch.device("cpu"), with_opacity=True)
        assert probs.shape == (5, 80, 100) and np.allclose(probs.sum(0), 1, atol=1e-4)
        assert (opacity is not None) == has_map
        if has_map:
            assert opacity.shape == (80, 100) and 0 <= opacity.min() and opacity.max() <= 1
        assert predict_tiled(model, data, cfg, torch.device("cpu")).shape == (5, 80, 100)   # old call unchanged


def test_thermal_stress_conditions():
    import numpy as np
    from wildfire.dataset import corrupt_rgb, corrupt_thermal, smoke_opacity
    ir = np.zeros((40, 60, 3), np.uint8)
    ir[10:20, 10:20] = 255
    valid = np.ones((40, 60), np.uint8)
    shifted, shifted_valid = corrupt_thermal(ir, valid, "thermal_shift", 5)
    assert shifted[15:25, 15:25].min() == 255 and shifted_valid[:5].sum() == 0 and shifted_valid[5:, 5:].all()
    weak, weak_valid = corrupt_thermal(ir, valid, "thermal_degrade", 0.5)
    assert weak.max() < 255 and weak.std() < ir.std() and np.array_equal(weak_valid, valid)
    assert corrupt_thermal(ir, valid, "thermal_off", 1)[1].sum() == 0
    assert np.array_equal(corrupt_thermal(ir, valid, "smoke", 0.8)[0], ir)          # RGB kinds leave thermal alone
    rgb = np.full((40, 60, 3), 30, np.uint8)
    assert np.array_equal(corrupt_rgb(rgb, "thermal_shift", 5), rgb)               # thermal kinds leave RGB alone
    assert corrupt_rgb(rgb, "dark_smoke", 0.8).mean() < corrupt_rgb(rgb, "smoke", 0.8).mean()
    opacity = smoke_opacity(rgb, 0.8)
    blended = corrupt_rgb(rgb, "smoke", 0.8).astype(float)
    assert np.allclose(blended[..., 0], np.clip(30 * (1 - opacity) + 205 * opacity, 0, 255), atol=1.01)


def test_matching_clahe_can_be_rgb_only():
    import cv2
    import numpy as np
    from wildfire.registration import matching_gray
    rng = np.random.default_rng(2)
    image = (100 + rng.integers(0, 20, (64, 96, 3))).astype(np.uint8)
    plain = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    assert np.array_equal(matching_gray(image, "thermal", "rgb"), plain)          # thermal matched as recorded
    assert not np.array_equal(matching_gray(image, "rgb", "rgb"), plain)          # RGB enhanced
    assert not np.array_equal(matching_gray(image, "thermal", True), plain)       # True = both
    assert np.array_equal(matching_gray(image, "rgb", False), plain)


def test_landmark_error_uses_only_clicked_landmarks(tmp_path):
    import numpy as np
    from wildfire.registration import control_point_error, landmark_points
    H = np.array([[2.0, 0, 10], [0, 2.0, 5], [0, 0, 1]])
    ir = [[5, 5], [30, 8], [12, 25], [40, 30], [20, 15]]
    rgb = [[2 * x + 10, 2 * y + 5] for x, y in ir]

    def write(n_points, rmse):
        folder = tmp_path / f"clip{len(list(tmp_path.iterdir()))}"
        folder.mkdir()
        corr = [{"frame": "f00300.png", "ir": ir[i % 5], "rgb": rgb[i % 5]} for i in range(n_points)]
        write_json(folder / "points.json", {"subsets": [{"frame_start": "f00300.png", "frame_end": "f00900.png",
                                                         "correspondences": corr}]})
        write_json(folder / "homography.json", {"subsets": [{"frame_start": "f00300.png", "frame_end": "f00900.png",
                                                             "matrix": H.tolist(), "rmse_px": rmse}]})
        return folder / "homography.json"

    clicked = landmark_points(write(5, 2.0), "f00600")
    assert clicked is not None and len(clicked[0]) == 5
    assert control_point_error(H, clicked) == pytest.approx(0, abs=1e-4)
    shifted = H.copy()
    shifted[0, 2] += 7
    assert control_point_error(shifted, clicked) == pytest.approx(7, abs=1e-3)
    assert landmark_points(write(24, 0.0), "f00600") is None                       # generated grid: not independent
    assert landmark_points(write(5, 2.0), "f01200") is None                        # frame outside the range
    assert control_point_error(None, clicked) is None


def test_recall_at_precision_threshold_and_operating_point():
    from wildfire.evaluate import choose_threshold, operating_point
    from wildfire.metrics import BinaryPR
    import numpy as np
    rng = np.random.default_rng(3)
    target = rng.random(20000) < 0.1
    score = np.clip(np.where(target, 0.6, 0.2) + rng.normal(0, 0.15, target.shape), 0, 1)
    curve = BinaryPR()
    curve.update(score, target)
    curve = curve.result()
    f1_t = choose_threshold(curve, "f1")
    recall_t = choose_threshold(curve, "recall_at_precision", 0.3)
    assert recall_t <= f1_t                                                         # recall-oriented = lower threshold
    low, high = operating_point(curve, recall_t), operating_point(curve, f1_t)
    assert low["recall"] >= high["recall"] and low["precision"] >= 0.3 - 1e-6
    assert choose_threshold(curve, "recall_at_precision", 1.01) == f1_t            # impossible floor: best F1


def test_smoke_augmentation_is_off_by_default_and_applied_when_switched_on(tmp_path, scfg, monkeypatch):
    import numpy as np
    from wildfire import dataset
    from wildfire.registration import prepare_cache
    assert normalize_config(copy.deepcopy(scfg))["training"]["smoke_probability"] == 0.0
    records = prepare_cache(scfg, make_records(tmp_path))
    calls = []
    monkeypatch.setattr(dataset, "synthetic_plume",
                        lambda image, s: calls.append(s) or (image, np.zeros(image.shape[:2], np.float32)))
    cfg = copy.deepcopy(scfg)
    cfg["training"].update(rgb_corruption_probability=0.0, thermal_dropout=0.0, smoke_probability=0.0)
    dataset.TrainingDataset(records, cfg)[0]
    assert not calls
    cfg["training"].update(smoke_probability=1.0, smoke_severity=[0.3, 0.4])
    dataset.TrainingDataset(records, cfg)[0]
    assert len(calls) == 1 and 0.3 <= calls[0] <= 0.4
    bad = copy.deepcopy(scfg)
    bad["training"]["smoke_severity"] = [0.9, 0.2]
    with pytest.raises(ValueError):
        normalize_config(bad)


def test_a2_checks_and_study_end_to_end(tmp_path, scfg, monkeypatch):
    from wildfire import study
    from wildfire.registration import prepare_cache
    created = fake_xoftr_checkpoint()
    try:
        records = make_records(tmp_path)
        scfg["registration"]["resize"] = 128
        write_json(Path(scfg["cache_root"]) / "manifest_canopy.json", records)
        monkeypatch.setattr(study, "prepare", lambda c: prepare_cache(c, records))
        config = tmp_path / "cfg.json"
        write_json(config, scfg)
        root = Path(scfg["output_root"])
        folder = root / "studies" / "canopy" / "A2_smoke_aware_fusion"
        torch.set_num_threads(2)

        # S0: alignment options (no landmarks in the synthetic data -> landmark error n/a)
        run_script("ablations/A2_smoke_aware_fusion/check_alignment.py", "--config", str(config), "--split", "canopy",
                   "--smoke-sample", "2")
        check = read_json(folder / "alignment_check.json")
        assert [v["method"] for v in check["variants"]] == ["provided", "xoftr", "xoftr_pooled", "xoftr", "xoftr_pooled"]
        assert check["recommended"]["method"] == "xoftr_pooled" and len(check["smoke"]) in (0, 2, 4)
        assert all(s["frames"] >= s["still_aligned"] for s in check["smoke"])
        assert "Recommended for run.py" in (folder / "ALIGNMENT.md").read_text(encoding="utf-8")

        # S1: real-data integrity check (here on the synthetic samples), CPU only
        run_script("ablations/A2_smoke_aware_fusion/check_pipeline.py", "--config", str(config), "--split", "canopy",
                   "--images", "2", "--alignment", "provided", "--no-gpu-check")
        integrity = read_json(folder / "check" / "check_pipeline.json")
        assert integrity["pass"] and len(list((folder / "check").glob("preview_*.png"))) == 2

        # real-smoke candidates, then the claim check with a confirmed list
        candidates = tmp_path / "candidates.csv"
        run_script("ablations/A2_smoke_aware_fusion/find_smoky_frames.py", "--config", str(config), "--split", "canopy",
                   "--out", str(candidates))
        assert "sample3" in candidates.read_text(encoding="utf-8")            # the only test frame
        confirmed = tmp_path / "real_smoke_frames.txt"
        confirmed.write_text("sample3\n", encoding="utf-8")
        run_script("ablations/A2_smoke_aware_fusion/run.py", "--config", str(config), "--split", "canopy",
                   "--seeds", "1", "--only", "rgb_ref", "proposed", "--real-smoke-list", str(confirmed))
        table = (folder / "comparison_table.md").read_text(encoding="utf-8")
        for needle in ("RGB only + CLAHE + degradation training", "Proposed: CLAHE + XoFTR + supervised",
                       "Val smoke 0.8 Active recall", "Test smoke 0.8 recall in thermal view",
                       "Test thermal shifted 20 px recall", "Test thermal missing recall", "Robustness (mean smoke",
                       "Smoke-map IoU", "Real smoky frames recall", "Δ val smoke-0.8 recall vs RGB reference"):
            assert needle in table, needle
        a2 = read_json(root / "studies" / "canopy" / "studies_state.json")["studies"]["A2"]
        assert a2["done"] and [r["name"] for r in a2["runs"]] == ["rgb_ref", "proposed"]
        assert a2["alignment"] == {"method": "xoftr_pooled", "clahe": False}
        for r in a2["runs"]:
            run = root / r["run_names"][0]
            cfg = read_json(run / "config.json")
            assert cfg["data"]["rgb_clahe"] is True and cfg["training"]["smoke_label_policy"] == "footprint"
            assert cfg["registration"] == {**cfg["registration"], "method": "xoftr_pooled", "clahe": False,
                                           "trust": "verified"}
            assert cfg["evaluation"]["calibration_objective"] == "recall_at_precision"
            for label in ("val_smoke_0.8", "test_smoke_0.4", "test_smoke_1", "test_dark_smoke_0.8", "test_dark_0.6",
                          "test_thermal_shift_20", "test_thermal_off_1", "test_thermal_degrade_0.5",
                          "test_smoke_tdeg_0.8", "test_realsmoke"):
                assert (run / "evaluation" / label / "metrics.json").exists(), label
            assert r["test_realsmoke"] is not None and r["robustness"]["active_recall"] is not None
            metrics = read_json(run / "evaluation" / "test_smoke_0.8" / "metrics.json")
            assert "outside_reference_footprint" in metrics and "operating_point" in metrics
        proposed = root / a2["runs"][1]["run_names"][0]
        assert read_json(proposed / "config.json")["model"]["name"] == "cmx_vis"
        proposed_cfg = read_json(proposed / "config.json")
        assert proposed_cfg["training"]["visibility_weight"] == 1.0 and proposed_cfg["training"]["visibility_dice"] == 1.0
        assert proposed_cfg["model"]["visibility_head"] == "context"
        assert proposed_cfg["training"]["smoke_kinds"] == ["plume", "veil", "billow"]
        # F0/F4 visibility-head check on the trained proposed model
        import sys
        sys.path.insert(0, str(PROJECT / "ablations" / "A2_smoke_aware_fusion"))
        from diagnose_visibility import diagnose
        result, lines = diagnose(proposed, images=1, device=torch.device("cpu"))
        assert set(result["conditions"]) == {"none", "train_plume", "train_veil", "train_billow", "test_0.5",
                                             "test_0.8", "haze_cue_only_test_0.8"}
        conditions = result["conditions"]
        assert conditions["none"]["true_mean"] == 0 and conditions["test_0.8"]["true_mean"] > conditions["test_0.5"]["true_mean"]
        assert isinstance(result["pass"], bool) and any("haze cue only" in line for line in lines)
        # a head that predicts dense smoke everywhere must NOT pass, even though its IoU/MAE look fine at level 0.8
        import numpy as np
        from wildfire import inference
        monkeypatch.setattr(inference, "predict_tiled", lambda m, d, c, dev, with_opacity=False:
                            (None, np.full(d["rgb"].shape[:2], 0.6, np.float32)))
        constant, _ = diagnose(proposed, images=1, device=torch.device("cpu"))
        assert not constant["pass"] and not constant["rules"]["none: mean prediction < 0.15"]
        assert not constant["rules"]["test_0.5: inside - outside >= 0.15"]
        assert read_json(proposed / "evaluation" / "test_smoke_0.8" / "metrics.json")["visibility_estimation"] is not None
        assert read_json(root / a2["runs"][0]["run_names"][0] / "evaluation" / "test_smoke_0.8" / "metrics.json")[
            "visibility_estimation"] is None                                      # RGB model has no smoke head
        history = read_json(proposed / "history.json")
        assert history[0]["train_visibility_loss"] is not None
        assert a2["winner"] in (None, "proposed")                                # the only non-reference setting
        assert not (root / "ablation_errors.csv").exists(), (root / "ablation_errors.csv").read_text()
    finally:
        if created:
            created.unlink()


def test_flip_switch_turns_augmentation_off(tmp_path, scfg, monkeypatch):
    from wildfire.dataset import TrainingDataset
    from wildfire.registration import prepare_cache
    records = prepare_cache(scfg, make_records(tmp_path))
    cfg = copy.deepcopy(scfg)
    cfg["data"].update(fire_crop_probability=0.0)
    cfg["training"].update(rgb_corruption_probability=0.0, thermal_dropout=0.0)
    calls = []
    real_flip = __import__("numpy").flip
    monkeypatch.setattr("wildfire.dataset.np.flip", lambda *a, **k: calls.append(1) or real_flip(*a, **k))
    monkeypatch.setattr(random, "random", lambda: 0.0)   # every "maybe" fires
    cfg["data"]["flip"] = True
    TrainingDataset(records, cfg)[0]
    assert calls                                          # flips happen when switched on
    calls.clear()
    cfg["data"]["flip"] = False
    TrainingDataset(records, cfg)[0]
    assert not calls                                      # and never when switched off


def test_a1_baseline_study_end_to_end(tmp_path, scfg, monkeypatch, capsys):
    from wildfire import progress, study
    from wildfire.registration import prepare_cache
    created = fake_xoftr_checkpoint()
    try:
        records = make_records(tmp_path)
        scfg["registration"]["resize"] = 128
        write_json(Path(scfg["cache_root"]) / "manifest_canopy.json", records)
        monkeypatch.setattr(study, "prepare", lambda c: prepare_cache(c, records))
        config = tmp_path / "cfg.json"
        write_json(config, scfg)
        root = Path(scfg["output_root"])
        folder = root / "studies" / "canopy" / "A1_baseline"          # one folder per held-out site
        torch.set_num_threads(2)

        run_script("ablations/A1_baseline/run.py", "--config", str(config), "--split", "canopy", "--seeds", "1", "2")
        table = (folder / "comparison_table.md").read_text(encoding="utf-8")
        for needle in ("Baseline: RGB only (vanilla)", "Vanilla multimodal: RGB + thermal stacked", "Val Active recall",
                       "Val Active frame recall", "Val Active precision", "Test Active recall",
                       "Test Active frame recall", "Beyond seed spread?", "±", "reference (baseline)",
                       "carried forward", "XoFTR matching pairs", "Held-out (test) site: **Canopy**"):
            assert needle in table, needle
        assert (folder / "comparison_table.csv").exists() and (folder / "matching_summary.json").exists()
        assert any((root / "matching_pairs").glob("*/sample0/matches.csv"))

        state = read_json(root / "studies" / "canopy" / "studies_state.json")
        a1 = state["studies"]["A1"]
        assert state["split"] == "canopy" and a1["done"] and a1["carried_forward"] == studies.VANILLA
        assert a1["seeds"] == [1, 2] and a1["select_metric"] == "active_recall"
        assert [r["role"] for r in a1["runs"]] == ["baseline", "multimodal"]
        for r in a1["runs"]:
            assert r["ok"] and r["seeds"] == [1, 2] and len(r["run_names"]) == 2
            assert r["val"]["active_recall"] is not None and "active_frame_recall" in r["val"] and r["test"] is not None
            assert set(r["val_sd"]) == set(r["val"])
            for one in r["per_seed"]:
                run_cfg = read_json(root / one["run_name"] / "config.json")
                assert run_cfg["seed"] == one["seed"]
                assert run_cfg["training"]["class_weights"] is False and run_cfg["training"]["dice_weight"] == 0.0
                assert run_cfg["training"]["select_metric"] == "active_recall"
                history = read_json(root / one["run_name"] / "history.json")
                assert {"val_active_recall", "val_active_precision", "selection_score"} <= set(history[0])
                done = read_json(root / one["run_name"] / "train_done.json")
                assert done["selected_by"] == "active_recall" and done["best_epoch"] == 1
        assert read_json(progress.record_path(root, "study_A1_baseline", "canopy"))["status"] == "done"
        assert not (root / "ablation_errors.csv").exists(), (root / "ablation_errors.csv").read_text()

        trained = sorted(p.parent.name for p in root.glob("S_*/train_done.json"))
        assert len(trained) == 4                                       # 2 settings x 2 seeds
        run_script("ablations/A1_baseline/run.py", "--config", str(config), "--split", "canopy", "--seeds", "1", "2",
                   "--no-matching")
        assert sorted(p.parent.name for p in root.glob("S_*/train_done.json")) == trained   # nothing retrained
        assert "A1 (canopy) finished" in capsys.readouterr().out

        out = tmp_path / "export"
        run_script("ablations/A1_baseline/export_results.py", "--config", str(config), "--split", "canopy",
                   "--out", str(out))
        report = (out / "canopy" / "RESULTS.md").read_text(encoding="utf-8")
        assert "held out: Canopy" in report and "±" in report and "best validation active recall" in report
        assert (out / "canopy" / "baseline" / "seed1" / "test" / "metrics.json").exists()
        assert (out / "canopy" / "multimodal" / "seed2" / "history.csv").exists()
        assert "output_root" not in read_json(out / "canopy" / "baseline" / "seed1" / "config.json")
    finally:
        if created:
            created.unlink()


def test_palette_to_heat_orders_the_colour_ramp_and_new_keys_are_validated(scfg):
    import numpy as np
    from wildfire.dataset import palette_to_heat, thermal_representation
    ramp = np.array([[[0, 0, 255], [0, 255, 255], [0, 255, 0], [255, 255, 0], [255, 0, 0], [250, 250, 250]]], np.uint8)
    heat = palette_to_heat(ramp)[0]
    assert all(heat[i] < heat[i + 1] for i in range(len(heat) - 1))      # blue < cyan < green < yellow < red < white
    assert palette_to_heat(np.zeros((1, 1, 3), np.uint8))[0, 0] == 0      # outside the thermal view
    out = thermal_representation(ramp, "heat")
    assert out.shape == ramp.shape and (out[..., 0] == out[..., 1]).all()
    old = studies.configure(scfg, studies.VANILLA, "graminoid", 1)
    assert "thermal_gain_aug" not in old["training"]                      # no new default, run names unchanged
    with pytest.raises(ValueError):
        studies.configure(scfg, {**studies.VANILLA, "training.thermal_gain_aug": 2}, "graminoid", 1)
    studies.configure(scfg, {**studies.VANILLA, "data.thermal_repr": "heat"}, "graminoid", 1)


def test_phase2_keys_are_validated_but_leave_existing_run_names_alone(scfg):
    old = studies.configure(scfg, studies.VANILLA, "graminoid", 1)
    assert not {"rgb_dropout", "dropout_keeps_view_labels", "thermal_aux_weight", "gate_lr_mult"} & set(old["training"])
    assert not {"fusion_feedforward", "gate_opacity_term"} & set(old["model"])      # no new defaults
    vis = {**studies.VANILLA, "model.name": "cmx_vis"}
    for overrides in ({**vis, "training.rgb_dropout": 1.0}, {**vis, "training.rgb_dropout": 0.6,
                                                              "training.thermal_dropout": 0.5},
                      {**vis, "training.thermal_aux_weight": -1}, {**vis, "training.gate_lr_mult": 0},
                      {**vis, "model.fusion_feedforward": "no"},
                      {**studies.VANILLA, "model.gate_opacity_term": True}):            # needs cmx_vis
        with pytest.raises(ValueError):
            studies.configure(scfg, overrides, "graminoid", 1)
    new = studies.configure(scfg, {**vis, "model.fusion_feedforward": False}, "graminoid", 1)
    assert new["run_name"] != studies.configure(scfg, vis, "graminoid", 1)["run_name"]


def _phase2_model(scfg, **model_keys):
    from wildfire.model import WildfireCMX
    cfg = copy.deepcopy(scfg)
    cfg["model"].update(name="cmx_vis", **model_keys)
    torch.manual_seed(0)
    return WildfireCMX(normalize_config(cfg), initialize_pretrained=False).eval(), cfg


def test_no_feedforward_keeps_thermal_out_of_the_region_outside_its_view(scfg):
    rgb = torch.randn(1, 3, 128, 128)
    ir_a, ir_b = torch.randn(1, 3, 128, 128), torch.randn(1, 3, 128, 128)
    valid = torch.zeros(1, 1, 128, 128)
    valid[..., :64] = 1                                                    # thermal sees the left half only
    rel = torch.ones(1)
    far = (..., slice(96, None))                                           # well away from the view's border
    for feedforward, leaks in ((False, False), (True, True)):
        model, _ = _phase2_model(scfg, fusion_feedforward=feedforward)
        with torch.no_grad():
            a, b = model(rgb, ir_a, valid, rel), model(rgb, ir_b, valid, rel)
        assert (not torch.allclose(a[far], b[far], atol=1e-5)) == leaks
        assert not torch.allclose(a[..., :32], b[..., :32], atol=1e-5)  # inside the view thermal still matters


def test_with_every_gate_closed_the_fusion_model_is_the_rgb_model(scfg):
    from wildfire.model import WildfireCMX
    model, cfg = _phase2_model(scfg, fusion_feedforward=False, gate_opacity_term=True)
    rgb_model = WildfireCMX({**cfg, "model": {**cfg["model"], "name": "rgb"}}, False).eval()
    rgb_model.load_state_dict(model.state_dict(), strict=False)
    rgb, ir = torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        fused = model(rgb, ir, torch.zeros(1, 1, 64, 64), torch.ones(1))   # no thermal view: every gate is 0
        plain = rgb_model(rgb, ir, torch.zeros(1, 1, 64, 64), torch.ones(1))
    assert (fused - plain).abs().max() < 1e-5


def test_gate_opacity_term_starts_at_kappa_one_and_opens_the_gate_under_smoke():
    from wildfire.model import VisibilityGate
    torch.manual_seed(0)
    gate = VisibilityGate(8, opacity_term=True)
    assert abs(float(gate.kappa.detach()) - 1.0) < 1e-6
    rgb, ir, trust = torch.randn(2, 8, 4, 4), torch.randn(2, 8, 4, 4), torch.ones(2, 1, 4, 4)
    clear, smoky = gate(rgb, ir, torch.zeros(2, 1, 4, 4), trust), gate(rgb, ir, torch.ones(2, 1, 4, 4), trust)
    assert (smoky > clear).all()
    assert VisibilityGate(8).kappa is None and not hasattr(VisibilityGate(8), "rho")


def test_thermal_aux_head_and_gate_lr_group(scfg):
    from wildfire.model import WildfireCMX
    from wildfire.train import parameter_groups, thermal_aux_loss
    cfg = copy.deepcopy(scfg)
    cfg["model"].update(name="cmx_vis", gate_opacity_term=True)
    cfg["training"].update(thermal_aux_weight=0.3, gate_lr_mult=20.0)
    cfg = normalize_config(cfg)
    model = WildfireCMX(cfg, initialize_pretrained=False)
    rgb, ir, target = torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64), torch.randint(0, 5, (2, 64, 64))
    valid = torch.ones(2, 1, 64, 64)
    _, aux = model(rgb, ir, valid, torch.ones(2), return_aux=True)
    assert aux["thermal_logits"].shape == (2, 5, 16, 16)
    loss = thermal_aux_loss(aux, target, valid, None, 0.0)
    loss.backward()
    assert model.thermal_aux.out.weight.grad is not None
    assert float(thermal_aux_loss(aux, target, torch.zeros_like(valid), None, 0.0)) == 0.0   # no view: no loss
    groups = parameter_groups(model, cfg["training"])
    assert len(groups) == 2 and len(groups[1]["params"]) == 4
    assert groups[1]["lr"] == cfg["training"]["learning_rate"] * 20 and groups[1]["weight_decay"] == 0.0
    plain = WildfireCMX(normalize_config({**scfg, "model": {**scfg["model"], "name": "cmx_vis"}}), False)
    assert plain._modules.get("thermal_aux") is None
    assert thermal_aux_loss(plain(rgb, ir, valid, torch.ones(2), return_aux=True)[1], target, valid, None, 0) is None


def test_rgb_dropout_hides_rgb_and_dropped_thermal_keeps_view_labels(tmp_path, scfg, monkeypatch):
    import numpy as np
    from wildfire import dataset
    from wildfire.registration import prepare_cache
    records = prepare_cache(scfg, make_records(tmp_path))
    cfg = copy.deepcopy(scfg)
    cfg["data"].update(fire_crop_probability=0.0, flip=False)
    cfg["training"].update(rgb_corruption_probability=0.0, thermal_dropout=0.0, smoke_probability=0.0,
                           rgb_dropout=0.9)
    random.seed(1)
    dropped = [s for s in (dataset.TrainingDataset(records, cfg)[0] for _ in range(12)) if (s["smoke"] == 1).all()]
    assert dropped
    s = dropped[0]
    assert float(s["rgb"].flatten(1).std(1).max()) < 1e-6                 # RGB fully hidden (uniform per channel)
    seen = s["valid"][0] > 0
    assert seen.any() and torch.equal(s["target"] == 255, ~seen)           # labels only inside the thermal view
    assert (s["smoke_mask"] > 0).all()                                    # visibility head told: opacity 1
    # thermal dropped under dense smoke: labels in the (former) view kept only with dropout_keeps_view_labels
    cfg["training"].update(rgb_dropout=0.0, thermal_dropout=1.0, smoke_probability=1.0, smoke_severity=[0.9, 0.9],
                           smoke_label_policy="footprint")
    dense = np.full((64, 64), 0.9, np.float32)
    monkeypatch.setattr(dataset, "synthetic_plume", lambda image, s: (image, dense))
    cfg["training"].pop("rgb_dropout")
    assert (dataset.TrainingDataset(records, cfg)[0]["target"] == 255).all()
    cfg["training"]["dropout_keeps_view_labels"] = True
    kept = dataset.TrainingDataset(records, cfg)[0]
    assert (kept["valid"] == 0).all() and (kept["target"] != 255).float().mean() > 0.8


# ----------------------------------------------------------------------------- A5: Warm diversity
def test_a5_keys_are_validated_but_leave_existing_run_names_alone(scfg):
    old = studies.configure(scfg, studies.VANILLA, "graminoid", 1)
    assert "warm_crop_probability" not in old["data"] and "appearance_aug" not in old["training"]
    for overrides in ({"data.warm_crop_probability": 1.5}, {"training.appearance_aug": -1}):
        with pytest.raises(ValueError):
            studies.configure(scfg, {**studies.VANILLA, **overrides}, "graminoid", 1)
    new = studies.configure(scfg, {**studies.VANILLA, "data.warm_crop_probability": 0.35}, "graminoid", 1)
    assert new["run_name"] != old["run_name"]


def test_warm_crops_contain_warm_and_are_balanced_over_clips(tmp_path, scfg):
    import numpy as np
    from wildfire import dataset
    size, records = scfg["data"]["crop_size"], []
    side = size * 4
    for clip, frames, warm in (("many", 16, True), ("few", 1, True), ("none", 8, False)):
        for i in range(frames):
            label = np.full((side, side), 3, np.uint8)
            if warm:
                label[-side // 6:, -side // 6:] = dataset.WARM
            path = tmp_path / f"{clip}{i}.npz"
            np.savez(path, rgb=np.full((side, side, 3), 90, np.uint8), ir=np.zeros((side, side, 3), np.uint8),
                     valid=np.ones((side, side), np.uint8), label=label, reliability=np.float32(1))
            records.append({"id": path.stem, "clip": clip, "split": "train", "cache": str(path)})
    cfg = copy.deepcopy(scfg)
    cfg["data"].update(warm_crop_probability=1.0, fire_crop_probability=0.0)
    data = dataset.TrainingDataset(records, cfg)
    assert data.warm_clips == ["few", "many"] and data.warm_weights == [1.0, 4.0]      # sqrt weights, no Warm-free clip
    random.seed(0)
    assert all((data[i % len(records)]["target"] == dataset.WARM).any() for i in range(30))
    cfg["data"]["warm_crop_probability"] = 0.0
    assert dataset.TrainingDataset(records, cfg).warm == {}


def test_appearance_change_varies_the_picture_but_keeps_its_structure():
    import numpy as np
    from wildfire.dataset import vary_appearance
    ramp = np.repeat(np.linspace(60, 180, 64).astype(np.uint8)[None, :, None], 64, 0).repeat(3, 2)
    random.seed(1)
    a, b = vary_appearance(ramp), vary_appearance(ramp)
    assert a.dtype == np.uint8 and a.shape == ramp.shape and not np.array_equal(a, b)
    assert (np.diff(a.astype(int).mean(2), axis=1) >= 0).all()                     # brighter stays brighter


def test_warm_and_burning_scores():
    from wildfire.metrics import summarize
    import numpy as np
    cm = np.diag([10, 10, 5, 50, 5]).astype(np.int64)
    cm[0, 1], cm[1, 3], cm[2, 3] = 5, 5, 5          # Active called Smoldering still counts as burning
    out = studies.warm_and_burning(summarize(cm))
    assert out["warm_recall"] == 0.5 and out["burning_recall"] == pytest.approx(25 / 30)
    assert out["burning_IoU"] == pytest.approx(25 / 30)
