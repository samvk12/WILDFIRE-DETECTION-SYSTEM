"""A5 settings: more diverse Warm (burned ground) training samples, on top of A1's two plain models.

Why: on the unseen site most burned ground is labelled Background. Two of the Canopy clips (Canopy-09 and Canopy-10)
hold about 64% of all Warm training pixels, so the models see little variety of burned ground.
HotSight's generated labels are NOT used: on 100 Canopy training frames that also have human labels, only 44% of the
pixels they call Warm are Warm.
Changing a value here changes the run name (a digest of the settings), so finished runs are never mixed with new ones.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wildfire import studies

WARM = {"data.warm_crop_probability": 0.5,      # crops centred on Warm, balanced over the clips that have it
        "training.appearance_aug": 0.8,         # random colour, brightness, contrast, saturation, gamma of the RGB
        "data.scale_range": [0.6, 1.4]}         # A2's altitude augmentation (Canopy flown at 30-35 m, Graminoid 61 m)
# Relative heat instead of palette colours, with a random gain/offset: ordinary ground is drawn in "hotter" colours on
# the test site, because the camera rescales its colours.
THERMAL = {"data.thermal_repr": "heat", "training.thermal_gain_aug": 0.5}

# (name, name of its reference, label, overrides)
SETTINGS = [
    ("rgb", None, "A1 RGB only", studies.BASELINE_RGB),
    ("rgb_warm", "rgb", "RGB only + Warm diversity", {**studies.BASELINE_RGB, **WARM}),
    ("early", None, "A1 RGB + thermal", studies.VANILLA),
    ("early_warm", "early", "RGB + thermal + Warm diversity", {**studies.VANILLA, **WARM}),
    ("early_warm_heat", "early", "RGB + thermal + Warm diversity + varied heat", {**studies.VANILLA, **WARM, **THERMAL}),
]
ACTIVE_LOSS_ALLOWED = 0.03      # validation Active recall may not fall by more than this
