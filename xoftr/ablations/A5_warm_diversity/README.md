# A5: more diverse Warm (burned ground) samples

**Question.** On the unseen site most burned ground is labelled Background. Do more varied Warm training samples fix this
without losing Active fire?

**Why.** Two Canopy clips (Canopy-09 and Canopy-10) hold about 64% of all Warm training pixels, and Warm is 12% of the
training pixels but 34% of the test pixels.

**Change.** On top of the two plain A1 models:

| Setting | Value | Effect |
|---|---|---|
| `data.warm_crop_probability` | 0.5 | half of the crops are centred on Warm, from clips drawn by sqrt(number of Warm frames) |
| `training.appearance_aug` | 0.8 | random colour, brightness, contrast, saturation and gamma of the RGB crop |
| `data.scale_range` | 0.6-1.4 | A2's altitude augmentation |
| `data.thermal_repr` + `training.thermal_gain_aug` | heat, 0.5 | only in "varied heat": relative heat with a random gain and offset |

The number of crops per epoch is unchanged. Both new keys are off when absent, so earlier runs and run names do not change.

**Not used: HotSight's generated labels.** On 100 Canopy training frames that also have human labels, only 44% of the pixels
they call Warm are Warm.

**How to read it.** Validation holds almost no Warm (1.4% of pixels), so it only checks that Active recall does not fall by
more than 0.03. The Warm gain is read on the test site, so confirm it in the other direction (`--split canopy`) and with
several seeds before claiming it.

```bash
python ablations/A5_warm_diversity/run.py --seeds 42 43 44
```
