import numpy as np
from iadu.eval import seg_metrics as sm


def test_perfect_and_random():
    rng = np.random.default_rng(0)
    masks = np.zeros((6, 32, 32), bool)
    masks[1, 5:10, 5:10] = True
    masks[2, 20:28, 3:6] = True
    labels = masks.reshape(6, -1).any(1)
    perfect = masks.astype(float) + 0.01 * rng.random(masks.shape)
    out = sm.category_metrics(labels, masks, perfect)
    assert out["pixel_auroc"] > 0.999 and out["pixel_ap"] > 0.99 and out["aupro30"] > 0.98
    assert out["image_auroc"] == 1.0
    noise = rng.random(masks.shape)
    out = sm.category_metrics(labels, masks, noise)
    assert 0.35 < out["pixel_auroc"] < 0.65 and out["aupro30"] < 0.3
