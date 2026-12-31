"""Held-out lineage: datasets whose images (or derivatives) must never be trained on.

The evaluation protocol is cross-dataset: MMAD draws its images from MVTec AD,
VisA, MVTec LOCO AD and GoodsAD, and the segmentation benchmarks are MVTec AD
and VisA. Anything built on top of these is excluded as well. Besides the
name-level rule, `tools/dedup_against_heldout.py` checks every training image
against the held-out pool with perceptual hashes and DINO near-duplicate search,
because third-party datasets sometimes repackage these images without saying so.
"""

HELDOUT_DATASETS: frozenset[str] = frozenset({
    "mvtec_ad",
    "visa",
    "mvtec_loco_ad",
    "goodsad",
    "mmad",
})

# Known derivatives that embed held-out images. Extend when a new one is found.
HELDOUT_DERIVATIVES: frozenset[str] = frozenset({
    "anomaly56k_old",          # our AAAI data: synthesized from MVTec/VisA/MPDD test defects
    "defect_spectrum_mvtec",
    "defect_spectrum_visa",
    "ds_mvtec",
    "imdd_mvtec_subset",
})


def is_heldout(lineage: list[str] | tuple[str, ...]) -> bool:
    """A record is held out if any upstream dataset in its lineage is held out."""
    names = {name.lower() for name in lineage}
    return bool(names & (HELDOUT_DATASETS | HELDOUT_DERIVATIVES))
