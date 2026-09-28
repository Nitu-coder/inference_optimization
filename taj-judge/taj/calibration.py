"""Tier-1 calibration per criterion category (plan Section 3.3)."""
import numpy as np
from sklearn.isotonic import IsotonicRegression


class CategoryCalibrator:
    """Isotonic map p_yes -> P(tier2 says yes), one curve per category.

    Categories with too few labels (or before the first fit) pass through
    unchanged. Output is clipped away from 0/1 so uncertainty stays > 0.
    """

    def __init__(self, min_labels=200, clip=1e-3):
        self.min_labels = min_labels
        self.clip = clip
        self.models = {}

    def fit(self, p, y, cat):
        p, y, cat = np.asarray(p), np.asarray(y), np.asarray(cat)
        self.models = {}
        for c in np.unique(cat):
            m = cat == c
            if m.sum() < self.min_labels or len(np.unique(y[m])) < 2:
                continue
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(p[m], y[m])
            self.models[c] = iso
        return self

    def transform(self, p, cat):
        p, cat = np.asarray(p, dtype=float), np.asarray(cat)
        out = p.copy()
        for c, iso in self.models.items():
            m = cat == c
            if m.any():
                out[m] = iso.predict(p[m])
        return np.clip(out, self.clip, 1 - self.clip)
