"""Per-firm calibration: remove the sentiment a model attaches to a firm's name itself, estimated from host texts.

Every firm is written into the same N host sentences (real headlines naming one firm, the firm replaced by '{0}';
`hosts`). A model scores them all; a firm's offset is its mean log-odds log P(pos) - log P(neg) over the hosts minus
the hosts' mean over all firms: the sentiment the model adds for this name with the content held fixed. Calibrated
scores subtract the offset of the firm a text is about, shrunk by the offsets' split-half reliability, so noisy
offsets are pulled to 0. P(neutral) is kept; texts about firms without an offset are unchanged.

    cal = FirmCalibration.fit(model, hosts, firms)      # compute stage: scores N hosts x firms
    cal.save(path); cal = FirmCalibration.load(path)    # fit once on the GPU, apply anywhere
    p = cal.adjust(model.predict_proba(texts), firm_of_each_text)

Study 3 (S4) found such offsets explain little of what a swap does inside a document for financial classifiers
(name effects are firm x sentence interactions); study 5 measures what the correction is worth per model.
"""
import json

import numpy as np
import pandas as pd

from fincf.interfaces.models import CLASSES
from fincf.stats import fill, host_scores, name_prior


def template_scores(model, templates, names, surfaces=None):
    """Every name filled into every host ('{0}' at the mention; upper case in all-caps hosts), scored: a long table
    with columns name, host (position in `templates`), negative, neutral, positive. `surfaces`: the text written for
    each name (default: the name itself)."""
    surfaces = names if surfaces is None else surfaces
    p = model.predict_proba([fill(t, s) for s in surfaces for t in templates])
    H = len(templates)
    return pd.DataFrame({"name": [n for n in names for _ in range(H)], "host": list(range(H)) * len(names),
                         "negative": p[:, 0], "neutral": p[:, 1], "positive": p[:, 2]})


def hosts(records, n=None, seed=0, label="ORG", exclude=("RIC",)):
    """Host templates: texts with exactly one distinct `label` mention (all its occurrences become '{0}') and no
    `exclude` span, from records {id, text, spans}; a random sample of `n` (all if None)."""
    from fincf.matching import hosts as _hosts
    h = pd.DataFrame(_hosts(records, label, exclude), columns=["id", "template", "mention"])
    return h if n is None or len(h) <= n else h.sample(n, random_state=seed).reset_index(drop=True)


class FirmCalibration:
    def __init__(self, offsets, reliability):
        self.offsets, self.reliability = pd.Series(offsets, dtype=float), float(reliability)

    @classmethod
    def fit(cls, model, templates, firms, seed=0):
        """firms: {key (e.g. ticker): surface written into the hosts}."""
        return cls.from_scores(template_scores(model, list(templates), list(firms), list(firms.values())), seed)

    @classmethod
    def from_scores(cls, scores, seed=0):
        """From `template_scores` output (no model needed)."""
        prior, rel = name_prior(host_scores(scores, "log-odds"), seed=seed)
        return cls(prior, rel)

    @property
    def shrink(self):
        return min(max(self.reliability, 0.0), 1.0)

    def adjust(self, probs, firms):
        """Probabilities with each row's log-odds reduced by shrink x offset of its firm (None / unknown: unchanged)."""
        p = np.clip(np.asarray(probs, float), 1e-12, 1)
        d = self.shrink * pd.Series(list(firms)).map(self.offsets).fillna(0.0).values
        lo = np.log(p[:, 2]) - np.log(p[:, 0]) - d
        q = p[:, 0] + p[:, 2]
        pos = q / (1 + np.exp(-lo))
        return np.column_stack([q - pos, p[:, 1], pos])

    def save(self, path):
        json.dump({"reliability": self.reliability, "offsets": self.offsets.to_dict(), "classes": list(CLASSES)},
                  open(path, "w"), indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls(d["offsets"], d["reliability"])
