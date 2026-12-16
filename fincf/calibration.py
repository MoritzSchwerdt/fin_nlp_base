"""Per-firm calibration (treatment `cal`; notebooks/05_calibration): the sentiment a model attaches to a firm's name
itself, measured once on a batch of host articles and then taken out of the model's scores of the firm's articles. The
per-article counterfactuals cost k texts per article; this costs a fixed batch, however many articles are scored.

  hosts        `calibration.hosts` random articles of the sample that tag one firm and name it
  texts        every firm of the sample written into `per_firm` of the hosts (a random subset, fixed per firm): the host
               firm's mentions of `labels` -> the firm's, the same swap as a counterfactual (counterfactuals.swap); a
               firm qualifies for a host as a neighbour does (a name, a RIC where the host names its RIC, not named in
               the host already)
  offsets      log-odds y = log P(positive) - log P(negative) of each text; y = a_host + b_firm + e on this incomplete
               design (alternating means), b centred on the mean firm: what the model adds for the name with the content
               held fixed by the host effects
  shrinkage    empirical Bayes per firm: b x var(b) / (var(b) + var(e) / n_firm), so firms with few or noisy texts are
               pulled to 0; the split-half reliability (each firm's hosts split in two, b fitted on each half,
               correlated, Spearman-Brown) is the check that the offsets measure something
  cal          the original's log-odds minus its firm's shrunk offset, P(neutral) kept; firms without one unchanged

No return enters: the offsets are fitted on model scores only. The earlier open-data studies (commit a9bfb09, study 3)
found such offsets small for financial classifiers; this measures them on MRN and what removing them is worth.
"""
import zlib

import numpy as np
import pandas as pd

from fincf import counterfactuals as C


def texts(H, firms, E, labels, per_firm, seed=0):
    """H: hosts with columns article_id, firm (its entity-list key), text, focal (its focal spans,
    Entities.focal); firms: {firm id: entity-list key}. Yields dicts article_id, host_firm, firm, j (the firm's j-th
    host, in its random order), text, n_edits."""
    hosts = list(H[["article_id", "firm", "text", "focal"]].itertuples(index=False))
    need_ric = [any(s["label"] == "RIC" for s in h.focal if s["label"] in labels) for h in hosts]
    for f, fk in firms.items():
        j = 0
        for i in np.random.default_rng([seed, zlib.crc32(str(f).encode())]).permutation(len(hosts)):
            if j == per_firm:
                break
            h = hosts[i]
            if h.firm == fk or not E.qualifies(fk, h.text, {h.firm}, need_ric[i]):
                continue
            t, e = C.swap(h.text, h.focal, h.firm, fk, E, labels, h.article_id)
            if e:
                j += 1
                yield dict(article_id=h.article_id, host_firm=h.firm, firm=f, j=j, text=t, n_edits=len(e))


def logodds(P, eps=1e-6):
    P = np.clip(np.asarray(P, float), eps, 1)
    return np.log(P[:, 2]) - np.log(P[:, 0])


def two_way(y, host, firm, iters=500, tol=1e-10):
    """y = a_host + b_firm + e by alternating means (an incomplete design): (a, b) as Series, b centred on its mean."""
    y = np.asarray(y, float)
    h, hosts = pd.factorize(pd.Series(np.asarray(host)))
    f, firms = pd.factorize(pd.Series(np.asarray(firm)))
    nh, nf = np.bincount(h, minlength=len(hosts)), np.bincount(f, minlength=len(firms))
    a, b = np.zeros(len(hosts)), np.zeros(len(firms))
    for _ in range(iters):
        b_new = np.bincount(f, y - a[h], len(firms)) / nf
        a = np.bincount(h, y - b_new[f], len(hosts)) / nh
        moved, b = np.abs(b_new - b).max(), b_new
        if moved < tol:
            break
    m = b.mean()
    return pd.Series(a + m, index=hosts), pd.Series(b - m, index=firms)


def split_half(y, host, firm, seed=0):
    """Spearman-Brown reliability of the firm effects: each firm's texts split at random in two halves, b fitted on
    each half, correlated over the firms with at least two texts in each."""
    d = pd.DataFrame({"y": np.asarray(y, float), "host": np.asarray(host), "firm": np.asarray(firm)})
    rng = np.random.default_rng(seed)
    d["half"] = d.groupby("firm").y.transform(lambda s: rng.permutation(len(s)) % 2)
    n = d.groupby(["firm", "half"]).size().unstack(fill_value=0)
    ok = n.index[(n >= 2).all(1)]
    if len(ok) < 5:
        return np.nan
    b = [two_way(g.y, g.host, g.firm)[1].reindex(ok) for _, g in d[d.firm.isin(ok)].groupby("half")]
    r = np.corrcoef(b[0], b[1])[0, 1]
    return float(2 * r / (1 + r)) if r > -1 else np.nan


class Calibration:
    """Offsets per firm (log-odds; raw and shrunk), the hosts behind each, the residual variance, the reliability;
    `data`: the texts' host, firm, j and log-odds it was fitted on."""

    def __init__(self, offsets, shrunk, n, resid_var, reliability):
        self.offsets, self.shrunk, self.n = offsets, shrunk, n
        self.resid_var, self.reliability = float(resid_var), float(reliability)

    @classmethod
    def fit(cls, T, P, per_firm=None, seed=0):
        """T: the calibration texts (article_id = host, firm, j); P: their class probabilities, row by row.
        `per_firm`: only each firm's first per_firm hosts (how large a batch is needed)."""
        y = logodds(P)
        keep = np.isfinite(y) & ((T.j.values <= per_firm) if per_firm else True)
        T, y = T[keep], y[keep]
        a, b = two_way(y, T.article_id, T.firm)
        resid = y - a.reindex(T.article_id).values - b.reindex(T.firm).values
        n = T.groupby("firm").size().reindex(b.index)
        dof = max(len(y) - len(a) - len(b) + 1, 1)
        s2 = float((resid ** 2).sum() / dof)
        tau2 = max(float(b.var()) - float((s2 / n).mean()), 0.0)   # variance of the true offsets
        lam = tau2 / (tau2 + s2 / n) if tau2 > 0 else 0 * n
        c = cls(b, b * lam, n, s2, split_half(y, T.article_id, T.firm, seed))
        c.data = pd.DataFrame({"host": T.article_id.values, "firm": T.firm.values, "j": T.j.values, "y": y})
        return c

    def offset(self, firms):
        """The shrunk offset of each firm (0 for firms without one)."""
        return pd.Series(np.asarray(firms)).map(self.shrunk).fillna(0.0).to_numpy(float)

    def adjust(self, probs, firms):
        """Class probabilities with each row's log-odds of positive vs negative reduced by its firm's shrunk offset;
        P(neutral) unchanged."""
        p = np.clip(np.asarray(probs, float), 1e-12, 1)
        q = p[:, 0] + p[:, 2]
        pos = q / (1 + np.exp(-(np.log(p[:, 2]) - np.log(p[:, 0]) - self.offset(firms))))
        return np.column_stack([q - pos, p[:, 1], pos])

    def summary(self):
        lam = (self.shrunk / self.offsets).where(self.offsets != 0)
        return dict(firms=len(self.offsets), hosts_per_firm=float(self.n.median()), sd_offset=float(self.offsets.std()),
                    sd_shrunk=float(self.shrunk.std()), resid_sd=self.resid_var ** 0.5, shrink=float(lam.median()),
                    reliability=self.reliability)
