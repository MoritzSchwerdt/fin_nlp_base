"""Event timing, event windows and stale news.

event_days  the trading day whose close is the first after the article: an article before 16:00 US-Eastern on a
            trading day belongs to that day (day 0); a later one, or one on a weekend or holiday, to the next trading
            day. Day 0's return contains the reaction; the first return a trader can earn after reading the article by
            day 0's close is day +1's.
windows     the cumulative (summed) return of the article's firm over event windows [a, b] in trading days relative
            to day 0; NaN unless the firm has a return on every day of the window.
stale       per firm, the highest cosine similarity of an article with the firm's articles of the previous `days`
            days (embeddings of the texts); an article above `threshold` repeats earlier news (a filter for the
            portfolio sorts).
"""
import numpy as np
import pandas as pd

CLOSE = 16 * 60   # minutes after midnight, US-Eastern


def event_days(timestamps, calendar):
    """Positions of day 0 in `calendar` (sorted trading days) for UTC timestamps; len(calendar) if after its end."""
    ts = pd.to_datetime(pd.Series(np.asarray(timestamps)), utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    day = ts.dt.normalize().values.astype("datetime64[ns]")
    cal = np.asarray(calendar, dtype="datetime64[ns]")
    i = np.searchsorted(cal, day, side="left")
    trading = (i < len(cal)) & (cal[np.minimum(i, len(cal) - 1)] == day)
    late = (ts.dt.hour * 60 + ts.dt.minute).values >= CLOSE
    return i + (trading & late)


def windows(R, firms, pos, spans):
    """R: wide returns (trading days x firms); firms: the firm of each event; pos: day-0 positions in R's index
    (event_days); spans: {name: (a, b)} -> DataFrame of the summed returns over each window [a, b]."""
    X = R.to_numpy(np.float64)
    T = len(X)
    C = np.vstack([np.zeros((1, X.shape[1])), np.nancumsum(X, 0)])
    N = np.vstack([np.zeros((1, X.shape[1]), int), np.cumsum(np.isnan(X), 0)])
    col, pos = R.columns.get_indexer(pd.Index(np.asarray(firms, str))), np.asarray(pos)
    out = {}
    for name, (a, b) in spans.items():
        lo, hi = pos + a, pos + b + 1
        ok = (col >= 0) & (lo >= 0) & (hi <= T)
        v = np.full(len(pos), np.nan)
        c, lo_, hi_ = col[ok], lo[ok], hi[ok]
        v[ok] = np.where(N[hi_, c] - N[lo_, c] == 0, C[hi_, c] - C[lo_, c], np.nan)
        out[name] = v
    return pd.DataFrame(out)


def stale(firms, times, E, days=14, block=1024):
    """Per row: the highest cosine similarity of its embedding (rows of E, unit length) with the rows of the same
    firm in the `days` days before it (ties in time: rows listed earlier count as before), and how many such rows
    there are. NaN where there are none."""
    firms, t = np.asarray(firms, str), pd.to_datetime(pd.Series(np.asarray(times)), utc=True).values.astype("int64")
    best, count = np.full(len(firms), np.nan), np.zeros(len(firms), int)
    order = np.lexsort((np.arange(len(t)), t, firms))
    _, starts = np.unique(firms[order], return_index=True)
    for a, b in zip(starts, list(starts[1:]) + [len(order)]):
        idx = order[a:b]
        tt = t[idx]
        lo = np.searchsorted(tt, tt - days * 86_400 * 10**9, side="left")
        count[idx] = np.arange(len(idx)) - lo
        for s in range(0, len(idx), block):
            e = min(s + block, len(idx))
            if count[idx[s:e]].max() == 0:
                continue
            l0 = lo[s:e].min()
            S = E[idx[s:e]].astype(np.float32) @ E[idx[l0:e]].astype(np.float32).T
            j, i = np.arange(l0, e)[None, :], np.arange(s, e)[:, None]
            S[(j < lo[s:e, None]) | (j >= i)] = -np.inf
            m = S.max(1)
            best[idx[s:e]] = np.where(np.isfinite(m), m, np.nan)
    return best, count
