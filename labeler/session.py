"""The labelling session behind the Label tab of labeler/app.py (no Streamlit code here): label specs for the page,
records from save events, the proposal cache with prefetching, and the labelling queue."""
import hashlib
import threading
import traceback
from collections import Counter, defaultdict

from fincf.spans import clean_spans, propose

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#00a3b4"]


def label_spec(cfg):
    """Labels for the labelling page: name, shortcut key (config `key`, default 1-9 in config order), colour, role,
    prompt and guideline `hint`."""
    return [dict(name=name, key=str(v.get("key", n + 1 if n < 9 else "")), color=v.get("color", PALETTE[n % len(PALETTE)]),
                 role=v.get("role"), prompt=v.get("prompt", ""), hint=v.get("hint", ""))
            for n, (name, v) in enumerate(cfg["labels"].items())]


def make_record(cfg, article, event, user):
    """A labels.jsonl record from a save event of the labelling page. Spans are re-validated against the article
    text (`clean_spans` raises ValueError); the proposals shown are kept, so their quality can be measured."""
    if not user:
        raise ValueError("annotator name missing")
    return dict(id=article["id"], permid=article.get("permid", ""), text=article["text"],
                spans=clean_spans(article["text"], event.get("spans", []), cfg["labels"]), user=user,
                proposals_shown=event.get("start_from") == "proposals", start_from=event.get("start_from", "blank"),
                proposals=event.get("proposals", []), seconds=round(float(event.get("seconds", 0)), 1),
                flag=bool(event.get("flag")), note=str(event.get("note", ""))[:2000])


class ProposalCache:
    """Proposals per document id, computed once and in batches, with the next documents prefetched in a background
    thread while the annotator works. One computation at a time (GLiNER and spaCy are not thread-safe). A failing
    proposer (e.g. a model that is not installed) yields no proposals plus an error message, never a crash."""

    def __init__(self, cfg):
        self.cfg, self.lock, self.spans, self.errors = cfg, threading.Lock(), {}, {}

    def get(self, texts, lex):
        """texts: {id: text} -> {id: spans}."""
        with self.lock:
            key = lambda i: (i, len(lex)) if "lexicon" in self.cfg["ner"]["layers"] else i  # lexicon grows with saves
            todo = [i for i in texts if key(i) not in self.spans]
            if todo:
                try:
                    for i, sp in zip(todo, propose([texts[i] for i in todo], self.cfg, lex)):
                        self.spans[key(i)] = sp
                except Exception as e:
                    traceback.print_exc()
                    for i in todo:
                        self.spans[key(i)], self.errors[i] = [], f"{type(e).__name__}: {e}"
            return {i: self.spans[key(i)] for i in texts}

    def prefetch(self, texts, lex):
        if texts:
            threading.Thread(target=self.get, args=(texts, lex), daemon=True).start()


def queue(articles, labelled, cap, seed):
    """Labelling order that spreads effort across firms: round-robin over permids in random order, at most `cap`
    validated documents per permid. Documents without a permid form their own group."""
    group = lambda r: r.get("permid") or r["id"]
    done = Counter(group(r) for r in labelled.values())
    todo = articles[~articles.id.isin(labelled)].sample(frac=1, random_state=seed)
    groups = defaultdict(list)
    for r in todo.to_dict("records"):
        groups[group(r)].append(r["id"])
    order = []
    while any(groups.values()):
        for g in list(groups):
            if groups[g] and done[g] < cap:
                order.append(groups[g].pop(0))
                done[g] += 1
            else:
                groups.pop(g)
    return order


def queue_for(articles, cfg, user, records):
    """The labelling order for one annotator. With `sampling.overlap` = q > 0, a fixed share q of the documents
    validated by others (chosen by a hash of the id, so independent of who labels first) is served to every other
    annotator before new documents, for inter-annotator agreement (`agreement`)."""
    labelled = {r["id"]: r for r in records}
    s = cfg["sampling"]
    order = queue(articles, labelled, s["per_permid_cap"], s["seed"])
    q = s.get("overlap", 0)
    if q and user:
        mine = {r["id"] for r in records if r.get("user") == user}
        u01 = lambda i: int(hashlib.sha1(f"{s['seed']}:{i}".encode()).hexdigest()[:8], 16) / 16 ** 8
        order = [i for i in sorted(labelled) if i not in mine and u01(i) < q] + order
    return order
