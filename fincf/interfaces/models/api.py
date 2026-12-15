"""API models (black box): Claude through the Anthropic API, or answers recorded in a Claude Code session."""
import hashlib
import json
import time

import numpy as np

from fincf.interfaces.models.base import (_NOT_OUTPUT, CLASSES, PROMPT_PROBS, MissingPredictions, SentimentModel, _key,
                                          kind)


@kind("anthropic")
class AnthropicLM(SentimentModel):
    """Claude, one request per text (several texts in one prompt would let an original and its counterfactuals be
    compared side by side), user turn PROMPT_PROBS, structured output {negative, neutral, positive} in percent,
    normalised to sum to 1; thinking off, effort low. protocol 'api': the Message Batches API (50 % price;
    credentials from ANTHROPIC_API_KEY or an `ant auth login` profile); 'session': answers recorded in a Claude Code
    session, read from the committed store; unrecorded texts raise MissingPredictions (and are written to
    <store>.pending.jsonl). The store is kept in `paths.recorded` (not the cache): its answers cannot be recomputed
    without the API."""
    SCHEMA = {"type": "object", "properties": {c: {"type": "integer"} for c in CLASSES},
              "required": list(CLASSES), "additionalProperties": False}

    def fingerprint(self):
        """Model, protocol and prompt only: CACHE_VERSION tracks the open-weight code and must not orphan answers
        that cannot be recomputed."""
        out = {k: v for k, v in self.spec.items() if k not in _NOT_OUTPUT}
        return hashlib.sha1(json.dumps([out, self.spec.get("prompt", PROMPT_PROBS)], sort_keys=True).encode()).hexdigest()[:10]

    def _store_path(self):
        return self.cfg["paths"]["recorded"] / f"{self.name.replace('/', '__')}__{self.spec.get('protocol', 'api')}__{self.fingerprint()}.jsonl"

    def batch_size(self):
        return self.spec.get("batch_size", 10_000)

    def available(self, texts):
        return self.spec.get("protocol", "api") == "api" or all(_key(t) in self.store.rows for t in texts)

    def request(self, text):
        return dict(model=self.spec["model"], max_tokens=self.spec.get("max_tokens", 256),
                    thinking={"type": "disabled"},
                    output_config={"effort": self.spec.get("effort", "low"), "format": {"type": "json_schema", "schema": self.SCHEMA}},
                    messages=[{"role": "user", "content": self.spec.get("prompt", PROMPT_PROBS).format(text)}])

    @staticmethod
    def parse(answer):
        """'{"negative": 10, "neutral": 20, "positive": 70}' -> normalised (3,) probabilities (NaN if unusable)."""
        try:
            d = json.loads(answer)
            p = np.clip(np.array([float(d[c]) for c in CLASSES]), 0, None)
        except (ValueError, KeyError, TypeError):
            return np.full(3, np.nan)
        return p / p.sum() if p.sum() > 0 else np.full(3, np.nan)

    def record(self, texts, answers, source):
        """Store answers (JSON strings as returned by the model) for `texts`, with their provenance."""
        rows = []
        for t, a in zip(texts, answers):
            p = self.parse(a)
            if np.isfinite(p).all():
                rows.append(dict(k=_key(t), p=[round(float(x), 7) for x in p], raw=a, source=source, text=t))
        self.store.put(rows)
        return len(rows)

    def _predict(self, texts, batch_size):
        if self.spec.get("protocol", "api") != "api":
            pend = self._store_path().with_suffix(".pending.jsonl")
            with open(pend, "w") as f:
                for t in texts:
                    f.write(json.dumps(dict(k=_key(t), text=t), ensure_ascii=False) + "\n")
            raise MissingPredictions(f"{self.name}: {len(texts)} texts have no recorded answer (written to {pend})")
        import anthropic
        client, answers = anthropic.Anthropic(), {}
        for i in range(0, len(texts), batch_size):
            chunk = {_key(t): t for t in texts[i:i + batch_size]}
            batch = client.messages.batches.create(requests=[{"custom_id": k, "params": self.request(t)} for k, t in chunk.items()])
            while (batch := client.messages.batches.retrieve(batch.id)).processing_status != "ended":
                time.sleep(30)
            for r in client.messages.batches.results(batch.id):
                if r.result.type == "succeeded" and r.result.message.stop_reason == "end_turn":
                    answers[r.custom_id] = next((b.text for b in r.result.message.content if b.type == "text"), "")
            for k, t in chunk.items():   # errored, expired or refused: one synchronous retry
                if k not in answers:
                    msg = client.messages.create(**self.request(t))
                    answers[k] = next((b.text for b in msg.content if b.type == "text"), "")
        self.record(texts, [answers[_key(t)] for t in texts], source=f"api {anthropic.__version__}")
        return np.array([self.store.rows[_key(t)]["p"] if _key(t) in self.store.rows else [np.nan] * 3 for t in texts])
