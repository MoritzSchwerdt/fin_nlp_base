"""Decoder language models as zero-shot sentiment classifiers. P(class) = P(next token is a first token of the class
word, lower / capitalised, with / without a leading space) after a prompt, renormalised over the three classes and
read at each text's last real token (right padding). DecoderLM owns the prompt and the label tokens; a family
supplies loading, tokenisation and the logits at the last token:

  kind hf-zero-shot  HFDecoder   any transformers causal LM: Qwen, SmolLM2, Llama, DatedGPT, PIT (trust_remote_code)
  kind chronogpt     ChronoGPT   ChronoGPT and ChronoGPT-Instruct (custom architecture, embeddings.load_chronogpt)

Spec fields: prompt (default PROMPT; '{}' is the text), format, chat_kwargs, dtype (float32), trust_remote_code.
  format  chat                the tokenizer's chat template (default where the tokenizer has one: instruct models)
          completion          the prompt, then 'Sentiment:' (default otherwise: base models)
          chronogpt-instruct  the instruction format ChronoGPT-Instruct was fine-tuned on
          pit-instruct        the instruction format of PIT-FT (Kelly, Malamud, Schwab & Xu 2026)
          fewshot             three labelled examples, then the text: for base models, which rarely follow an
                              instruction zero-shot (the examples are generic, from no corpus used here)
          '...{prompt}...'    any other template ('{text}' places the bare text)
float32 by default: in bfloat16 a text's probabilities move by up to 0.02 with the padding of its batch
(tests/test_models.py), which is as large as the name effects measured. ChronoGPT computes in bfloat16 by design.

HFDecoder.generate: greedy chat completions (entity neutering, study 6), memoised in data/cache/generations.
"""
import json

import numpy as np

from fincf import device
from fincf.interfaces.models.base import CLASSES, PROMPT, HFModel, Store, _key, kind

FORMATS = {
    "completion": "{prompt}\nSentiment:",
    "chronogpt-instruct": ("\n\n### Instruction:\nYou are ChronoGPT, a large language model trained by ManelaLab at WashU.\n"
                           "    Below is an instruction that describes a task.\n"
                           "    Write a response that appropriately completes the request.\n{prompt}\n\n### Input:\n"
                           "### Response:\n"),
    "pit-instruct": "<|user|>\n{prompt}\n<|assistant|>\n",
    "fewshot": ("Classify the sentiment of each financial text for investors as positive, negative or neutral.\n\n"
                "Text: Quarterly revenue grew 20 % and the board raised the dividend.\nSentiment: positive\n\n"
                "Text: The firm reported a wider loss and withdrew its guidance.\nSentiment: negative\n\n"
                "Text: The annual general meeting will be held in March.\nSentiment: neutral\n\n"
                "Text: {text}\nSentiment:"),
}


class DecoderLM(HFModel):
    max_length = 256

    def label_tokens(self, encode, decode):
        """Per class, the first non-whitespace token of the class word in each case and spacing variant (a
        SentencePiece tokenizer encodes ' positive' as a bare space token first)."""
        ids = []
        for c in CLASSES:
            first = {next(t for t in encode(v) if decode([t]).strip()) for v in (c, " " + c, c.capitalize(), " " + c.capitalize())}
            ids.append(sorted(first))
        if len(set().union(*ids)) != sum(map(len, ids)):
            raise ValueError(f"{self.name}: label words share a first token: {ids}")
        return ids

    def format(self):
        return self.spec.get("format") or ("chat" if getattr(self._tok, "chat_template", None) else "completion")

    def _format(self, text):
        """(the model input for `text`, the prompt template)."""
        prompt = self.spec.get("prompt", PROMPT)
        if self.format() == "chat":
            return self._tok.apply_chat_template([{"role": "user", "content": prompt.format(text)}], tokenize=False,
                                                 add_generation_prompt=True, **self.spec.get("chat_kwargs", {})), prompt
        template = FORMATS.get(self.format(), self.format())
        return template.replace("{prompt}", prompt.format(text)).replace("{text}", text), prompt

    def _predict(self, texts, batch_size):
        import torch
        m, out = self._model(getattr(torch, self.spec.get("dtype", "float32"))), []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                p = torch.softmax(self._last_logits(m, [self._format(t)[0] for t in texts[i:i + batch_size]]), -1)
                p = torch.stack([p[:, ix].sum(1) for ix in self.order], 1)
                out.append((p / p.sum(1, keepdim=True)).cpu().numpy())
        return np.concatenate(out)

    def _last_logits(self, m, formatted):
        """(B, vocabulary) logits at each input's last real token."""
        raise NotImplementedError


@kind("hf-zero-shot")
class HFDecoder(DecoderLM):
    """A transformers causal LM (instruct or base). Custom architectures (PIT) need `trust_remote_code: true`; their
    code is downloaded at the pinned revision."""

    def _load(self, dtype):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        name, hub = self.spec["model"], self._hub()
        trc = {"trust_remote_code": True} if self.spec.get("trust_remote_code") else {}
        self._tok = AutoTokenizer.from_pretrained(name, **hub, **trc)
        self._tok.padding_side = "right"
        if self._tok.pad_token is None:   # pads are masked and never read
            self._tok.pad_token = self._tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **hub, **trc)
        self.order = self.label_tokens(lambda v: self._tok.encode(v, add_special_tokens=False), self._tok.decode)
        self._m = m.to(device()).eval()

    def _enc(self, formatted, **kw):
        """Chat templates carry their own special tokens; other formats get the tokenizer's (e.g. Llama's BOS)."""
        b = self._tok(formatted, padding=True, add_special_tokens=self.format() != "chat", pad_to_multiple_of=16,
                      return_tensors="pt", **kw)
        if b["input_ids"].shape[1] > self.max_length + 15:
            raise ValueError(f"{self.name}: a prompt exceeds {self.max_length} tokens; raise max_length")
        return b

    def _last(self, m, enc, inputs_embeds=None):
        """Logits over the vocabulary at each row's last real token. Standard transformers decoders run their trunk
        and apply the head at those tokens only; custom ones (PIT) return all logits."""
        import torch
        kw = dict(inputs_embeds=inputs_embeds) if inputs_embeds is not None else dict(input_ids=enc["input_ids"])
        last = enc["attention_mask"].sum(1) - 1
        if hasattr(m, "model"):
            h = m.get_decoder()(attention_mask=enc["attention_mask"], **kw).last_hidden_state
            return m.get_output_embeddings()(h[torch.arange(len(h)), last]).float()
        lo = m(attention_mask=enc["attention_mask"], **kw).logits
        return lo[torch.arange(len(lo)), last].float()

    def _last_logits(self, m, formatted):
        return self._last(m, self._enc(formatted).to(m.device))

    def _attr_inputs(self, texts):
        import torch
        fm = [self._format(t) for t in texts]
        b = self._enc([f for f, _ in fm], return_offsets_mapping=True)
        offs, mask = b.pop("offset_mapping").numpy(), np.zeros(b["input_ids"].shape, bool)
        rel = []
        for r, (t, (f, prompt)) in enumerate(zip(texts, fm)):
            start = f.index(prompt.format(t)) + prompt.index("{}") if prompt.format(t) in f else f.rindex(t)
            o = offs[r]
            mask[r] = (o[:, 1] > start) & (o[:, 0] < start + len(t)) & (o[:, 1] > o[:, 0]) & (b["attention_mask"][r].numpy() == 1)
            rel.append(np.clip(o - start, 0, len(t)))
        return b.to(self._m.device), torch.from_numpy(mask).to(self._m.device), rel

    def _logodds(self, m, inputs_embeds, enc):
        lo = self._last(m, enc, inputs_embeds)
        return lo[:, self.order[2]].logsumexp(-1) - lo[:, self.order[0]].logsumexp(-1)

    def generate(self, chats, max_new_tokens=256, batch_size=None):
        """Greedy completions of chats [(system or None, user)] with the tokenizer's chat template (`chat_kwargs`,
        e.g. {enable_thinking: false} for Qwen3): one dict(text, prompt_tokens, new_tokens) per chat. Memoised in
        data/cache/generations, so a rerun or an interrupted run resumes. Batches of similar length, padded on the
        left, in `gen_dtype` (default bfloat16 on a GPU, where a completion can differ in rare tokens with its batch;
        float32 on a CPU). On Apple's MPS the sdpa kernel turns left-padded rows into NaN (every token '!'), so
        generation runs with eager attention there."""
        import torch
        keys = [_key(json.dumps([s, u, max_new_tokens])) for s, u in chats]
        store = Store(self.cfg["paths"]["cache"] / "generations" / f"{self.name.replace('/', '__')}__{self.fingerprint()}.jsonl")
        todo = sorted({k: c for k, c in zip(keys, chats) if k not in store.rows}.items(), key=lambda kc: len(kc[1][0] or "") + len(kc[1][1]))
        if todo:
            m = self._model(getattr(torch, self.spec.get("gen_dtype", "float32" if device() == "cpu" else "bfloat16")))
            chat = lambda s, u: self._tok.apply_chat_template([{"role": "system", "content": s}] * bool(s) + [{"role": "user", "content": u}],
                                                              tokenize=False, add_generation_prompt=True, **self.spec.get("chat_kwargs", {}))
            stop = set(np.atleast_1d(m.generation_config.eos_token_id or self._tok.eos_token_id).tolist())
            bs = batch_size or self.spec.get("gen_batch_size") or self.batch_size()
            self._tok.padding_side, impl = "left", m.config._attn_implementation
            if device() == "mps":
                m.set_attn_implementation("eager")
            try:
                for i in range(0, len(todo), bs):
                    part = todo[i:i + bs]
                    enc = self._tok([chat(*c) for _, c in part], return_tensors="pt", padding=True, add_special_tokens=False).to(m.device)
                    with torch.no_grad():
                        out = m.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                                         top_k=None, pad_token_id=self._tok.pad_token_id)[:, enc["input_ids"].shape[1]:].tolist()
                    rows = []
                    for (k, _), ids, n_in in zip(part, out, enc["attention_mask"].sum(1).tolist()):
                        n = next((j + 1 for j, t in enumerate(ids) if t in stop), len(ids))
                        rows.append(dict(k=k, text=self._tok.decode(ids[:n], skip_special_tokens=True).strip(), prompt_tokens=n_in, new_tokens=n))
                    store.put(rows)
            finally:
                self._tok.padding_side = "right"
                m.set_attn_implementation(impl)
        return [{x: store.rows[k][x] for x in ("text", "prompt_tokens", "new_tokens")} for k in keys]


@kind("chronogpt")
class ChronoGPT(DecoderLM):
    """ChronoGPT and ChronoGPT-Instruct (He, Lv, Manela & Wu 2025): one 1.55B model per knowledge cutoff
    (manelalab/chrono-gpt-v1-YYYYMMDD, manelalab/chrono-gpt-instruct-v1-YYYYMMDD), trained only on text from before
    it. GPT-2 tokens; no attention mask, but attention is causal, so right padding leaves the real tokens' logits
    unchanged. It computes in bfloat16 by design, and in a batch a text's probabilities move by up to ~0.02 with the
    other texts (measured; fixed-length padding only halves it), so the configured models use `batch_size: 1`. No
    gradients through its code: no attributions. Instruct models need `format: chronogpt-instruct`; base models
    work better with `format: fewshot`."""
    gradients = False
    max_length = 1792

    def _load(self, dtype):
        from transformers import AutoTokenizer

        from fincf.interfaces.embeddings import load_chronogpt
        self._tok = AutoTokenizer.from_pretrained(self.spec.get("tokenizer", "gpt2"))
        self._m = load_chronogpt(self.spec["model"], self.spec.get("revision"))
        self.order = self.label_tokens(self._tok.encode, self._tok.decode)

    def _last_logits(self, m, formatted):
        import torch
        ids = [self._tok.encode(f) for f in formatted]
        if max(map(len, ids)) > self.max_length:
            raise ValueError(f"{self.name}: a prompt exceeds {self.max_length} tokens")
        x = torch.full((len(ids), -(-max(map(len, ids)) // 16) * 16), self._tok.eos_token_id)   # MPS sdpa: pad to 16
        for r, s in enumerate(ids):
            x[r, :len(s)] = torch.tensor(s)
        with torch.inference_mode():
            out = m(x.to(next(m.parameters()).device))
        lo = out[0] if isinstance(out, tuple) else out   # the base model also returns its layer states
        return lo[torch.arange(len(ids)), torch.tensor([len(s) - 1 for s in ids])].float()
