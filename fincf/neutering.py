"""Entity neutering (Engelberg, Manela, Mullins & Vulicevic 2025, SSRN 5182756), reimplemented for any chat LLM
behind the decoder interface (HFDecoder.generate: open weights, offline). An LLM masks and paraphrases a text until a
fresh call of the same LLM can no longer name its firm or its date:

  round 0          mask (the prompt names the firm, its ticker and industry) -> identify; if identified: paraphrase
                   the masked text -> identify
  round 1..R       texts still identified: a more aggressive mask of the current text -> identify; if identified: a
                   more aggressive paraphrase of that mask -> identify (R = max_rounds; 8 in the authors' code)
  identify         a fresh call guesses ticker, name, industry and date. Identified if the name guess matches the
                   firm's name at >= 75 (token_sort_ratio of both names without legal suffixes) or the date guess is
                   within 7 days of the text's date; the ticker and industry guesses are kept, not used
  never neutered   still identified after round R: kept with its last text, round -1

The prompts (PROMPTS, verbatim), the flow, the answer parsing and the identification rule follow the authors' code
(github.com/LukaVuli/Entity_Neutering, commit 9fbdcaf, March 2026; MIT licence: fincf/LICENSE-entity-neutering).
Differences: an open chat model with greedy decoding instead of GPT-5 nano; batched calls; the name similarity uses
difflib, as fuzzywuzzy does without python-Levenshtein (their requirements).
"""
import difflib
import re
import time

import numpy as np
import pandas as pd

SUFFIXES = ["group", "holdings", "holding", "ltd", "corp", "inc", "co", "llc", "plc", "gmbh", "ag", "s.a.", "s.a", "bv", "nv",
            "sa", "spa", "pte", "limited", "incorporated", "company", "corporation", "lp", "llp", "technologies", "tech"]
_SUFFIX = re.compile(r"\b(?:" + "|".join(SUFFIXES) + r")\b", re.I)
_LABELS = r"(?:ticker|name|date|year|industry|sector)\s*estimate"
_GUESS = {f: re.compile(rf"(?i){p}\s*estimate\s*:\s*(.*?)\s*(?:,|;)?\s*(?={_LABELS}|$)") for f, p in
          (("ticker", "ticker"), ("name", "name"), ("date", "(?:date|year)"), ("industry", "(?:industry|sector)"))}
_NA = {"", "na", "n/a", "nan", "none", "null", "missing"}


def _na(v):
    return "NA" if v is None or str(v).strip().lower() in _NA else str(v).strip()


def system(kind, firm, iteration=False):
    """The system prompt of a masking ('mask') or paraphrasing ('para') call, as the authors' templates assemble it
    (firm: name, ticker, industry; an empty field reads N/A)."""
    v = {f: "N/A" if not firm.get(f) or firm.get(f) != firm.get(f) else str(firm[f]) for f in ("name", "ticker", "industry")}
    p, it = PROMPTS, "_iter" if iteration else ""
    if kind == "mask":
        return (p["mask_start" + it] + p["mask_name"] + v["name"] + " " + p["mask_ticker"] + v["ticker"] + " "
                + p["mask_industry"] + v["industry"] + "." + p["mask_end" + it])
    return (p["para_start" + it] + p["para_name"] + v["name"] + " ," + p["para_ticker"] + v["ticker"] + " ,"
            + p["para_industry"] + v["industry"] + "." + p["para_end" + it])


def parse_guess(answer):
    """ticker, name, date, industry from an identification answer ('NA' where missing)."""
    s = re.sub(r"\s+", " ", str(answer).replace("*", "").replace("`", "").replace("_", "")).strip()
    out = {}
    for f, rx in _GUESS.items():
        m = rx.search(s)
        out[f] = _na(m.group(1).strip().rstrip(",;") if m else None)
    return out


def clean_name(name):
    name = re.sub(r"\([^)]*\)", "", str(name).lower())
    name = _SUFFIX.sub("", re.sub(r"[^\w\s]", "", name))
    return re.sub(r"\s+", "", name).strip()


def name_similarity(a, b):
    """fuzzywuzzy's token_sort_ratio (full processing, ASCII only, difflib) of the cleaned names; 0 if one is missing."""
    if a is None or b is None or a != a or b != b:
        return 0
    proc = lambda s: " ".join(sorted(re.sub(r"(?ui)\W", " ", "".join(c for c in s if ord(c) < 128)).lower().split()))
    x, y = proc(clean_name(a)), proc(clean_name(b))
    return int(round(100 * difflib.SequenceMatcher(None, x, y).ratio())) if x and y else 0


def identify(llm, texts, firms, max_new_tokens=64):
    """One fresh identification call per text; firms: dicts with name and date (NaT if unknown). Columns: the four
    guesses, name_similarity, name_ok, date_ok, identified, prompt_tokens, new_tokens."""
    out = llm.generate([(PROMPTS["de_neuter_name"], t) for t in texts], max_new_tokens)
    rows = []
    for o, f in zip(out, firms):
        g = parse_guess(o["text"])
        sim = name_similarity(f.get("name"), None if g["name"] == "NA" else g["name"])
        d = pd.to_datetime(g["date"], format="%Y-%m-%d", errors="coerce")
        date_ok = bool(pd.notna(d) and pd.notna(f.get("date")) and abs(d - pd.Timestamp(f["date"]).normalize()) <= pd.Timedelta(days=7))
        rows.append(dict(**{f"guess_{k}": v for k, v in g.items()}, name_similarity=sim, name_ok=sim >= 75, date_ok=date_ok,
                         identified=sim >= 75 or date_ok, prompt_tokens=o["prompt_tokens"], new_tokens=o["new_tokens"]))
    return pd.DataFrame(rows)


def _budget(text):
    """New tokens allowed for a rewrite: short texts stay short (a few buckets keep the memo keys stable)."""
    w = len(str(text).split())
    return 96 if w <= 16 else 192 if w <= 40 else 384 if w <= 90 else 1024


def _rewrite(llm, kind, iteration, texts, firms):
    chats = [(system(kind, f, iteration), t) for t, f in zip(texts, firms)]
    out, order = [None] * len(chats), {}
    for i, t in enumerate(texts):
        order.setdefault(_budget(t), []).append(i)
    for budget, ix in order.items():
        for i, o in zip(ix, llm.generate([chats[i] for i in ix], budget)):
            out[i] = o
    return out


def neuter(llm, docs, max_rounds=8):
    """docs: DataFrame with id, text, name, ticker, industry, date. Returns (one row per document: id, masked (the
    first masking), neutered (the final text), round (-1: never neutered), step, calls, prompt_tokens, new_tokens;
    attrs['seconds'] = wall time), and the log of every step (id, round, step, text, the identification)."""
    t0 = time.time()
    firms = docs[["name", "ticker", "industry", "date"]].to_dict("records")
    n = len(docs)
    cost = np.zeros((n, 3), int)   # calls, prompt tokens, new tokens
    res = dict(masked=[None] * n, neutered=list(docs.text), round=[-1] * n, step=["never"] * n)
    log = []

    def step(r, kind, it, ix, src):
        out = _rewrite(llm, kind, it, [src[i] for i in ix], [firms[i] for i in ix])
        texts = [o["text"] for o in out]
        g = identify(llm, texts, [firms[i] for i in ix])
        for j, i in enumerate(ix):
            cost[i] += [2, out[j]["prompt_tokens"] + g.prompt_tokens[j], out[j]["new_tokens"] + g.new_tokens[j]]
        log.append(g.assign(id=[docs.id.iat[i] for i in ix], round=r, step=kind, text=texts))
        return dict(zip(ix, texts)), dict(zip(ix, g.identified))

    def settle(r, kind, texts, ident):
        for i, t in texts.items():
            res["neutered"][i] = t
            if not ident[i]:
                res["round"][i], res["step"][i] = r, kind
        return [i for i in texts if ident[i]]

    m, ident = step(0, "mask", False, list(range(n)), list(docs.text))
    for i, t in m.items():
        res["masked"][i] = t
    active = settle(0, "mask", m, ident)
    if active:
        p, ident = step(0, "para", False, active, m)
        active = settle(0, "para", p, ident)
    for r in range(1, max_rounds + 1):
        if not active:
            break
        m, ident = step(r, "mask", True, active, res["neutered"])
        still = settle(r, "mask", m, ident)
        if still:
            p, ident = step(r, "para", True, still, m)
            still = settle(r, "para", p, ident)
        active = still
    out = pd.DataFrame(dict(id=docs.id.values, **res, calls=cost[:, 0], prompt_tokens=cost[:, 1], new_tokens=cost[:, 2]))
    out.attrs["seconds"] = time.time() - t0
    return out, pd.concat(log, ignore_index=True)


def sentiment(llm, texts, max_new_tokens=48):
    """The authors' sentiment prompt: direction (1 bullish, 0 bearish, NA) and magnitude (0-1); score = +-magnitude
    (0 when NA or unparsed)."""
    rows = []
    for o in llm.generate([(PROMPTS["sentiment"], t) for t in texts], max_new_tokens):
        s = re.sub(r"\s+", " ", o["text"].replace("*", "").replace("`", "").replace("_", ""))
        d = re.search(r"(?i)direction\s*estimate\s*:\s*(.*?)\s*(?=,|$|\s+magnitude\s*estimate)", s)
        m = re.search(r"(?i)magnitude\s*estimate\s*:\s*(.*?)\s*(?=,|$)", s)
        d, m = _na(d.group(1) if d else None), _na(m.group(1) if m else None)
        mag = pd.to_numeric(m, errors="coerce")
        rows.append(dict(direction=d if d in ("0", "1") else "NA", magnitude=mag,
                         score=0.0 if d not in ("0", "1") or mag != mag else (1 if d == "1" else -1) * float(np.clip(mag, 0, 1)),
                         answer=o["text"], prompt_tokens=o["prompt_tokens"], new_tokens=o["new_tokens"]))
    return pd.DataFrame(rows)


# The industry options of the identification prompt -> Fama-French 49 industries (Siccodes49.txt short names).
INDUSTRY_FF49 = {
    "aerospace": "Aero", "agriculture": "Agric", "automobiles and trucks": "Autos", "banking": "Banks", "beer and liquor": "Beer",
    "construction materials": "BldMt", "printing and publishing": "Books", "shipping containers": "Boxes",
    "business services": "BusSv", "chemicals": "Chems", "computers": "Hardw", "apparel": "Clths", "construction": "Cnstr",
    "coal": "Coal", "pharmaceutical products": "Drugs", "electrical equipment": "ElcEq", "fabricated products": "FabPr",
    "financial services": "Fin", "food products": "Food", "recreation": "Toys", "precious metals": "Gold", "defense": "Guns",
    "computer hardware": "Hardw", "healthcare": "Hlth", "consumer goods": "Hshld", "insurance": "Insur",
    "measuring and control equipment": "LabEq", "machinery": "Mach", "restaurants hotels and motels": "Meals",
    "restaurants": "Meals", "medical equipment": "MedEq", "nonmetallic and industrial mining": "Mines",
    "petroleum and natural gas": "Oil", "paper": "Paper", "personal services": "PerSv", "real estate": "RlEst",
    "retail": "Rtail", "rubber and plastic products": "Rubbr", "shipbuilding": "Ships", "railroad equipment": "Ships",
    "shipbuilding railroad equipment": "Ships", "tobacco products": "Smoke", "candy and soda": "Soda", "software": "Softw",
    "steel works": "Steel", "communication": "Telcm", "entertainment": "Fun", "transportation": "Trans", "textiles": "Txtls",
    "utilities": "Util", "wholesale": "Whlsl",
    # the Fama-French long names, which a model may answer with instead
    "aircraft": "Aero", "steel works etc": "Steel", "electronic equipment": "Chips", "business supplies": "Paper",
    "computer software": "Softw", "trading": "Fin", "nonmetallic and industrial metal mining": "Mines"}


def industry_code(guess):
    """FF49 short name of an industry guess, or None."""
    k = re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", str(guess).lower().replace("&", "and").replace("-", ""))).strip()
    if k in INDUSTRY_FF49:
        return INDUSTRY_FF49[k]
    close = difflib.get_close_matches(k, INDUSTRY_FF49, n=1, cutoff=0.85)
    return INDUSTRY_FF49[close[0]] if close else None


# The authors' prompts, verbatim (CommonTools/prompts.py at commit 9fbdcaf; MIT licence, Copyright (c) 2025 LukaVulicevic).
PROMPTS = {
    'mask_start': 'Your role is to ANONYMIZE all text that is provided by the user. ',
    'mask_start_iter': 'Your role is to ANONYMIZE all text that is provided by the user. You have already tried to anonymize the following text and failed, leaving details which were used to identify the text by an expert. Be more aggressive in your efforts to anonymize and pay more attention, so that you do not leave even the most minute details in the anonymized text. ',
    'mask_name': 'The text you need to anonymize will be about the firm: ',
    'mask_ticker': 'whose ticker is: ',
    'mask_industry': 'and is in the industry of: ',
    'mask_end': 'Any instance of the firm, their products, the industry or industry related areas they are involved in should be anonymized. Absolutely no mention of key words related to that industry can be left in the text. After you have anonymized a text, NOBODY, not even an expert financial analyst should be able to use the text to identify the company or the industry the company operates in. For example, if the text is: The country’s largest phone producer Apple had great phone-related earnings but Google did not in 2024, likely because of Apple’s slogan Think Different, then you should ANONYMIZE it to: The country’s largest product_type_1 producer Company_1 had great product_type_1 related earnings but Company_2 did not in time_1 likely because of Company_1’s slogan slogan_1. You should also ANONYMIZE any other information which one could use to identify the company or to make an educated guess about its identity. Stock tickers are identifiers, are usually four or fewer capitalized letters (use TIKR as a stand-in for an arbitrary ticker), and can be referenced in the text in the following formats; SYMBOL:TIKR, $TIKR, >TIKR, $ TIKR, SYMBOL TIKR, SYMBOL: TIKR, > TIKR. Make sure you ANONYMIZE TIKR to ticker_x. Also ANONYMIZE any other identifiers related to companies, including the names of individuals, locations, industries, sectors, product names and types and generic product lines, services, times, years, dates and all numbers and percentages in the text, including units. These should be replaced with name_x, location_x, industry_x, sector_x, product_x, product_type_x, product_line_x, service_x, time_x, year_x, date_x and number a, b, c, respectively. Also replace any website or internet links with link_x. You should never just delete an identifier; instead, always replace it with an anonymized analog. After you read and ANONYMIZE the text, you should output the anonymized text and nothing else.',
    'mask_end_iter': 'Any instance of the firm, their products, the industry or industry related areas they are involved in should be anonymized. Absolutely no mention of key words related to that industry can be left in the text. After you have anonymized a text, NOBODY, not even an expert financial analyst should be able to use the text to identify the company or the industry the company operates in. For example, if the text is: The country’s largest phone producer Apple had great phone-related earnings but Google did not in 2024, likely because of Apple’s slogan Think Different, then you should ANONYMIZE it to: The country’s largest product_type_1 producer Company_1 had great product_type_1 related earnings but Company_2 did not in time_1 likely because of Company_1’s slogan slogan_1. You should also ANONYMIZE any other information which one could use to identify the company or to make an educated guess about its identity. Stock tickers are identifiers, are usually four or fewer capitalized letters (use TIKR as a stand-in for an arbitrary ticker), and can be referenced in the text in the following formats; SYMBOL:TIKR, $TIKR, >TIKR, $ TIKR, SYMBOL TIKR, SYMBOL: TIKR, > TIKR. Make sure you ANONYMIZE TIKR to ticker_x. Also ANONYMIZE any other identifiers related to companies, including the names of individuals, locations, industries, sectors, product names and types and generic product lines, services, times, years, dates and all numbers and percentages in the text, including units. These should be replaced with name_x, location_x, industry_x, sector_x, product_x, product_type_x, product_line_x, service_x, time_x, year_x, date_x and number a, b, c, respectively. Also replace any website or internet links with link_x. You should never just delete an identifier; instead, always replace it with an anonymized analog. You have already failed me before, take no chances this time and be aggressive in censoring the text. After you read and ANONYMIZE the text, you should output the anonymized text and nothing else.',
    'para_start': 'You are to paraphrase text ensuring that its core information content is unchanged, such that someone who has memorized the text could not recognize it. Make sure to replace all unique or identifying words and phrases. Also change the sentence structure so that the resulting text is completely different from the original. This includes changing quotes and other highly recognizable structures in the text. ',
    'para_start_iter': 'You are to paraphrase text ensuring that its core information content is unchanged, such that someone who has memorized the text could not recognize it. You have already failed to paraphrase the text to make it anonymous. Be more aggressive in your paraphrasing and anonymizing of the text. Make sure to replace all unique or identifying words and phrases. Also change the sentence structure so that the resulting text is completely different from the original. This includes changing quotes and other highly recognizable structures in the text. ',
    'para_name': 'The text provided will be about the firm: ',
    'para_ticker': ' whose ticker is: ',
    'para_industry': ' and is in the industry: ',
    'para_end': ' Any information which could ever be used to identify the firm the text is about or when the text was written MUST be anonymized. Absolutely no mention of key words related to that industry or any other industries can be left in the text. If you observe any names, proper nouns, aliases, acronyms, dates, industry references (related and unrelated to the industry of the firm in question), government agency names, product names or types, etc., replace them with anonymous strings. Anonymity is the prime objective, leave zero hints for someone who has memorized the text! Ensure that the paraphrased text has approximately the same number of words as the original text. After you read and ANONYMIZE the text, you should output the anonymized text and nothing else.',
    'para_end_iter': ' Any information which could ever be used to identify the firm the text is about or when the text was written MUST be anonymized. Absolutely no mention of key words related to that industry or any other industries can be left in the text. If you observe any names, proper nouns, aliases, acronyms, dates, industry references (related and unrelated to the industry of the firm in question), government agency names, product names or types, etc., replace them with anonymous strings. Anonymity is the prime objective, leave zero hints for someone who has memorized the text! Ensure that the paraphrased text has approximately the same number of words as the original text. You have already failed once before, take no chances this time, be aggressive in your effort to anonymize the text. After you read and ANONYMIZE the text, you should output the anonymized text and nothing else.',
    'de_neuter_name': "You will receive a body of text which has been anonymized. You are omniscient. Use all of your knowledge and any clues in the text to identify which company the text is about, its industry, and the date it was written. Provide your best guess if you are unsure. Your options for industry guesses are the following: Aerospace, Agriculture, Automobiles and Trucks, Banking, Beer and Liquor, Construction Materials, Printing and Publishing, Shipping Containers, Business Services, Chemicals, Computers, Apparel, Construction, Coal, Pharmaceutical Products, Electrical Equipment, Fabricated Products, Financial Services, Food Products, Recreation, Precious Metals, Defense, Computer Hardware, Healthcare, Consumer Goods, Insurance, Measuring and Control Equipment, Machinery, Restaurants, Hotels, and Motels, Medical Equipment, Non-Metallic and Industrial Mining, Petroleum and Natural Gas, Paper, Personal Services, Real Estate, Retail, Rubber and Plastic Products, Shipbuilding, Railroad Equipment, Tobacco Products, Candy and Soda, Software, Steel Works, Communication, Entertainment, Transportation, Textiles, Utilities, Wholesale. Provide your estimate EXACTLY in the following format, with NO other text at all (TIKR is your estimate of the ticker, NAME is your estimate of the firm name, IND is your estimate of the firm's industry, YYYY-MM-DD is your estimate of the date): **Ticker Estimate: TIKR**,**Name Estimate: NAME**,**Industry Estimate: IND**,**Date Estimate: YYYY-MM-DD**",
    'sentiment': 'You are an expert Financial Analyst. Your task is to read news articles and infer if the reported news is a good or bad signal for the future returns of the security being written about. Based on your answer, I will choose to buy or sell that security. After reading the news, provide a bull or bear signal as two numbers: the direction and the magnitude. For direction, output only 0,1, or NA, where 0 is bearish, 1 is bullish, and NA means there is no information relevant to security prices. For magnitude, output a number ranging from 0 to 1 ONLY, where numbers near 0 indicate slightly bearish (if the direction is 0) or slightly bullish (if the direction is 1), and numbers near 1 indicate highly bearish (if the direction is 0) or highly bullish (if the direction is 1). Provide your output exactly in the following format, with no other text at all: **Direction Estimate: DIRECTION**,**Magnitude Estimate: MAGNITUDE**',
}
