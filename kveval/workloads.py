from __future__ import annotations
import numpy as np

_FILLER_CACHE = {}

_PARAS = [
    "It is a truth universally acknowledged, that a single man in possession of a good "
    "fortune, must be in want of a wife. However little known the feelings or views of such "
    "a man may be on his first entering a neighbourhood, this truth is so well fixed in the "
    "minds of the surrounding families, that he is considered the rightful property of some "
    "one or other of their daughters. My dear Mr. Bennet, said his lady to him one day, have "
    "you heard that Netherfield Park is let at last? Mr. Bennet replied that he had not.",
    "It was the best of times, it was the worst of times, it was the age of wisdom, it was the "
    "age of foolishness, it was the epoch of belief, it was the epoch of incredulity, it was "
    "the season of Light, it was the season of Darkness, it was the spring of hope, it was the "
    "winter of despair, we had everything before us, we had nothing before us, we were all "
    "going direct to Heaven, we were all going direct the other way.",
    "Call me Ishmael. Some years ago, never mind how long precisely, having little or no money "
    "in my purse, and nothing particular to interest me on shore, I thought I would sail about "
    "a little and see the watery part of the world. It is a way I have of driving off the "
    "spleen, and regulating the circulation. Whenever I find myself growing grim about the "
    "mouth, I account it high time to get to sea as soon as I can.",
    "To Sherlock Holmes she is always the woman. I have seldom heard him mention her under any "
    "other name. In his eyes she eclipses and predominates the whole of her sex. It was not "
    "that he felt any emotion akin to love for Irene Adler. All emotions, and that one "
    "particularly, were abhorrent to his cold, precise but admirably balanced mind. He was, I "
    "take it, the most perfect reasoning and observing machine that the world has seen.",
    "Alice was beginning to get very tired of sitting by her sister on the bank, and of having "
    "nothing to do: once or twice she had peeped into the book her sister was reading, but it "
    "had no pictures or conversations in it, and what is the use of a book, thought Alice, "
    "without pictures or conversations? So she was considering in her own mind whether the "
    "pleasure of making a daisy chain would be worth the trouble of getting up.",
]


def _filler_text(min_chars=120_000, seed=0):
    key = (min_chars, seed)
    if key in _FILLER_CACHE:
        return _FILLER_CACHE[key]
    rng = np.random.default_rng(seed)
    chunks = []
    total = 0
    i = 0
    while total < min_chars:
        p = _PARAS[i % len(_PARAS)]
        if rng.random() < 0.5:
            sents = [s.strip() for s in p.split(".") if s.strip()]
            rng.shuffle(sents)
            p = ". ".join(sents) + "."
        chunks.append(p); total += len(p) + 1; i += 1
    text = " ".join(chunks)
    _FILLER_CACHE[key] = text
    return text


def _enc(tokenizer, s):
    return tokenizer(s, add_special_tokens=False)["input_ids"]


def build_needle(tokenizer, target_len=4096, seed=0, depth=0.5):
    rng = np.random.default_rng(seed)
    key = f"alpha-{rng.integers(10, 99)}"
    value = str(rng.integers(1_000_000, 9_999_999))
    needle = f" One of the special magic numbers for {key} is: {value}. "
    question = (f"\n\nQuestion: What is the special magic number for {key} "
               f"mentioned in the text above? Answer with the number only.\nAnswer:")
    filler = _filler_text(min_chars=max(120_000, target_len * 7), seed=seed)
    fids = _enc(tokenizer, filler)
    q_ids = _enc(tokenizer, question)
    n_ids = _enc(tokenizer, needle)
    budget = target_len - len(q_ids) - len(n_ids) - 8
    budget = max(budget, 64)
    body = fids[:budget]
    ins = int(len(body) * depth)
    input_ids = body[:ins] + n_ids + body[ins:] + q_ids
    start = len(input_ids) - len(q_ids)
    return {"input_ids": input_ids, "prompt": None, "answer": value,
            "query_region": (start, len(input_ids)), "kind": "needle",
            "meta": {"key": key, "value": value, "depth": depth}}


def build_aggregation(tokenizer, target_len=4096, seed=0, n_common=3):
    rng = np.random.default_rng(seed + 777)
    common = [f"zeta{w}" for w in ["qux", "vor", "lim", "pho", "wex"][:n_common]]
    noise_pool = [f"n{ i }" for i in range(4000)]
    stream = []
    approx_words = int(target_len * 0.7)
    n_common_tokens = int(approx_words * 0.45)
    per = n_common_tokens // n_common
    for c in common:
        stream += [c] * per
    stream += list(rng.choice(noise_pool, size=approx_words - len(stream), replace=True))
    rng.shuffle(stream)
    body = "Words: " + " ".join(stream) + " ."
    question = (f"\n\nQuestion: Among the words listed above, list the {n_common} most "
               f"frequently occurring words.\nAnswer:")
    ids = _enc(tokenizer, body)[: target_len - 40]
    q_ids = _enc(tokenizer, question)
    input_ids = ids + q_ids
    start = len(input_ids) - len(q_ids)
    return {"input_ids": input_ids, "prompt": None, "answer": common,
            "query_region": (start, len(input_ids)), "kind": "aggregation",
            "meta": {"common": common, "per": per}}


def build_plain(tokenizer, target_len=4096, seed=0):
    filler = _filler_text(min_chars=max(120_000, target_len * 7), seed=seed + 5)
    ids = _enc(tokenizer, filler)[:target_len]
    start = int(len(ids) * 0.75)
    return {"input_ids": ids, "prompt": None, "answer": None,
            "query_region": (start, len(ids)), "kind": "plain", "meta": {}}


import os, json
_HOTPOT_CACHE = os.path.join(os.path.dirname(__file__), "..", "fixtures", "hotpotqa_cache.json")


def _hotpot_examples(n=16):
    if os.path.exists(_HOTPOT_CACHE):
        cached = json.load(open(_HOTPOT_CACHE))
        if len(cached) >= n:
            return cached[:n]
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train", streaming=True)
    out = []
    for ex in ds:
        paras = [(t, " ".join(s)) for t, s in zip(ex["context"]["title"], ex["context"]["sentences"])]
        out.append({"context_paras": paras, "question": ex["question"], "answer": ex["answer"],
                    "gold_titles": list(ex["supporting_facts"]["title"])})
        if len(out) >= n:
            break
    os.makedirs(os.path.dirname(_HOTPOT_CACHE), exist_ok=True)
    json.dump(out, open(_HOTPOT_CACHE, "w"))
    return out


def build_hotpotqa(tokenizer, target_len=2048, seed=0):
    exs = _hotpot_examples()
    ex = exs[seed % len(exs)]
    rng = np.random.RandomState(seed)
    paras = ex["context_paras"][:]; rng.shuffle(paras)
    body = "\n\n".join(f"{t}. {txt}" for t, txt in paras)
    q = f"\n\nQuestion: {ex['question']}\nAnswer:"
    ids = _enc(tokenizer, body)[:target_len - 64] + _enc(tokenizer, q)
    start = len(ids) - len(_enc(tokenizer, q))
    gold = [t for t, _ in paras if t in ex["gold_titles"]]
    return {"input_ids": ids, "prompt": None, "answer": ex["answer"],
            "query_region": (start, len(ids)), "kind": "hotpotqa",
            "meta": {"gold_titles": gold, "n_paras": len(paras)}}


def build_multikey(tokenizer, target_len=4096, seed=0, n_keys=8):
    rng = np.random.default_rng(seed + 31)
    keys = [f"{w}-{rng.integers(10, 99)}" for w in
            ["alpha", "brasil", "citrus", "delta", "ember", "faro", "glint", "hazel",
             "iris", "jade", "koral", "lumen"][:n_keys]]
    vals = [str(rng.integers(1_000_000, 9_999_999)) for _ in keys]
    target = int(rng.integers(0, n_keys))
    needles = [f" One of the special magic numbers for {k} is: {v}. " for k, v in zip(keys, vals)]
    question = (f"\n\nQuestion: What is the special magic number for {keys[target]} "
                f"mentioned in the text above? Answer with the number only.\nAnswer:")
    filler = _filler_text(min_chars=max(120_000, target_len * 7), seed=seed)
    fids = _enc(tokenizer, filler)
    q_ids = _enc(tokenizer, question)
    n_ids = [_enc(tokenizer, s) for s in needles]
    budget = target_len - len(q_ids) - sum(len(x) for x in n_ids) - 8
    body = fids[:max(budget, 64)]
    depths = np.sort(rng.uniform(0.05, 0.95, size=n_keys))
    out, prev = [], 0
    for d, ids in zip(depths, n_ids):
        ins = int(len(body) * d)
        out += body[prev:ins] + ids
        prev = ins
    input_ids = out + body[prev:] + q_ids
    start = len(input_ids) - len(q_ids)
    return {"input_ids": input_ids, "prompt": None, "answer": vals[target],
            "query_region": (start, len(input_ids)), "kind": "multikey",
            "meta": {"keys": keys, "values": vals, "target_key": keys[target]}}


def build_vt(tokenizer, target_len=4096, seed=0, hops=4, n_decoy=3):
    rng = np.random.default_rng(seed + 97)
    def mkchain(cid, hops):
        names = [f"V{cid}{i}{rng.integers(100, 999)}" for i in range(hops)]
        val = str(rng.integers(10000, 99999))
        stmts = [f" VAR {names[0]} = {val} ."]
        stmts += [f" VAR {names[i]} = VAR {names[i-1]} ." for i in range(1, hops)]
        return names, val, stmts
    gold_names, gold_val, gold_stmts = mkchain(0, hops)
    stmts = list(gold_stmts)
    for c in range(1, n_decoy + 1):
        _, _, s = mkchain(c, hops)
        stmts += s
    order = rng.permutation(len(stmts))
    stmts = [stmts[i] for i in order]
    question = (f"\n\nQuestion: Find all variables that are assigned the value {gold_val} "
                f"in the text above, directly or through another variable. Answer with the "
                f"variable names only.\nAnswer:")
    filler = _filler_text(min_chars=max(120_000, target_len * 7), seed=seed)
    fids = _enc(tokenizer, filler)
    q_ids = _enc(tokenizer, question)
    s_ids = [_enc(tokenizer, s) for s in stmts]
    budget = target_len - len(q_ids) - sum(len(x) for x in s_ids) - 8
    body = fids[:max(budget, 64)]
    depths = np.sort(rng.uniform(0.03, 0.97, size=len(s_ids)))
    out, prev = [], 0
    for d, ids in zip(depths, s_ids):
        ins = int(len(body) * d)
        out += body[prev:ins] + ids
        prev = ins
    input_ids = out + body[prev:] + q_ids
    start = len(input_ids) - len(q_ids)
    return {"input_ids": input_ids, "prompt": None, "answer": gold_names,
            "query_region": (start, len(input_ids)), "kind": "vt",
            "meta": {"gold_val": gold_val, "hops": hops, "n_decoy": n_decoy}}


def build_fwe(tokenizer, target_len=4096, seed=0, alpha=1.05, vocab=600):
    rng = np.random.default_rng(seed + 555)
    syll = ["ka", "ri", "lo", "ve", "mu", "ta", "zen", "po", "shi", "gur", "nal", "wex"]
    words = []
    seen = set()
    while len(words) < vocab:
        w = "".join(rng.choice(syll, size=3))
        if w not in seen:
            seen.add(w); words.append(w)
    ranks = np.arange(1, vocab + 1, dtype=np.float64)
    p = ranks ** (-alpha); p /= p.sum()
    approx_words = int(target_len * 0.75)
    stream = list(rng.choice(words, size=approx_words, p=p))
    counts = {w: 0 for w in words}
    for w in stream:
        counts[w] += 1
    top = sorted(counts, key=counts.get, reverse=True)[:3]
    question = ("\n\nQuestion: Among the coded words listed above, which are the 3 most "
                "frequently appearing words? Answer with the words only.\nAnswer:")
    body = "Coded words: " + " ".join(stream) + " ."
    ids = _enc(tokenizer, body)[: target_len - 48]
    q_ids = _enc(tokenizer, question)
    input_ids = ids + q_ids
    start = len(input_ids) - len(q_ids)
    return {"input_ids": input_ids, "prompt": None, "answer": top,
            "query_region": (start, len(input_ids)), "kind": "fwe",
            "meta": {"top3": top, "alpha": alpha}}


def build_kvretrieve(tokenizer, target_len=4096, seed=0):
    rng = np.random.default_rng(seed + 1234)
    def uuid():
        return "-".join("".join(rng.choice(list("0123456789abcdef"), size=n))
                        for n in (8, 4, 4, 4, 12))
    pair_tok = len(_enc(tokenizer, f'"{uuid()}": "{uuid()}", '))
    n_pairs = max(4, (target_len - 96) // pair_tok)
    ks = [uuid() for _ in range(n_pairs)]
    vs = [uuid() for _ in range(n_pairs)]
    target = int(rng.integers(0, n_pairs))
    body = "JSON data: {" + ", ".join(f'"{k}": "{v}"' for k, v in zip(ks, vs)) + "}"
    question = (f'\n\nQuestion: What is the value associated with the key "{ks[target]}" '
                f"in the JSON data above? Answer with the value only.\nAnswer:")
    ids = _enc(tokenizer, body)[: target_len - 64]
    q_ids = _enc(tokenizer, question)
    input_ids = ids + q_ids
    start = len(input_ids) - len(q_ids)
    return {"input_ids": input_ids, "prompt": None, "answer": vs[target],
            "query_region": (start, len(input_ids)), "kind": "kvretrieve",
            "meta": {"target_key": ks[target], "n_pairs": n_pairs}}


def build_hotpotqa_long(tokenizer, target_len=8192, seed=0, n_pool=None):
    exs = _hotpot_examples(n=(n_pool or max(64, target_len // 512)))
    ex = exs[seed % len(exs)]
    rng = np.random.RandomState(seed)
    paras = list(ex["context_paras"])
    q = f"\n\nQuestion: {ex['question']}\nAnswer:"
    q_ids = _enc(tokenizer, q)
    def plen(p):
        return len(_enc(tokenizer, f"{p[0]}. {p[1]}")) + 2
    pool = [p for j, e2 in enumerate(exs) if j != (seed % len(exs)) for p in e2["context_paras"]]
    rng.shuffle(pool)
    tot = sum(plen(p) for p in paras)
    i = 0
    while tot < target_len - len(q_ids) - 128 and i < len(pool):
        paras.append(pool[i]); tot += plen(pool[i]); i += 1
    rng.shuffle(paras)
    body = "\n\n".join(f"{t}. {txt}" for t, txt in paras)
    ids = _enc(tokenizer, body)[: target_len - len(q_ids) - 8] + q_ids
    start = len(ids) - len(q_ids)
    gold = [t for t, _ in paras if t in ex["gold_titles"]]
    return {"input_ids": ids, "prompt": None, "answer": ex["answer"],
            "query_region": (start, len(ids)), "kind": "hotpotqa",
            "meta": {"gold_titles": gold, "n_paras": len(paras)}}


def build_multiturn(tokenizer, target_len=8192, seed=0, n_turns=6):
    rng = np.random.default_rng(seed + 4242)
    keys = [f"{w}-{rng.integers(10, 99)}" for w in
            ["ares", "boreas", "cronos", "danae", "eos", "helios", "nyx", "rhea"][:n_turns]]
    vals = [str(rng.integers(1_000_000, 9_999_999)) for _ in keys]
    needles = [f" One of the special magic numbers for {k} is: {v}. " for k, v in zip(keys, vals)]
    filler = _filler_text(min_chars=max(120_000, target_len * 7), seed=seed)
    fids = _enc(tokenizer, filler)
    n_ids = [_enc(tokenizer, s) for s in needles]
    turns = [(f"\n\nQuestion: What is the special magic number for {k}? "
              f"Answer with the number only.\nAnswer: {v}.") for k, v in zip(keys, vals)]
    t_ids = [_enc(tokenizer, t) for t in turns]
    budget = target_len - sum(len(x) for x in n_ids) - sum(len(x) for x in t_ids) - 8
    body = fids[:max(budget, 64)]
    depths = np.sort(rng.uniform(0.05, 0.95, size=len(n_ids)))
    out, prev = [], 0
    for d, ids in zip(depths, n_ids):
        ins = int(len(body) * d)
        out += body[prev:ins] + ids
        prev = ins
    ctx = out + body[prev:]
    input_ids = list(ctx)
    turn_bounds = []
    for ids in t_ids:
        turn_bounds.append((len(input_ids), len(input_ids) + len(ids)))
        input_ids += ids
    return {"input_ids": input_ids, "prompt": None, "answer": vals,
            "query_region": (turn_bounds[0][0], len(input_ids)), "kind": "multiturn",
            "meta": {"keys": keys, "values": vals, "turn_bounds": turn_bounds,
                     "prefill_end": len(ctx)}}


BUILDERS = {"needle": build_needle, "aggregation": build_aggregation, "plain": build_plain,
            "hotpotqa": build_hotpotqa, "multikey": build_multikey, "vt": build_vt,
            "fwe": build_fwe, "kvretrieve": build_kvretrieve,
            "hotpotqa_long": build_hotpotqa_long, "multiturn": build_multiturn}
