from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

ST = {"phase": "off"}


def _repeat_kv(x, n):
    if n == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n, t, d).reshape(b, h * n, t, d)


def _attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    li = int(module.layer_idx)
    groups = int(module.num_key_value_groups)
    B, Hq, Tq, d = query.shape
    ks = _repeat_kv(key, groups)
    vs = _repeat_kv(value, groups)
    if ST["phase"] == "prefill":
        n_ctx, W = ST["n_ctx"], ST["obs_window"]
        ST["ctxK"][li] = key[0, :, :n_ctx, :].detach().to(torch.float32)
        qa = query[0, :, -W:, :].float()
        aw = F.softmax(torch.einsum("hwd,htd->hwt", qa, ks[0].float()) * scaling, dim=-1)
        imp = aw[:, :, :n_ctx].sum(dim=1)
        Hkv = key.shape[1]
        ST["snap_imp"][li] = imp.view(Hkv, groups, -1).mean(dim=1)
        out = F.scaled_dot_product_attention(query, ks, vs, is_causal=True, scale=scaling)
        return out.transpose(1, 2).contiguous(), None
    if ST["phase"] != "decode" or Tq != 1:
        out = F.scaled_dot_product_attention(query, ks, vs, is_causal=(Tq > 1), scale=scaling)
        return out.transpose(1, 2).contiguous(), None
    n_ctx = ST["n_ctx"]; k = ST["k"]; n_sink = ST["n_sink"]; window = ST["window"]
    T = key.shape[2]; Hkv = key.shape[1]
    q1 = query[0, :, 0, :].float()
    qg = q1.view(Hkv, groups, d).mean(dim=1)
    scores = torch.einsum("hd,htd->ht", q1, ks[0].float()) * scaling
    sel = ST["selector"](li, qg, key[0, :, :n_ctx, :].float(), scaling,
                         scores.view(Hkv, groups, T))
    allowed = torch.zeros(Hkv, T, dtype=torch.bool, device=query.device)
    allowed[:, n_ctx:] = True
    if n_sink > 0:
        allowed[:, :min(n_sink, n_ctx)] = True
    if window > 0:
        allowed[:, max(0, n_ctx - window):n_ctx] = True
    allowed[:, :n_ctx] |= sel
    allowed_q = allowed[:, None, :].expand(Hkv, groups, T).reshape(Hq, T)
    masked = scores.masked_fill(~allowed_q, float("-inf"))
    aw = F.softmax(masked, dim=-1).to(vs.dtype)
    out = torch.einsum("ht,htd->hd", aw, vs[0])
    if ST.get("h2o_acc") is not None:
        p = F.softmax(scores[:, :n_ctx], dim=-1).view(Hkv, groups, n_ctx).mean(1)
        ST["h2o_acc"][li] = ST["h2o_acc"].get(li, 0) + p
    return out.view(1, Hq, 1, d).transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS.register("kveval_gen", _attn)


def load_model(model_id, device="cuda", dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, attn_implementation="kveval_gen",
        low_cpu_mem_usage=True)
    model.to(device).eval()
    return tok, model


def _topk_mask(est, k):
    Hkv, n = est.shape
    kk = min(k, n)
    thr = est.topk(kk, dim=-1).values[:, -1:]
    return est >= thr


class OracleSel:
    name = "oracle"
    def __init__(self): pass
    def build(self, ctxK, device): return self
    def __call__(self, li, qg, ctxK, scaling, gscores):
        est = torch.einsum("gd,gcd->gc", qg, ctxK)
        return _topk_mask(est, ST["k"])


class CodecSel:
    def __init__(self, spec):
        self.spec = dict(spec); self.name = self.spec_name(spec)
    @staticmethod
    def spec_name(spec):
        from . import primitives as P
        return P.build(spec).name
    def build(self, ctxK_by_layer, device):
        from . import primitives as P
        self.Krec = {}
        self.bytes_per_vec = None
        for li, ctxK in ctxK_by_layer.items():
            Hkv, n, d = ctxK.shape
            recs = []
            for g in range(Hkv):
                prim = P.build(self.spec).fit(ctxK[g].cpu().numpy().astype(np.float64), 1.0)
                self.bytes_per_vec = prim.bytes_per_vector()
                recs.append(torch.tensor(np.asarray(prim.Khat, dtype=np.float32)))
            self.Krec[li] = torch.stack(recs).to(device)
        return self
    def __call__(self, li, qg, ctxK, scaling, gscores):
        est = torch.einsum("gd,gcd->gc", qg, self.Krec[li])
        return _topk_mask(est, ST["k"])


class IndexSel:
    def __init__(self, spec):
        self.spec = dict(spec); self.name = CodecSel.spec_name(spec)
    def build(self, ctxK_by_layer, device):
        from . import primitives as P
        self.prims = {}
        for li, ctxK in ctxK_by_layer.items():
            self.prims[li] = [P.build(self.spec).fit(ctxK[g].cpu().numpy().astype(np.float64), 1.0)
                              for g in range(ctxK.shape[0])]
        return self
    def __call__(self, li, qg, ctxK, scaling, gscores):
        Hkv, n, d = ctxK.shape
        mask = torch.zeros(Hkv, n, dtype=torch.bool, device=qg.device)
        qs = qg.cpu().numpy().astype(np.float64)
        for g, prim in enumerate(self.prims[li]):
            s = prim.estimate_scores(qs[g], ST["k"])
            k = min(ST["k"], n)
            idx = np.argpartition(-s, k - 1)[:k]
            idx = idx[np.isfinite(s[idx])]
            if len(idx):
                mask[g, torch.tensor(idx, device=qg.device)] = True
        return mask


class MethodSel:
    def __init__(self, method):
        self.name = method
        self._pool = {}
    def build(self, ctxK_by_layer, device):
        self.page = 16
        self._pool = {}
        if self.name == "quest":
            self.pmin, self.pmax = {}, {}
            for li, ctxK in ctxK_by_layer.items():
                Hkv, n, d = ctxK.shape
                npg = (n + self.page - 1) // self.page
                pad = npg * self.page - n
                Kp = F.pad(ctxK, (0, 0, 0, pad), value=float("nan"))
                K3 = Kp.view(Hkv, npg, self.page, d)
                self.pmin[li] = K3.nan_to_num(float("inf")).min(dim=2).values
                self.pmax[li] = K3.nan_to_num(float("-inf")).max(dim=2).values
        return self
    def __call__(self, li, qg, ctxK, scaling, gscores):
        Hkv, n, d = ctxK.shape
        k = min(ST["k"], n)
        dev = qg.device
        if self.name == "streamingllm":
            mask = torch.zeros(Hkv, n, dtype=torch.bool, device=dev)
            mask[:, max(0, n - k):] = True
            return mask
        if self.name == "h2o":
            acc = ST["h2o_acc"].get(li)
            imp = ST["snap_imp"][li].to(dev) if acc is None else acc + ST["snap_imp"][li].to(dev)
            return _topk_mask(imp, k)
        if self.name == "snapkv":
            if li not in self._pool:
                imp = ST["snap_imp"][li].to(dev)
                self._pool[li] = F.max_pool1d(imp[:, None, :], kernel_size=7, stride=1,
                                              padding=3)[:, 0, :]
            return _topk_mask(self._pool[li], k)
        if self.name == "adakv":
            if li not in self._pool:
                imp = ST["snap_imp"][li].to(dev)
                self._pool[li] = F.max_pool1d(imp[:, None, :], kernel_size=7, stride=1,
                                              padding=3)[:, 0, :]
            imp = self._pool[li]
            total = min(k * Hkv, imp.numel())
            top = imp.reshape(-1).topk(total).indices
            f = torch.bincount(torch.div(top, n, rounding_mode="floor"), minlength=Hkv).double()
            raw = 0.8 * f + 0.2 * k
            budget = raw.floor().long()
            rest = int(round(raw.sum().item())) - int(budget.sum().item())
            if rest > 0:
                order = torch.argsort(-(raw - budget.double()), stable=True)[:rest]
                budget[order] += 1
            mask = torch.zeros(Hkv, n, dtype=torch.bool, device=dev)
            for g in range(Hkv):
                b = int(min(budget[g].item(), n))
                if b > 0:
                    mask[g, imp[g].topk(b).indices] = True
            return mask
        if self.name == "quest":
            ub = (torch.maximum(qg[:, None, :] * self.pmin[li], qg[:, None, :] * self.pmax[li])
                  .sum(-1))
            npg = ub.shape[1]
            order = ub.argsort(dim=-1, descending=True)
            pages_needed = (k + self.page - 1) // self.page
            mask = torch.zeros(Hkv, npg * self.page, dtype=torch.bool, device=dev)
            for g in range(Hkv):
                for p in order[g, :pages_needed]:
                    mask[g, p * self.page:(p + 1) * self.page] = True
            return mask[:, :n]
        raise ValueError(self.name)


def make_selector(cfg):
    kind, spec = cfg
    if kind == "oracle":
        return OracleSel()
    if kind == "codec":
        return CodecSel(spec)
    if kind == "index":
        return IndexSel(spec)
    if kind == "method":
        return MethodSel(spec)
    raise ValueError(kind)


@torch.no_grad()
def prefill(model, input_ids, n_ctx, obs_window=32, device="cuda"):
    ST.clear()
    ST.update(phase="prefill", n_ctx=n_ctx, obs_window=obs_window, ctxK={}, snap_imp={})
    ids = torch.tensor([input_ids[:-1]], dtype=torch.long, device=device)
    out = model(input_ids=ids, use_cache=True)
    ctxK = dict(ST["ctxK"]); snap_imp = dict(ST["snap_imp"])
    ST["phase"] = "off"
    return out.past_key_values, ctxK, snap_imp


def _clone_cache(past):
    import copy
    try:
        from transformers.cache_utils import DynamicCache
        new = DynamicCache()
        for li in range(len(past.layers)):
            new.update(past.layers[li].keys.clone(), past.layers[li].values.clone(), li)
        return new
    except (AttributeError, TypeError):
        return copy.deepcopy(past)


@torch.no_grad()
def decode(model, tok, past, input_ids, selector, k, n_ctx, snap_imp,
           max_new=32, n_sink=4, window=16, device="cuda", h2o=False):
    ST.clear()
    ST.update(phase="decode", n_ctx=n_ctx, k=k, n_sink=n_sink, window=window,
              selector=selector, snap_imp=snap_imp,
              h2o_acc=({} if h2o else None))
    cache = _clone_cache(past)
    out_ids = []
    tok_id = int(input_ids[-1])
    pos = len(input_ids) - 1
    for _ in range(max_new):
        ids = torch.tensor([[tok_id]], dtype=torch.long, device=device)
        o = model(input_ids=ids, past_key_values=cache, use_cache=True,
                  cache_position=torch.tensor([pos], device=device))
        tok_id = int(o.logits[0, -1].argmax())
        if tok_id == tok.eos_token_id:
            break
        out_ids.append(tok_id)
        pos += 1
    ST["phase"] = "off"
    return tok.decode(out_ids, skip_special_tokens=True)


def score_answer(kind, answer, gen):
    g = gen.lower()
    if isinstance(answer, (list, tuple)):
        hits = sum(1 for a in answer if str(a).lower() in g)
        prec_base = max(len(answer), 1)
        rec = hits / max(len(answer), 1)
        return rec, rec
    a = str(answer).lower().strip()
    em = 1.0 if a in g else 0.0
    return em, em
