"""ENTREC と CNSTSCORE の測定、勾配による介入(torch / transformers)。Modal 上で動かす(modal_app.py)。

質問ごとに、層 l = 0..L-2 について次を記録する。
  ent2[l]   ENTREC_l(e2, τ2H)        二段プロンプトの、言及の末尾の位置で読んだ橋渡しエンティティの対数確率
  ent_ent[l] 同 τ'2H(entity substitution)
  ent_rel[l] 同 τ'2H(relation substitution)
  dot[l]    <∇_{x_l} CNSTSCORE, ∇_{x_l} ENTREC>  = d/dα CNSTSCORE(x_l + α ∇ENTREC) の α=0 での微分(論文 6.2 節)
  step[l]   有限のステップ(‖x_l‖ の 5%)で x_l を ∇ENTREC の向きに動かしたときの CNSTSCORE の変化(3 つの層だけ)
  rnd[l]    同じ大きさのランダムな向きのときの変化(対照)
そのほか、一段・二段・文脈で橋渡しを与えたプロンプトの top-1 正解(最初のトークン)と、CNSTSCORE。
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import latent_core as lc  # noqa: E402


def load(name: str, dtype: str = "float32", random_init: bool = False):
    tok = AutoTokenizer.from_pretrained(name)
    dt = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    if random_init:
        from transformers import AutoConfig
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(name), dtype=dt)
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dt, device_map="cuda")
    model.eval().cuda()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


class Probe:
    def __init__(self, tok, model):
        self.tok, self.model = tok, model
        self.layers = model.model.layers
        self.L = len(self.layers)
        self.norm = model.model.norm
        self.WU = model.lm_head.weight          # [V, h]。バイアスは無い(論文も省いている)
        self._hooks: list = []

    # ---- フック
    def _clear(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    @staticmethod
    def _split(out):
        return (out[0], True) if isinstance(out, tuple) else (out, False)

    def _hook_capture(self, store: dict, pos: int | None):
        for l, layer in enumerate(self.layers):
            def fn(mod, inp, out, l=l):
                h, _ = self._split(out)
                store[l] = (h[0, pos] if pos is not None else h[0, -1]).detach()
            self._hooks.append(layer.register_forward_hook(fn))

    def _hook_delta(self, deltas: dict, pos: int):
        """位置 pos の層出力に deltas[l](要勾配)を足す。値は 0 のままなので順伝播は変わらず、勾配だけ取れる。"""
        for l, layer in enumerate(self.layers):
            def fn(mod, inp, out, l=l):
                h, is_t = self._split(out)
                h2 = h.clone()
                h2[:, pos, :] = h2[:, pos, :] + deltas[l]
                return (h2,) + tuple(out[1:]) if is_t else h2
            self._hooks.append(layer.register_forward_hook(fn))

    def _hook_patch(self, l: int, pos: int, vec: torch.Tensor):
        def fn(mod, inp, out):
            h, is_t = self._split(out)
            h2 = h.clone()
            h2[:, pos, :] = h2[:, pos, :] + vec
            return (h2,) + tuple(out[1:]) if is_t else h2
        self._hooks.append(self.layers[l].register_forward_hook(fn))

    # ---- 基本部品
    def ids(self, text: str) -> torch.Tensor:
        return self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()

    @torch.no_grad()
    def last_logits(self, text: str) -> torch.Tensor:
        return self.model(self.ids(text)).logits[0, -1].float()

    @torch.no_grad()
    def last_hidden_per_layer(self, text: str) -> torch.Tensor:
        """各層の出力の、最後のトークンの隠れ状態 [L, h](層 L-1 は最終の正規化の前の値)。"""
        store: dict = {}
        self._hook_capture(store, None)
        try:
            self.model(self.ids(text))
        finally:
            self._clear()
        return torch.stack([store[l] for l in range(self.L)]).float()

    def lens_logprob(self, x: torch.Tensor, idx: int) -> torch.Tensor:
        """x: [n, h] -> 各行の ENTREC(最終正規化 + アンエンベディング -> log_softmax -> idx)。"""
        logits = (self.norm(x.to(self.WU.dtype)) @ self.WU.T).float()
        return torch.log_softmax(logits, dim=-1)[:, idx]

    def first_token(self, word: str) -> int:
        return self.tok(" " + word, add_special_tokens=False).input_ids[0]

    # ---- 1 質問
    def run_one(self, r: dict, step_layers: list[int], step_frac: float = 0.05, gen: torch.Generator | None = None) -> dict | None:
        full = self.ids(r["two"])[0].tolist()
        pre = self.tok(r["cut"], add_special_tokens=False).input_ids
        pos = lc.find_prefix_end(full, pre)
        if pos is None or pos >= len(full) - 1:
            return None
        e2_tok = self.first_token(r["e2"])
        L, nl = self.L, self.L - 1

        # 一段プロンプトの分布(定数として扱う)
        lg1 = self.last_logits(r["one"])
        lp1 = torch.log_softmax(lg1, -1)
        p1 = lp1.exp()

        # 二段プロンプト: 各層の位置 pos に 0 の摂動を足し、CNSTSCORE の勾配を一度の逆伝播で全層ぶん取る
        deltas = {l: torch.zeros(self.WU.shape[1], device="cuda", dtype=self.WU.dtype, requires_grad=True) for l in range(L)}
        store: dict = {}
        self._hook_delta(deltas, pos)
        self._hook_capture(store, pos)      # 摂動を足したあとの値は、足す前と同じ(0 だから)。フックの順序で足す前後が変わらないよう、値は後で detach で読む
        try:
            with torch.enable_grad():
                lg2 = self.model(torch.tensor([full], device="cuda")).logits[0, -1].float()
                lp2 = torch.log_softmax(lg2, -1)
                p2 = lp2.exp()
                cnst = 0.5 * (p1 * lp2).sum() + 0.5 * (p2 * lp1).sum()
                cnst.backward()
        finally:
            self._clear()
        gc = torch.stack([deltas[l].grad.float() for l in range(nl)])          # [nl, h]
        xs = torch.stack([store[l] for l in range(nl)]).float()                 # [nl, h]

        # ENTREC とその勾配(各層の x_l を独立な葉にする)
        xl = xs.clone().requires_grad_(True)
        with torch.enable_grad():
            ent = self.lens_logprob(xl, e2_tok)
            ent.sum().backward()
        ge = xl.grad.float()
        dot = (gc * ge).sum(-1)
        cos = dot / (gc.norm(dim=-1) * ge.norm(dim=-1) + 1e-30)

        # 置換プロンプト後の ENTREC
        ent_sub = {}
        for key in ("cut_ent", "cut_rel"):
            h = self.last_hidden_per_layer(r[key])[:nl]
            with torch.no_grad():
                ent_sub[key] = self.lens_logprob(h, e2_tok).tolist()

        out = {
            "uid": r["uid"], "type": r["type"],
            "ent2": ent.detach().tolist(), "ent_ent": ent_sub["cut_ent"], "ent_rel": ent_sub["cut_rel"],
            "dot": dot.tolist(), "cos": cos.tolist(), "cnst": float(cnst),
        }

        # 有限のステップでの確認(ステップ後の CNSTSCORE を測り直す)
        step, rnd = {}, {}
        for l in step_layers:
            g = ge[l] / (ge[l].norm() + 1e-30) * (step_frac * xs[l].norm())
            rv = torch.randn(g.shape, generator=gen, device="cuda")
            rv = rv / rv.norm() * g.norm()
            for name, vec, dst in (("g", g, step), ("r", rv, rnd)):
                self._hook_patch(l, pos, vec.to(self.WU.dtype))
                try:
                    with torch.no_grad():
                        lgp = self.model(torch.tensor([full], device="cuda")).logits[0, -1].float()
                finally:
                    self._clear()
                lpp = torch.log_softmax(lgp, -1)
                c = 0.5 * (p1 * lpp).sum() + 0.5 * (lpp.exp() * lp1).sum()
                dst[str(l)] = float(c - cnst)
        out["step"], out["rnd"] = step, rnd

        # top-1 正解(最初のトークン)と、文脈で橋渡しを与えたときの CNSTSCORE
        ans = {self.first_token(a) for a in r["e3_aliases"]}
        out["hit_two"] = bool(int(lg2.argmax()) in ans)
        out["hit_one"] = bool(int(lg1.argmax()) in ans)
        for key in ("bridge_given", "both_given"):
            lg = self.last_logits(r[key])
            out["hit_" + key] = bool(int(lg.argmax()) in ans)
            lpg = torch.log_softmax(lg, -1)
            out["cnst_" + key] = float(0.5 * (p1 * lpg).sum() + 0.5 * (lpg.exp() * lp1).sum())
        return out


def run(model_name: str, rows: list[dict], dtype: str = "float32", random_init: bool = False, limit: int | None = None, log=print) -> dict:
    t0 = time.time()
    tok, model = load(model_name, dtype, random_init)
    pr = Probe(tok, model)
    t_load = time.time() - t0
    nl = pr.L - 1
    step_layers = sorted({int(nl * f) for f in (0.5, 0.75, 0.9)})
    gen = torch.Generator(device="cuda").manual_seed(0)
    out_rows, skipped = [], 0
    t1 = time.time()
    for i, r in enumerate(rows[:limit] if limit else rows):
        o = pr.run_one(r, step_layers, gen=gen)
        if o is None:
            skipped += 1
        else:
            out_rows.append(o)
        if (i + 1) % 200 == 0:
            log(f"{model_name} {i + 1}/{len(rows)} {time.time() - t1:.0f}s")
    return {
        "model": model_name, "dtype": dtype, "random_init": random_init, "n_layers": pr.L, "step_layers": step_layers,
        "n_rows": len(out_rows), "skipped_token_mismatch": skipped,
        "sec_load": round(t_load, 1), "sec_run": round(time.time() - t1, 1),
        "rows": out_rows,
    }


def compact(res: dict, nd: int = 4) -> dict:
    """JSON を小さくするため、浮動小数を丸める。"""
    def rd(v):
        if isinstance(v, float):
            return round(v, nd) if abs(v) > 1e-3 else float(f"{v:.3g}")
        if isinstance(v, list):
            return [rd(x) for x in v]
        if isinstance(v, dict):
            return {k: rd(x) for k, x in v.items()}
        return v
    return rd(res)


if __name__ == "__main__":
    a = json.loads(sys.argv[1])
    rows = [json.loads(l) for l in open(a["rows"], encoding="utf-8")]
    res = run(a["model"], rows, a.get("dtype", "float32"), a.get("random_init", False), a.get("limit"))
    Path(a["out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(a["out"]).write_text(json.dumps(compact(res)), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))
