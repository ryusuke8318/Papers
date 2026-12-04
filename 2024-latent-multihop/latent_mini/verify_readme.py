"""README の数値を、results/*.json から独立に計算し直して照合する。

  python latent_mini/analyze.py   # summary.json と docs/tables.md を作る
  python latent_mini/verify_readme.py

(1) results/main_*.json の生データから、最大層の頻度・正解率の点推定を再計算し、summary.json と一致するか確認する。
(2) README に書いた区間つきの値(summary.json から整形)が、README に文字列としてあるか確認する。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
import latent_core as lc  # noqa: E402

S = json.loads((HERE / "results" / "summary.json").read_text(encoding="utf-8"))
README = (HERE.parent / "README.md").read_text(encoding="utf-8")
bad = []


def f1(t):
    m, lo, hi = t[:3]
    return f"{m * 100:.1f} [{lo * 100:.1f}, {hi * 100:.1f}]"


def f2(t):
    m, lo, hi = t[:3]
    return f"{m:.2f} [{lo:.2f}, {hi:.2f}]".replace("-", "−")


def f1d(t):
    m, lo, hi = t[:3]
    return "+%.1f [+%.1f, +%.1f]" % (m * 100, lo * 100, hi * 100)


def need(label, text):
    if text not in README:
        bad.append(f"{label}: {text!r} が README にない")


# (1) 生データからの再計算
names = {"Qwen2.5-0.5B": "0.5B", "Qwen2.5-1.5B": "1.5B", "Qwen2.5-3B": "3B", "Qwen2.5-7B": "7B", "Qwen2.5-14B": "14B", "Qwen2.5-0.5B_random": "0.5B ランダム初期化(対照)"}
common = None
raw = {}
for key in names:
    fn = HERE / "results" / f"main_{key.replace('_random', '')}{'_random' if key.endswith('_random') else ''}.json"
    d = json.loads(fn.read_text(encoding="utf-8"))
    raw[key] = d
    u = {r["uid"] for r in d["rows"]}
    common = u if common is None else common & u
for key, d in raw.items():
    rows = [r for r in d["rows"] if r["uid"] in common]
    assert d["skipped_token_mismatch"] == 0, key
    ent = [[a > b for a, b in zip(r["ent2"], r["ent_ent"])] for r in rows]
    s2 = [[x > 0 for x in r["dot"]] for r in rows]
    for lab, fl, k in (("ent", ent, "ent"), ("s2", s2, "s2")):
        fr = lc.per_layer_frequency(fl)
        mx = max(fr)
        if abs(mx - S["models"][key]["max"][k]["m"]) > 1e-9:
            bad.append(f"{key} {lab} max 不一致 {mx} vs {S['models'][key]['max'][k]['m']}")
    hit1 = sum(r["hit_one"] for r in rows) / len(rows)
    if abs(hit1 - S["models"][key]["acc"]["hit_one"][0]) > 1e-9:
        bad.append(f"{key} hit_one 不一致")
if len(common) != S["n_common"] or S["n_common"] != 1560:
    bad.append(f"n_common {len(common)} {S['n_common']}")

# (2) README の値
for key, lab in names.items():
    h = S["models"][key]["held"]
    row = " | ".join(f1((h[k]["m"], h[k]["lo"], h[k]["hi"])) for k in ("ent", "rel", "s2", "ss_ent", "ss_rel"))
    need(f"held {key}", f"| {lab} | {row} |")
    a = S["models"][key]["types_above"]
    need(f"types {key}", f"| {lab.replace('(対照)', '')} | " + " | ".join(str(a[k]) for k in ("ent", "rel", "s2", "ss_ent", "ss_rel")) + " |")
for key in ("Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Qwen2.5-14B"):
    ac = S["models"][key]["acc"]
    lab = names[key]
    need(f"acc {key}", f"| {lab} | {f1(ac['hit_one'])} | {f1(ac['hit_two'])} | {f1(ac['two_given_one'])} (n={ac['n_one_ok']}) | {f1(ac['hit_bridge_given'])} | {f1(ac['hit_both_given'])} |")
sc = S["scale"]
for k, lab in (("ent", "RQ1 entity"), ("rel", "RQ1 relation"), ("s2", "RQ2"), ("ss_ent", "RQ1&2 entity"), ("ss_rel", "RQ1&2 relation")):
    need(f"scale {k}", f"| {lab} | {f1d(sc[k])} |".replace("+-", "-"))
for model, k, tag in (("Qwen2.5-14B", "ent", "RQ1 entity"), ("Qwen2.5-14B", "s2", "RQ2"), ("Qwen2.5-14B", "ss_ent", "RQ1&2 entity")):
    m = S["models"][model]["max"][k]
    need(f"max14 {k}", f1((m["m"], m["lo"], m["hi"])))
for k in ("ent", "s2"):
    m = S["models"]["Qwen2.5-0.5B_random"]["max"][k]
    need(f"maxrand {k}", f1((m["m"], m["lo"], m["hi"])))
a14 = S["models"]["Qwen2.5-14B"]["acc"]
for k in ("cnst", "cnst_bridge_given", "cnst_both_given"):
    need(k, f2(a14[k]))
st = S["models"]["Qwen2.5-14B"]["step"]["35"]
need("step pos", f1(st["pos_grad"]))
need("step rnd", f1(st["pos_rand"]))
need("step mean", "%+.4f [%+.4f, %+.4f]" % tuple(st["mean_grad"][:3]))
st3 = S["models"]["Qwen2.5-3B"]["step"]["26"]
need("step 3B", "%+.4f [%+.4f, %+.4f]" % tuple(st3["mean_grad"][:3]))
ag = [v["sign_agree"][0] for m in list(names)[:5] for v in S["models"][m]["step"].values()]
need("agree min", f"{min(ag) * 100:.1f}")
need("agree max", f"{max(ag) * 100:.1f}")
agr = [v["sign_agree"][0] for v in S["models"]["Qwen2.5-0.5B_random"]["step"].values()]
need("agree rand", f"{min(agr) * 100:.1f}〜{max(agr) * 100:.1f}")
# 型ごと(14B)
T = S["models"]["Qwen2.5-14B"]["types"]["ss_ent"]
for t in ("capital of president's cntry", "anthem of capital's cntry", "anthem of president's cntry"):
    need(t, f"「{t}」{T[t]['freq'] * 100:.1f} [{T[t]['lo'] * 100:.1f}, {T[t]['hi'] * 100:.1f}]")
print("OK" if not bad else "\n".join(bad))
sys.exit(1 if bad else 0)
