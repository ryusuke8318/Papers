"""results/main_*.json から、docs/tables.md と図(docs/*.svg)と、README 用の数値(results/summary.json)を作る。

  python latent_mini/analyze.py [--tag main]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
DOCS = HERE.parent / "docs"
sys.path.insert(0, str(HERE.parent / "src"))
import latent_core as lc  # noqa: E402

ORDER = ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Qwen2.5-14B"]
PARAMS = {"Qwen2.5-0.5B": 0.5, "Qwen2.5-1.5B": 1.5, "Qwen2.5-3B": 3.1, "Qwen2.5-7B": 7.6, "Qwen2.5-14B": 14.7}
NB = 1000


def load(tag: str) -> dict[str, dict]:
    out = {}
    for p in sorted((HERE / "results").glob(f"{tag}_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        key = d["model"].split("/")[-1] + ("_random" if d.get("random_init") else "")
        out[key] = d
    return out


def flags_of(rows: list[dict]) -> dict[str, list[list[bool]]]:
    f = {"ent": [], "rel": [], "s2": [], "ss_ent": [], "ss_rel": []}
    for r in rows:
        a = [x > y for x, y in zip(r["ent2"], r["ent_ent"])]
        b = [x > y for x, y in zip(r["ent2"], r["ent_rel"])]
        c = [lc.second_hop_success(v) for v in r["dot"]]
        f["ent"].append(a); f["rel"].append(b); f["s2"].append(c)
        f["ss_ent"].append([x and y for x, y in zip(a, c)])
        f["ss_rel"].append([x and y for x, y in zip(b, c)])
    return f


def fmt(m, lo, hi, pct=True):
    k = 100 if pct else 1
    d = 1 if pct else 4
    return f"{m * k:.{d}f} [{lo * k:.{d}f}, {hi * k:.{d}f}]"


def stat_max(flags, nb=NB):
    """論文流: 層ごとの相対頻度の最大値(選択バイアスあり)と、その層での区間。"""
    fr = lc.per_layer_frequency(flags)
    layer = lc.argmax_layer(fr)
    vals = [1.0 if f[layer] else 0.0 for f in flags]
    return layer, lc.bootstrap_ci(vals, n_boot=nb)


def common_split(uids: list[int]):
    order = sorted(uids)
    sel, ev = lc.split_half_ids(len(order), seed=0)
    sel_u, ev_u = {order[i] for i in sel}, {order[i] for i in ev}
    return sel_u, ev_u


def analyze(tag: str) -> dict:
    res = load(tag)
    models = [m for m in ORDER if m in res] + [m for m in res if m.endswith("_random")]
    S: dict = {"models": {}}
    common = None
    for m in models:
        common = {r["uid"] for r in res[m]["rows"]} if common is None else common & {r["uid"] for r in res[m]["rows"]}
    sel_u, ev_u = common_split(sorted(common))
    S["n_common"] = len(common)
    for m in models:
        d = res[m]
        rows = [r for r in d["rows"] if r["uid"] in common]
        fl = flags_of(rows)
        sel = [i for i, r in enumerate(rows) if r["uid"] in sel_u]
        ev = [i for i, r in enumerate(rows) if r["uid"] in ev_u]
        nl = d["n_layers"] - 1
        o = {"n": len(rows), "n_layers": d["n_layers"], "skipped": d["skipped_token_mismatch"],
             "sec_run": d["sec_run"], "sec_load": d["sec_load"], "curves": {}, "max": {}, "held": {}, "heldvals": {}}
        for k, f in fl.items():
            o["curves"][k] = lc.per_layer_frequency(f)
            layer, (mm, lo, hi) = stat_max(f)
            o["max"][k] = {"layer": layer, "depth": layer / nl, "m": mm, "lo": lo, "hi": hi}
            hl, hv = lc.select_layer(f, sel, ev)
            hm, hlo, hhi = lc.bootstrap_ci(hv, n_boot=NB)
            o["held"][k] = {"layer": hl, "depth": hl / nl, "m": hm, "lo": hlo, "hi": hhi}
            o["heldvals"][k] = dict(zip([rows[i]["uid"] for i in ev], hv))
        # 有限ステップの確認
        st = {}
        for l in d["step_layers"]:
            g = [r["step"][str(l)] for r in rows]
            rn = [r["rnd"][str(l)] for r in rows]
            agree = [1.0 if (r["dot"][l] > 0) == (r["step"][str(l)] > 0) else 0.0 for r in rows]
            st[str(l)] = {
                "depth": l / nl,
                "pos_grad": lc.bootstrap_ci([1.0 if v > 0 else 0.0 for v in g], n_boot=NB),
                "pos_rand": lc.bootstrap_ci([1.0 if v > 0 else 0.0 for v in rn], n_boot=NB),
                "mean_grad": lc.bootstrap_ci(g, n_boot=NB), "mean_rand": lc.bootstrap_ci(rn, n_boot=NB),
                "sign_agree": lc.bootstrap_ci(agree, n_boot=NB),
                "dot_pos": lc.bootstrap_ci([1.0 if r["dot"][l] > 0 else 0.0 for r in rows], n_boot=NB),
            }
        o["step"] = st
        # 正解率と一貫性
        acc = {}
        for k in ("hit_one", "hit_two", "hit_bridge_given", "hit_both_given"):
            acc[k] = lc.bootstrap_ci([1.0 if r[k] else 0.0 for r in rows], n_boot=NB)
        one_ok = [r for r in rows if r["hit_one"]]
        acc["two_given_one"] = lc.bootstrap_ci([1.0 if r["hit_two"] else 0.0 for r in one_ok], n_boot=NB)
        acc["bridge_given_given_one"] = lc.bootstrap_ci([1.0 if r["hit_bridge_given"] else 0.0 for r in one_ok], n_boot=NB)
        acc["n_one_ok"] = len(one_ok)
        for k in ("cnst", "cnst_bridge_given", "cnst_both_given"):
            acc[k] = lc.bootstrap_ci([r[k] for r in rows], n_boot=NB)
        o["acc"] = acc
        # 型ごと
        rows_t = [{"type": r["type"], "ent": fl["ent"][i], "rel": fl["rel"][i], "s2": fl["s2"][i], "ss_ent": fl["ss_ent"][i], "ss_rel": fl["ss_rel"][i]} for i, r in enumerate(rows)]
        o["types"] = {k: lc.type_summary(rows_t, flag=k, n_boot=300) for k in ("ent", "rel", "s2", "ss_ent", "ss_rel")}
        o["types_above"] = {k: lc.count_types_above(v, 0.64 if k.startswith("ss") else 0.8) for k, v in o["types"].items()}
        o["types_lo_above"] = {k: sum(1 for v in o["types"][k].values() if v["lo"] > (0.25 if k.startswith("ss") else 0.5)) for k in o["types"]}
        S["models"][m] = o
    # モデル間の差(対応あり、層は半分で選んだものを残りで評価)
    S["scale"] = {}
    if "Qwen2.5-0.5B" in S["models"]:
        big = [m for m in ORDER if m in S["models"]][-1]
        S["scale"]["big"] = big
        for k in ("ent", "rel", "s2", "ss_ent", "ss_rel"):
            a, b = S["models"][big]["heldvals"][k], S["models"]["Qwen2.5-0.5B"]["heldvals"][k]
            us = sorted(set(a) & set(b))
            S["scale"][k] = lc.paired_diff_ci([a[u] for u in us], [b[u] for u in us], n_boot=2000)
    for m in S["models"]:
        S["models"][m].pop("heldvals")
    return S


def tables(S: dict) -> str:
    L = ["# 表(`latent_mini/analyze.py` が `results/main_*.json` から生成)", "",
         f"全モデル共通の質問数: {S['n_common']}(トークン境界が合わない質問を除いた、全モデルに共通のもの)。区間は質問に関する 95% ブートストラップ区間(1,000 回)。基準は RQ1・RQ2 が 0.5、RQ1&2 が 0.25。", ""]
    ms = list(S["models"])
    names = {"ent": "RQ1 entity 置換", "rel": "RQ1 relation 置換", "s2": "RQ2", "ss_ent": "RQ1&2 (entity)", "ss_rel": "RQ1&2 (relation)"}
    for kind, title in (("max", "層ごとの相対頻度の最大値(論文流。最大の層を選ぶので、上に偏る)"), ("held", "層を半分の質問で選び、残り半分で測った値(選択バイアスなし)")):
        L += [f"## {title}", "", "頻度 % [95% 区間] (層 / 全 L-1 層のうちの位置)", "", "| モデル | " + " | ".join(names.values()) + " |", "|---|" + "---|" * len(names)]
        for m in ms:
            row = [m]
            for k in names:
                v = S["models"][m][kind][k]
                row.append(f"{fmt(v['m'], v['lo'], v['hi'])} (L{v['layer']}, {v['depth']:.2f})")
            L.append("| " + " | ".join(row) + " |")
        L.append("")
    if S["scale"]:
        L += [f"## 規模の傾向(0.5B -> {S['scale']['big']}、残り半分での差、対応あり、% ポイント)", "", "| 指標 | 差 [95% 区間] |", "|---|---|"]
        for k, n in names.items():
            m, lo, hi = S["scale"][k]
            L.append(f"| {n} | {fmt(m, lo, hi)} |")
        L.append("")
    L += ["## 型ごとの結果で、最大層の頻度が閾値を超えた型の数(閾値: RQ1・RQ2 は 0.8、RQ1&2 は論文と同じ 0.8² = 0.64。n は型ごとに 30)", "",
          "| モデル | RQ1 entity | RQ1 relation | RQ2 | RQ1&2 (entity) | RQ1&2 (relation) |", "|---|---|---|---|---|---|"]
    for m in ms:
        a = S["models"][m]["types_above"]
        L.append(f"| {m} | " + " | ".join(str(a[k]) for k in names) + " |")
    L += ["", "区間の下限が基準(RQ1・RQ2 は 0.5、RQ1&2 は 0.25)を超えた型の数(最大層での選択バイアスの影響を受ける)", "",
          "| モデル | RQ1 entity | RQ1 relation | RQ2 | RQ1&2 (entity) | RQ1&2 (relation) |", "|---|---|---|---|---|---|"]
    for m in ms:
        a = S["models"][m]["types_lo_above"]
        L.append(f"| {m} | " + " | ".join(str(a[k]) for k in names) + " |")
    L.append("")
    L += ["## 有限のステップでの確認(x_l を ‖x_l‖ の 5% だけ ∇ENTREC の向きに動かしたときの CNSTSCORE の変化)", "",
          "「勾配の符号と一致」は、微分の符号(<∇CNST, ∇ENTREC> の正負)と、実際の変化の符号が同じ質問の割合。「ランダム向き」は同じ大きさの無作為な向き。", "",
          "| モデル | 層 (深さ) | 微分が正 % | 変化が正 % (勾配の向き) | 変化が正 % (ランダム向き) | 平均変化 (勾配の向き) | 平均変化 (ランダム向き) | 符号一致 % |", "|---|---|---|---|---|---|---|---|"]
    for m in ms:
        for l, v in S["models"][m]["step"].items():
            L.append(f"| {m} | L{l} ({v['depth']:.2f}) | {fmt(*v['dot_pos'])} | {fmt(*v['pos_grad'])} | {fmt(*v['pos_rand'])} | {fmt(*v['mean_grad'], pct=False)} | {fmt(*v['mean_rand'], pct=False)} | {fmt(*v['sign_agree'])} |")
    L += ["", "## 正解率(最初のトークンの top-1)と一貫性", "",
          "| モデル | 一段 % | 二段 % | 一段が正解のうち二段も正解 % | 橋渡しを文脈で与えた % | 両方の事実を文脈で与えた % | CNSTSCORE 二段 | 同 橋渡しを与えた | 同 両方を与えた |", "|---|---|---|---|---|---|---|---|---|"]
    for m in ms:
        a = S["models"][m]["acc"]
        L.append(f"| {m} | {fmt(*a['hit_one'])} | {fmt(*a['hit_two'])} | {fmt(*a['two_given_one'])} (n={a['n_one_ok']}) | {fmt(*a['hit_bridge_given'])} | {fmt(*a['hit_both_given'])} | "
                 f"{fmt(*a['cnst'], pct=False)} | {fmt(*a['cnst_bridge_given'], pct=False)} | {fmt(*a['cnst_both_given'], pct=False)} |")
    L.append("")
    # 型ごとの詳細は最大のモデルだけ
    big = [m for m in ms if not m.endswith("_random")][-1]
    L += [f"## 型ごとの最大層の頻度({big}。% [95% 区間]。n = その型の質問数)", "",
          "| 型 | n | RQ1 entity | RQ1 relation | RQ2 | RQ1&2 (entity) |", "|---|---|---|---|---|---|"]
    T = S["models"][big]["types"]
    for t in sorted(T["ent"], key=lambda t: -T["ss_ent"][t]["freq"]):
        L.append(f"| {t} | {T['ent'][t]['n']} | " + " | ".join(f"{fmt(T[k][t]['freq'], T[k][t]['lo'], T[k][t]['hi'])}" for k in ("ent", "rel", "s2", "ss_ent")) + " |")
    L.append("")
    return "\n".join(L)


def figures(S: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "axes.unicode_minus": False})
    ms = [m for m in S["models"] if not m.endswith("_random")]
    cols = ["#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for a, (k, t, base) in zip(ax, (("ent", "RQ1 (entity substitution)", 0.5), ("s2", "RQ2", 0.5), ("ss_ent", "RQ1&2 (entity)", 0.25))):
        for c, m in zip(cols, ms):
            cv = S["models"][m]["curves"][k]
            a.plot([i / (len(cv) - 1) for i in range(len(cv))], cv, color=c, label=m.replace("Qwen2.5-", ""), lw=1.6)
        if "Qwen2.5-0.5B_random" in S["models"]:
            cv = S["models"]["Qwen2.5-0.5B_random"]["curves"][k]
            a.plot([i / (len(cv) - 1) for i in range(len(cv))], cv, color="#888", ls=":", label="0.5B random init")
        a.axhline(base, color="#c44", ls="--", lw=0.8)
        a.set_title(t, fontsize=10); a.set_xlabel("depth (layer / (L-1))"); a.set_ylim(0, 1)
    ax[0].set_ylabel("relative frequency"); ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(DOCS / "layers.svg"); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    xs = [PARAMS[m] for m in ms]
    for a, (k, t, base) in zip(ax, (("ent", "RQ1 (entity substitution)", 0.5), ("s2", "RQ2", 0.5), ("ss_ent", "RQ1&2 (entity)", 0.25))):
        for kind, mk, off in (("max", "o", 0.0), ("held", "s", 1.03)):
            y = [S["models"][m][kind][k]["m"] for m in ms]
            lo = [S["models"][m][kind][k]["m"] - S["models"][m][kind][k]["lo"] for m in ms]
            hi = [S["models"][m][kind][k]["hi"] - S["models"][m][kind][k]["m"] for m in ms]
            a.errorbar([x * (off or 1) for x in xs], y, yerr=[lo, hi], fmt=mk + "-", capsize=3, ms=4, lw=1,
                       label="max over layers" if kind == "max" else "layer chosen on half, measured on the other half")
        a.axhline(base, color="#c44", ls="--", lw=0.8)
        a.set_xscale("log"); a.set_xticks(xs); a.set_xticklabels([f"{x:g}B" for x in xs]); a.set_ylim(0.2, 1)
        a.set_title(t, fontsize=10); a.set_xlabel("model size (Qwen2.5)")
    ax[0].set_ylabel("relative frequency"); ax[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(DOCS / "scale.svg"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    S = analyze(a.tag)
    DOCS.mkdir(exist_ok=True)
    (DOCS / "tables.md").write_text(tables(S), encoding="utf-8")
    (HERE / "results" / "summary.json").write_text(json.dumps(S, ensure_ascii=False), encoding="utf-8")
    figures(S)
    print("ok", list(S["models"]))


if __name__ == "__main__":
    main()
