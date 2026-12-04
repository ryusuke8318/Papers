"""TwoHopFact(Yang et al., 2024。HF の soheeyang/TwoHopFact)を取得し、型ごとに間引いたサンプルを JSONL にする。

  python latent_mini/data.py --cap 60 --out latent_mini/work/sample.jsonl

CSV には、二段・一段のプロンプトのほか、言及の末尾で切った接頭辞と、entity / relation substitution 後の接頭辞、
言い換え(CoT 風)のプロンプトが入っている。ここでは、それらを使う。二段・一段のプロンプトは、
src/latent_core.py のテンプレート合成で再構成でき、CSV と全件一致することを確認している(`--check`)。
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
import latent_core as lc  # noqa: E402

URL = "https://huggingface.co/datasets/soheeyang/TwoHopFact/resolve/main/TwoHopFact.csv"
CSV_PATH = HERE / "work" / "TwoHopFact.csv"


def download(path: Path = CSV_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    return path


def read_rows(path: Path = CSV_PATH) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def to_record(r: dict) -> dict:
    aliases = ast.literal_eval(r["e3.aliases"])
    e3_all = sorted({a for grp in aliases for a in grp} | {r["e3.value"]})
    return {
        "uid": int(r["uid"]),
        "type": r["fact_comp_type"],
        "e1": r["e1.value"], "e2": r["e2.value"], "e3": r["e3.value"], "e3_aliases": e3_all,
        "two": r["r2(r1(e1)).prompt"], "one": r["r2(e2).prompt"],
        "cut": r["r2(r1(e1)).subject_cut.prompt"],
        "cut_ent": r["r2(r1(e1')).subject_cut.prompt"],     # entity substitution(同じ型の別の e1')
        "cut_rel": r["r2(r1'(e1)).subject_cut.prompt"],     # relation substitution(別の r1')
        "bridge_given": r["cot.r1(e1).prompt"],             # 橋渡しエンティティが文脈で与えられる
        "both_given": r["cot.r1(e1).r2(e2).prompt"],        # 両方の事実が文脈で与えられる
    }


def check_composition(rows: list[dict]) -> dict:
    ok2 = ok1 = okc = 0
    for r in rows:
        ok2 += lc.two_hop_prompt(r["mu.template"], r["e1.value"], r["r2.template"]) == r["r2(r1(e1)).prompt"]
        ok1 += lc.one_hop_prompt(r["e2.value"], r["r2.template"]) == r["r2(e2).prompt"]
        okc += lc.cut_at_mention(r["mu.template"], r["e1.value"], r["r2.template"]) == r["r2(r1(e1)).subject_cut.prompt"]
    return {"n": len(rows), "two_hop_match": ok2, "one_hop_match": ok1, "cut_match": okc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "work" / "sample.jsonl"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    rows = read_rows(download())
    if a.check:
        print(json.dumps(check_composition(rows)))
    recs = [to_record(r) for r in rows]
    recs = lc.cap_per_type(recs, a.cap, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"rows_total": len(rows), "sampled": len(recs), "types": len({r['type'] for r in recs})}))


if __name__ == "__main__":
    main()
