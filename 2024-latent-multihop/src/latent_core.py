"""Do LLMs Latently Perform Multi-Hop Reasoning? の純 Python コア(標準ライブラリのみ)。

- 二段プロンプトの組み立て(橋渡しエンティティの記述的言及 + 第 2 関係のテンプレート)
- 記述的言及で切った接頭辞(ENTREC を読む位置)と、置換プロンプト(entity / relation substitution)
- ENTREC(ロジットレンズの対数確率)と CNSTSCORE(対称クロスエントロピー)の定義
- 介入の記録(勾配の内積の符号 = 第 2 ホップの成否)と、SS/FS/SF/FF の分類
- 相対頻度、ブートストラップ区間、型ごとの集計、層の選び方

テンソル計算(モデル、フック、勾配)は latent_mini/probe.py にあり、ここには置かない。
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Iterable, Sequence

# ---------------------------------------------------------------- プロンプトの組み立て


def fill(template: str, value: str) -> str:
    """'{}' を 1 つ含むテンプレートに値を入れる。"""
    if template.count("{}") != 1:
        raise ValueError(f"template needs exactly one '{{}}': {template!r}")
    return template.replace("{}", value)


def capitalize_first(s: str) -> str:
    """文頭の 1 文字だけ大文字にする(固有名詞の先頭を壊さないため、2 文字目以降は触らない)。"""
    return s[:1].upper() + s[1:]


def mention(mu_template: str, e1: str) -> str:
    """記述的言及 μ(r1(e1))。例: 'the singer of ‘{}’' + 'Superstition'。"""
    return fill(mu_template, e1)


def two_hop_prompt(mu_template: str, e1: str, r2_template: str) -> str:
    """二段プロンプト τ2H。r2_template は '{} was born in the city of' や 'The mother of {} is' の形。"""
    return capitalize_first_if_sentence_start(fill(r2_template, mention(mu_template, e1)), r2_template)


def one_hop_prompt(e2: str, r2_template: str) -> str:
    """一段プロンプト τ1H(言及を橋渡しエンティティの名前に置き換えたもの)。"""
    return capitalize_first_if_sentence_start(fill(r2_template, e2), r2_template)


def capitalize_first_if_sentence_start(prompt: str, r2_template: str) -> str:
    """テンプレートが '{}' で始まる場合だけ、文頭を大文字にする('the singer of X was ...' -> 'The singer of X was ...')。"""
    return capitalize_first(prompt) if r2_template.startswith("{}") else prompt


def cut_at_mention(mu_template: str, e1: str, r2_template: str) -> str:
    """ENTREC を読む位置までの接頭辞(二段プロンプトの、言及の末尾までの部分)。"""
    pre = r2_template.split("{}")[0]
    return capitalize_first_if_sentence_start(pre + mention(mu_template, e1), r2_template)


def substitute_entity(rows_same_type: Sequence[dict], row: dict, rng: random.Random) -> dict:
    """entity substitution: 同じ型の別の e1' を選ぶ(橋渡しエンティティが同じ行は除く)。"""
    cands = [r for r in rows_same_type if r["e2"] != row["e2"] and r["e1"] != row["e1"]]
    if not cands:
        raise ValueError("no substitution candidate")
    return rng.choice(cands)


def substitute_relation(candidate_templates: Sequence[str], rng: random.Random) -> str:
    """relation substitution: 候補の r1' の言及テンプレートから 1 つ選ぶ。"""
    return rng.choice(list(candidate_templates))


def find_prefix_end(full_ids: Sequence[int], prefix_ids: Sequence[int]) -> int | None:
    """prefix のトークン列が full の先頭と一致するなら、prefix の最後のトークンの位置を返す。一致しなければ None。

    BPE では、接頭辞の末尾と続きの単語の境界でトークン分割が変わることがある。その質問は捨てる。
    """
    n = len(prefix_ids)
    if n == 0 or n > len(full_ids):
        return None
    return n - 1 if list(full_ids[:n]) == list(prefix_ids) else None


# ---------------------------------------------------------------- 指標の定義


def log_softmax(logits: Sequence[float]) -> list[float]:
    m = max(logits)
    z = math.log(sum(math.exp(x - m) for x in logits)) + m
    return [x - z for x in logits]


def entrec(logits: Sequence[float], token_index: int) -> float:
    """ENTREC: 層 l の隠れ状態を(最終の正規化 + アンエンベディングで)語彙空間に射影したロジットから、
    橋渡しエンティティの最初のトークンの対数確率を読む。ロジットは呼び出し側が計算して渡す。"""
    return log_softmax(logits)[token_index]


def cnst_score(p2: Sequence[float], p1: Sequence[float], eps: float = 1e-12) -> float:
    """CNSTSCORE = -0.5 H(p2, p1) - 0.5 H(p1, p2)。H(Q, P) = -sum_i P_i log Q_i。確率分布 2 つの一貫性(高いほど似ている)。"""
    if len(p2) != len(p1):
        raise ValueError("length mismatch")
    h_q2_p1 = -sum(a * math.log(b + eps) for a, b in zip(p1, p2))   # H(Q=p2, P=p1)
    h_q1_p2 = -sum(a * math.log(b + eps) for a, b in zip(p2, p1))   # H(Q=p1, P=p2)
    return -0.5 * h_q2_p1 - 0.5 * h_q1_p2


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def second_hop_success(grad_cnst_dot_grad_entrec: float) -> bool:
    """d/dα CNSTSCORE(x + α ∇ENTREC) |α=0 = <∇CNST, ∇ENTREC>。正なら「リコールを上げると一貫性が上がる」(第 2 ホップの成功)。"""
    return grad_cnst_dot_grad_entrec > 0


def first_hop_success(entrec_two_hop: float, entrec_substituted: float) -> bool:
    """ENTREC(τ2H) > ENTREC(τ'2H) なら第 1 ホップの成功(同値は失敗に数える)。"""
    return entrec_two_hop > entrec_substituted


def classify(s1: bool, s2: bool) -> str:
    """RQ1 と RQ2 の成否の組: SS(両方成功 = 多段推論の証拠)、FS、SF、FF。"""
    return ("S" if s1 else "F") + ("S" if s2 else "F")


def top1_hit(logits: Sequence[float], answer_token_ids: Iterable[int]) -> bool:
    """次トークンの argmax が、正解候補の最初のトークンのどれかに一致するか。"""
    best = max(range(len(logits)), key=logits.__getitem__)
    return best in set(answer_token_ids)


# ---------------------------------------------------------------- 集計


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """平均と、パーセンタイル法の (1-alpha) 区間。0/1 の列なら相対頻度の区間になる。"""
    n = len(values)
    if n == 0:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    ms = []
    for _ in range(n_boot):
        ms.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    ms.sort()
    lo = ms[int(n_boot * alpha / 2)]
    hi = ms[min(n_boot - 1, int(n_boot * (1 - alpha / 2)))]
    return (sum(values) / n, lo, hi)


def judge(lo: float, hi: float, baseline: float = 0.5) -> str:
    """区間が基準値より上なら '上'、下なら '下'、またぐなら '差なし'(同等の証明ではない)。"""
    if lo > baseline:
        return "上"
    if hi < baseline:
        return "下"
    return "差なし"


def per_layer_frequency(flags_by_prompt: Sequence[Sequence[bool]]) -> list[float]:
    """flags_by_prompt[i][l] -> 層ごとの相対頻度。"""
    if not flags_by_prompt:
        return []
    n_layers = len(flags_by_prompt[0])
    n = len(flags_by_prompt)
    return [sum(1 for f in flags_by_prompt if f[l]) / n for l in range(n_layers)]


def argmax_layer(freqs: Sequence[float]) -> int:
    """最大の相対頻度の層(同値なら深い方)。論文は層ごとの最大値を報告する。"""
    best = max(freqs)
    return max(i for i, f in enumerate(freqs) if f == best)


def split_half_ids(n: int, seed: int = 0) -> tuple[list[int], list[int]]:
    """層の選択用と評価用に、質問を半分ずつに分ける(最大値の選択バイアスを避けるため)。"""
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return sorted(idx[: n // 2]), sorted(idx[n // 2:])


def select_layer_on_half(flags_by_prompt: Sequence[Sequence[bool]], seed: int = 0) -> tuple[int, float, list[float]]:
    """半分で最大の層を選び、残りの半分でその層の頻度を評価する。戻り値は (層, 評価半分での頻度, 評価半分の 0/1)。"""
    sel, ev = split_half_ids(len(flags_by_prompt), seed)
    freqs = per_layer_frequency([flags_by_prompt[i] for i in sel])
    layer = argmax_layer(freqs)
    vals = [1.0 if flags_by_prompt[i][layer] else 0.0 for i in ev]
    return layer, mean(vals), vals


def cap_per_type(rows: Sequence[dict], cap: int, seed: int = 0, key: str = "type") -> list[dict]:
    """型ごとに最大 cap 件を無作為に残す(元の順序は保つ)。"""
    by: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by[r[key]].append(i)
    rng = random.Random(seed)
    keep: set[int] = set()
    for t in sorted(by):
        ids = by[t][:]
        rng.shuffle(ids)
        keep.update(ids[:cap])
    return [r for i, r in enumerate(rows) if i in keep]


def group_by(rows: Sequence[dict], key: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        out[r[key]].append(r)
    return dict(out)


def type_summary(rows: Sequence[dict], layer_of: dict[str, int] | None = None, flag: str = "s1_ent", n_boot: int = 1000) -> dict[str, dict]:
    """型ごとの、最大層の頻度(論文流)と区間。rows[i][flag] は層ごとの bool のリスト。"""
    out = {}
    for t, rs in group_by(rows, "type").items():
        flags = [r[flag] for r in rs]
        freqs = per_layer_frequency(flags)
        layer = argmax_layer(freqs)
        vals = [1.0 if f[layer] else 0.0 for f in flags]
        m, lo, hi = bootstrap_ci(vals, n_boot=n_boot)
        out[t] = {"n": len(rs), "layer": layer, "freq": m, "lo": lo, "hi": hi}
    return out


def count_types_above(summary: dict[str, dict], threshold: float = 0.8) -> int:
    """最大層の頻度が threshold を超えた型の数(論文の「0.8 を超える型」)。"""
    return sum(1 for v in summary.values() if v["freq"] > threshold)


def select_layer(flags_by_prompt: Sequence[Sequence[bool]], sel_ids: Sequence[int], ev_ids: Sequence[int]) -> tuple[int, list[float]]:
    """sel_ids で最大の層を選び、ev_ids でのその層の 0/1 を返す(複数のモデルで同じ分割を使うための版)。"""
    freqs = per_layer_frequency([flags_by_prompt[i] for i in sel_ids])
    layer = argmax_layer(freqs)
    return layer, [1.0 if flags_by_prompt[i][layer] else 0.0 for i in ev_ids]


def paired_diff_ci(a: Sequence[float], b: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """同じ質問に対する 2 つの 0/1 列(または実数列)の平均の差 mean(a) - mean(b) と、対応ありブートストラップ区間。"""
    if len(a) != len(b):
        raise ValueError("length mismatch")
    return bootstrap_ci([x - y for x, y in zip(a, b)], n_boot=n_boot, alpha=alpha, seed=seed)
