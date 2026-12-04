import math
import random

import pytest

import latent_core as lc

MU_SINGER = "the singer of ‘{}’"
R2_MOTHER = "The mother of {} is"
R2_BORN = "{} was born in the city of"


# ---- プロンプトの組み立て
def test_fill_requires_single_slot():
    assert lc.fill("a {} b", "X") == "a X b"
    with pytest.raises(ValueError):
        lc.fill("no slot", "X")
    with pytest.raises(ValueError):
        lc.fill("{} {}", "X")


def test_mention():
    assert lc.mention(MU_SINGER, "Superstition") == "the singer of ‘Superstition’"


def test_two_hop_prompt_mid_sentence_template():
    assert lc.two_hop_prompt(MU_SINGER, "Superstition", R2_MOTHER) == "The mother of the singer of ‘Superstition’ is"


def test_two_hop_prompt_sentence_start_template_is_capitalized():
    assert lc.two_hop_prompt("the author of the novel {}", "Nineteen Eighty-Four", R2_BORN) == \
        "The author of the novel Nineteen Eighty-Four was born in the city of"


def test_one_hop_prompt():
    assert lc.one_hop_prompt("Stevie Wonder", R2_MOTHER) == "The mother of Stevie Wonder is"
    assert lc.one_hop_prompt("George Orwell", R2_BORN) == "George Orwell was born in the city of"


def test_capitalize_first_keeps_rest():
    assert lc.capitalize_first("iPhone maker") == "IPhone maker"
    assert lc.capitalize_first("") == ""


def test_cut_at_mention():
    assert lc.cut_at_mention(MU_SINGER, "Superstition", R2_MOTHER) == "The mother of the singer of ‘Superstition’"
    assert lc.cut_at_mention("the author of the novel {}", "X", R2_BORN) == "The author of the novel X"


def test_cut_is_prefix_of_two_hop():
    for r2 in (R2_MOTHER, R2_BORN):
        two = lc.two_hop_prompt(MU_SINGER, "Thriller", r2)
        assert two.startswith(lc.cut_at_mention(MU_SINGER, "Thriller", r2))


def test_substitute_entity_same_type_and_different_bridge():
    rows = [{"e1": "a", "e2": "A"}, {"e1": "b", "e2": "B"}, {"e1": "c", "e2": "A"}]
    rng = random.Random(0)
    for _ in range(20):
        sub = lc.substitute_entity(rows, rows[0], rng)
        assert sub["e2"] != "A" and sub["e1"] != "a"


def test_substitute_entity_no_candidate():
    rows = [{"e1": "a", "e2": "A"}]
    with pytest.raises(ValueError):
        lc.substitute_entity(rows, rows[0], random.Random(0))


def test_substitute_relation_picks_from_candidates():
    c = ["a plagiarist of ‘{}’", "the editor of ‘{}’"]
    assert lc.substitute_relation(c, random.Random(1)) in c


def test_find_prefix_end():
    assert lc.find_prefix_end([1, 2, 3, 4], [1, 2, 3]) == 2
    assert lc.find_prefix_end([1, 2, 3, 4], [1, 2, 9]) is None
    assert lc.find_prefix_end([1, 2], [1, 2, 3]) is None
    assert lc.find_prefix_end([1, 2], []) is None


# ---- 指標
def test_log_softmax_normalizes():
    ls = lc.log_softmax([1.0, 2.0, 3.0])
    assert math.isclose(sum(math.exp(x) for x in ls), 1.0)
    assert lc.log_softmax([1000.0, 1000.0]) == pytest.approx([math.log(0.5)] * 2)


def test_entrec_reads_log_prob_of_token():
    logits = [0.0, 0.0, 0.0, 0.0]
    assert lc.entrec(logits, 2) == pytest.approx(math.log(0.25))
    assert lc.entrec([5.0, 0.0], 0) > lc.entrec([5.0, 0.0], 1)


def test_cnst_symmetric_and_maximal_for_same_one_hot_like():
    p, q = [0.7, 0.2, 0.1], [0.1, 0.3, 0.6]
    assert lc.cnst_score(p, q) == pytest.approx(lc.cnst_score(q, p))
    assert lc.cnst_score(p, p) > lc.cnst_score(p, q)


def test_cnst_formula_by_hand():
    p2, p1 = [0.5, 0.5], [0.9, 0.1]
    expect = 0.5 * (0.9 * math.log(0.5) + 0.1 * math.log(0.5)) + 0.5 * (0.5 * math.log(0.9) + 0.5 * math.log(0.1))
    assert lc.cnst_score(p2, p1) == pytest.approx(expect)


def test_cnst_length_mismatch():
    with pytest.raises(ValueError):
        lc.cnst_score([1.0], [0.5, 0.5])


def test_cnst_does_not_blow_up_on_zero_prob():
    assert math.isfinite(lc.cnst_score([1.0, 0.0], [0.0, 1.0]))


def test_cnst_is_negative_entropy_for_identical_distributions():
    p = [0.25, 0.25, 0.5]
    h = -sum(x * math.log(x) for x in p)
    assert lc.cnst_score(p, p) == pytest.approx(-h)


def test_second_hop_success_sign():
    assert lc.second_hop_success(0.1) and not lc.second_hop_success(0.0) and not lc.second_hop_success(-1.0)


def test_dot():
    assert lc.dot([1, 2, 3], [4, 5, 6]) == 32


def test_first_hop_success_strict():
    assert lc.first_hop_success(-1.0, -2.0)
    assert not lc.first_hop_success(-2.0, -2.0)


def test_classify():
    assert [lc.classify(a, b) for a in (True, False) for b in (True, False)] == ["SS", "SF", "FS", "FF"]


def test_top1_hit():
    assert lc.top1_hit([0.1, 0.9, 0.0], [1, 2])
    assert not lc.top1_hit([0.1, 0.9, 0.0], [0, 2])


# ---- 集計
def test_bootstrap_ci_contains_mean_and_is_deterministic():
    v = [1.0] * 30 + [0.0] * 70
    m, lo, hi = lc.bootstrap_ci(v, n_boot=500, seed=1)
    assert m == pytest.approx(0.3) and lo < m < hi
    assert lc.bootstrap_ci(v, n_boot=500, seed=1) == (m, lo, hi)


def test_bootstrap_ci_degenerate():
    m, lo, hi = lc.bootstrap_ci([1.0] * 10, n_boot=100)
    assert (m, lo, hi) == (1.0, 1.0, 1.0)
    assert math.isnan(lc.bootstrap_ci([])[0])


def test_ci_width_shrinks_with_n():
    rng = random.Random(0)
    small = [float(rng.random() < 0.6) for _ in range(40)]
    large = [float(rng.random() < 0.6) for _ in range(4000)]
    w = lambda v: (lambda t: t[2] - t[1])(lc.bootstrap_ci(v, n_boot=500))
    assert w(large) < w(small)


def test_judge():
    assert lc.judge(0.55, 0.7) == "上"
    assert lc.judge(0.2, 0.45) == "下"
    assert lc.judge(0.45, 0.55) == "差なし"
    assert lc.judge(0.2, 0.3, baseline=0.25) == "差なし"


def test_per_layer_frequency_and_argmax():
    flags = [[True, False, True], [True, True, True], [False, False, True], [True, False, False]]
    f = lc.per_layer_frequency(flags)
    assert f == [0.75, 0.25, 0.75]
    assert lc.argmax_layer(f) == 2     # 同値は深い層
    assert lc.per_layer_frequency([]) == []


def test_split_half_disjoint_and_complete():
    a, b = lc.split_half_ids(11, seed=3)
    assert set(a).isdisjoint(b) and sorted(a + b) == list(range(11))


def test_select_layer_on_half_picks_informative_layer():
    rng = random.Random(0)
    flags = [[rng.random() < 0.5, rng.random() < 0.9, rng.random() < 0.5] for _ in range(400)]
    layer, freq, vals = lc.select_layer_on_half(flags)
    assert layer == 1 and 0.8 < freq < 1.0 and len(vals) == 200


def test_selection_bias_on_pure_noise():
    # 純粋な雑音でも、層ごとの最大値は 0.5 を超える(最大層の選択バイアス)。半分で選んで残りで測ると 0.5 付近に戻る。
    rng = random.Random(0)
    flags = [[rng.random() < 0.5 for _ in range(30)] for _ in range(200)]
    mx = max(lc.per_layer_frequency(flags))
    _, held, _ = lc.select_layer_on_half(flags)
    assert mx > 0.55 and abs(held - 0.5) < 0.1


def test_cap_per_type():
    rows = [{"type": "a", "i": i} for i in range(10)] + [{"type": "b", "i": i} for i in range(3)]
    out = lc.cap_per_type(rows, 4, seed=0)
    assert sum(r["type"] == "a" for r in out) == 4 and sum(r["type"] == "b" for r in out) == 3
    assert lc.cap_per_type(rows, 4, seed=0) == out


def test_type_summary_and_count_above():
    rows = [{"type": "x", "s1_ent": [False, True]} for _ in range(9)] + [{"type": "x", "s1_ent": [False, False]}]
    rows += [{"type": "y", "s1_ent": [True, False]} for _ in range(5)] + [{"type": "y", "s1_ent": [False, False]} for _ in range(5)]
    s = lc.type_summary(rows, n_boot=100)
    assert s["x"]["layer"] == 1 and s["x"]["freq"] == pytest.approx(0.9)
    assert s["y"]["freq"] == pytest.approx(0.5)
    assert lc.count_types_above(s, 0.8) == 1


def test_select_layer_explicit_split():
    flags = [[True, False], [True, False], [False, True], [False, True]]
    layer, vals = lc.select_layer(flags, [0, 1], [2, 3])
    assert layer == 0 and vals == [0.0, 0.0]


def test_paired_diff_ci():
    a = [1.0] * 80 + [0.0] * 20
    b = [1.0] * 50 + [0.0] * 50
    m, lo, hi = lc.paired_diff_ci(a, b, n_boot=500)
    assert m == pytest.approx(0.3) and lo > 0
    with pytest.raises(ValueError):
        lc.paired_diff_ci([1.0], [1.0, 0.0])
