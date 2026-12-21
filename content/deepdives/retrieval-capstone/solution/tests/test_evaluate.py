from desk.evaluate import (bootstrap_ci, kappa, mrr, ndcg_at_k, paired_bootstrap, recall_at_k,
                           slice_table)


def test_rank_metrics_on_one_list():
    ranked = ["x", "b", "a"]
    assert recall_at_k(ranked, "a", 3) == 1.0 and recall_at_k(ranked, "a", 2) == 0.0
    assert mrr(ranked, "a") == 1 / 3 and mrr(ranked, "x") == 1.0
    assert ndcg_at_k(ranked, {"a": 1}, 3) < ndcg_at_k(["a", "b", "x"], {"a": 1}, 3)


def test_bootstrap_interval_brackets_the_mean():
    v = [0, 1, 1, 0, 1, 1, 0, 1]
    m, lo, hi = bootstrap_ci(v, seed=1)
    assert lo <= m <= hi
    assert lo < hi


def test_paired_bootstrap_sees_a_consistent_gain():
    a = [1.0] * 30
    b = [0.0] * 30
    d, lo, _ = paired_bootstrap(a, b)
    assert d == 1.0 and lo > 0
    d2, lo2, hi2 = paired_bootstrap(b, a)
    assert d2 == -1.0 and hi2 < 0


def test_slice_table_groups_and_counts():
    rows = [dict(segment="free", r=0.0), dict(segment="free", r=1.0), dict(segment="paid", r=1.0)]
    t = slice_table(rows, "segment", "r")
    assert t["free"] == (2, 0.5) and t["paid"] == (1, 1.0)


def test_kappa_endpoints():
    assert kappa([1, 2, 3], [1, 2, 3]) == 1.0
    assert kappa([1, 1, 1], [2, 2, 2]) == 0.0
