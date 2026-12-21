import numpy as np

from desk.rank import ALS, PairwiseRanker, ndcg


def test_pairwise_ranker_learns_which_side_wins():
    r = PairwiseRanker(dim=3, epochs=200, lr=0.5)
    pairs = [(np.array([1.0, 0, 0]), np.array([0.0, 1, 0])) for _ in range(10)]
    r.fit(pairs)
    assert r.w[0] > r.w[1]
    assert r.score(np.array([1.0, 0, 0])) > r.score(np.array([0.0, 1, 0]))


def test_ndcg_matches_a_hand_computation():
    ranked = ["a", "b", "c"]
    gains = {"a": 1, "b": 0, "c": 1}
    dcg = 1 / np.log2(2) + 0 + 1 / np.log2(4)
    ideal = 1 / np.log2(2) + 1 / np.log2(3)
    assert abs(ndcg(ranked, gains, 3) - dcg / ideal) < 1e-12
    assert ndcg(["c", "a", "b"], gains, 3) > ndcg(ranked, gains, 3)


def test_als_learns_two_blocks():
    # two groups of users, each clicking its own group of items
    user_items = {f"u{i}": set(range(0, 3)) if i < 5 else set(range(3, 6)) for i in range(10)}
    m = ALS(factors=4, iters=20, reg=0.1, alpha=20, seed=3).fit(user_items, 6)
    rec = m.recommend("u0", k=3)
    assert len(set(rec) & {0, 1, 2}) >= 2
    assert m.recommend("unknown-user", k=3) == []
