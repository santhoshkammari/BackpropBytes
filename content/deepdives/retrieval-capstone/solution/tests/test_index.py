import numpy as np

from desk.index import BM25, IVF, LSA, rrf


DOCS = [
    "Refund a duplicate charge from the invoices page.",
    "Large files wait behind the sync rate limit; split the archive.",
    "Reset a lost MFA device with a recovery code.",
    "The CSV export uses UTF-8; open it with the right encoding.",
]


def test_bm25_ranks_the_exact_match_first():
    b = BM25(DOCS)
    assert b.rank("duplicate charge refund")[0] == 0
    assert b.rank("lost mfa recovery code")[0] == 2
    assert b.rank("banana", k=1) == [0]  # no term in the index: a stable, arbitrary order, never a crash


def test_lsa_is_deterministic_and_normalised():
    a, b = LSA(DOCS, dim=5), LSA(DOCS, dim=5)
    assert np.allclose(a.emb, b.emb)
    assert np.allclose(np.linalg.norm(a.emb, axis=1), 1.0)
    assert a.rank("sync rate limit archive")[0] == 1


def test_rrf_rewards_agreement_between_lists():
    fused = rrf([[1, 2, 3], [2, 1, 4]])
    assert fused[1] > fused[3]  # 1 and 2 are high in both lists, 3 in one
    assert fused[2] > fused[4]


def test_ivf_recall_rises_with_nprobe():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(4, 8)) * 4
    X = np.vstack([c + rng.normal(scale=0.3, size=(10, 8)) for c in centers])
    queries = [X[rng.integers(0, len(X))] for _ in range(20)]
    ivf = IVF(X, nlist=4, seed=1)
    low = ivf.recall(queries, k=3, nprobe=1)
    high = ivf.recall(queries, k=3, nprobe=4)
    assert high >= low
    assert high == 1.0


def test_ivf_quantised_codes_keep_most_neighbours():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 10))
    q = [X[i] for i in range(10)]
    exact = IVF(X, nlist=6, quantize=False).recall(q, k=5)
    quant = IVF(X, nlist=6, quantize=True).recall(q, k=5)
    assert quant >= exact - 0.2


def test_ivf_metadata_filter_is_respected():
    X = np.eye(6)
    ivf = IVF(X, nlist=3)
    allowed = {0, 1, 2}
    got = ivf.search(X[5], k=3, allowed=allowed)
    assert set(got) <= allowed
