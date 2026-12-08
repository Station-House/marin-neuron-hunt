import numpy as np

from concept_geometry.family_map import average_linkage
from concept_geometry.specialists import best_single_word, token_identity_r2, unit_auroc
from concept_geometry.stats import auroc, doc_half, partial_spearman, spearman


def test_auroc_basics():
    assert auroc([3, 4, 5], [0, 1, 2]) == 1.0
    assert auroc([0, 1, 2], [3, 4, 5]) == 0.0
    rng = np.random.default_rng(0)
    assert abs(auroc(rng.normal(size=2000), rng.normal(size=2000)) - 0.5) < 0.03


def test_spearman_and_partial():
    rng = np.random.default_rng(0)
    z = rng.normal(size=500)
    a, b = z + 0.1 * rng.normal(size=500), z + 0.1 * rng.normal(size=500)
    assert spearman(a, b) > 0.9
    assert abs(partial_spearman(a, b, z)) < 0.2          # all shared variance is the covariate


def test_doc_half_is_deterministic():
    assert doc_half("doc-1") == doc_half("doc-1")
    assert {doc_half(f"d{i}") for i in range(50)} == {0, 1}


def test_average_linkage_two_blocks():
    S = np.full((6, 6), -0.5)
    S[:3, :3] = S[3:, 3:] = 0.9
    assert sorted(sorted(c) for c in average_linkage(S, 2)) == [[0, 1, 2], [3, 4, 5]]


def test_word_unit_vs_context_unit():
    """A unit that fires on token 7 regardless of context is a word unit (R^2 ~ 1, de-lexicalized AUROC ~ 0.5);
    a unit that fires on token 7 only inside positive documents is a context unit."""
    rng = np.random.default_rng(0)
    ids, word, ctx, pos = [], [], [], []
    for i in range(200):
        p = i % 2 == 0
        t = rng.integers(0, 50, 40)
        t[: (8 if p else 2)] = 7                           # positives use the word more often
        ids.append(t)
        word.append((t == 7).astype(float) + 0.01 * rng.normal(size=40))
        ctx.append(((t == 7) & p).astype(float) * 1.0 + (0.3 if p else 0.0) + 0.01 * rng.normal(size=40))
        pos.append(p)
    docs = np.arange(200)
    fit, ev = docs[docs % 4 < 2], docs[docs % 4 >= 2]
    P, Nn = [i for i in ev if pos[i]], [i for i in ev if not pos[i]]
    assert token_identity_r2(word, ids, fit, ev) > 0.95
    raw, delex = unit_auroc(word, ids, P, Nn, fit, agg="mean")
    assert raw > 0.9 and delex < 0.7
    raw_c, delex_c = unit_auroc(ctx, ids, P, Nn, fit, agg="mean")
    assert delex_c > 0.9


def test_best_single_word():
    texts = ["red apple"] * 20 + ["green pear"] * 20
    w, a = best_single_word(texts, range(10), range(20, 30), range(10, 20), range(30, 40))
    assert a == 1.0 and w in ("red", "apple", "green", "pear")
