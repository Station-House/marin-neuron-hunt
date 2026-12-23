"""Representation baselines every result is reported against."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np


def bag_of_words(texts: list[str], n_vocab: int = 5000) -> np.ndarray:
    """Square-rooted relative word frequencies over the corpus's top-n words: the 'no model at all' baseline."""
    toks = [re.findall(r"[a-z']+", t.lower()) for t in texts]
    vocab = [w for w, _ in Counter(w for t in toks for w in t).most_common(n_vocab)]
    ix = {w: i for i, w in enumerate(vocab)}
    X = np.zeros((len(texts), len(vocab)))
    for i, t in enumerate(toks):
        for w in t:
            j = ix.get(w)
            if j is not None:
                X[i, j] += 1
        X[i] /= max(1, len(t))
    return np.sqrt(X)
