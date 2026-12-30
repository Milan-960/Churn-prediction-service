import numpy as np
from sklearn.model_selection import cross_val_score

from src.data import split
from src.model import CV, build


def test_no_train_test_overlap():
    Xtr, Xte, _, _ = split()
    assert not set(Xtr.index) & set(Xte.index)


def test_shuffled_labels_score_near_chance():
    Xtr, _, ytr, _ = split()
    shuffled = np.random.default_rng(0).permutation(ytr)
    auc = cross_val_score(build(), Xtr, shuffled, cv=CV, scoring="roc_auc").mean()
    assert 0.45 < auc < 0.55
