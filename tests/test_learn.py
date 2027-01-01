import numpy as np

from higgs import learn


def test_it_beats_guessing_on_events_it_never_saw():
    _, truth = learn.lessons()
    assert learn.roc_auc_score(truth, learn.exam()) > 0.7


def test_it_learns_nothing_from_shuffled_answers():
    """If it did well here, it would be cheating somehow."""
    table, truth = learn.lessons()
    half = len(table) // 2
    model = learn.trees().fit(table[learn.FEATURES][:half], np.random.default_rng(0).permutation(truth[:half]))
    marks = model.predict_proba(table[learn.FEATURES][half:])[:, 1]
    assert abs(learn.roc_auc_score(truth[half:], marks) - 0.5) < 0.06


def test_it_is_never_told_the_mass():
    assert "mass" not in learn.FEATURES


def test_score_shapes_add_up_to_one():
    higgs, background = learn.score_shapes()
    width = learn.BINS[1] - learn.BINS[0]
    assert np.isclose(higgs.sum() * width, 1) and np.allclose(background.sum(1) * width, 1)
