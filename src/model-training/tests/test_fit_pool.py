# Tests topic_model.main.fit_pool: which posts the topic model is fitted on (the pipeline uses it to leave
# Hugging Face daily-paper rows out of the fit). Pure numpy, no data files, no embedding model, no network.
# Not part of `just test` (topic_model is not in the justfile's `tested` list and its image has no tests/).
# Run from a checkout: cd src/model-training && uv run --locked --with pytest pytest -q tests/test_fit_pool.py
"""Which posts the topic model is FITTED on (everything is still assigned a topic with transform())."""
import numpy as np

from topic_model.main import fit_pool


# Without a mask: no limit (or a limit >= corpus size) -> fit on all (None); a smaller limit -> pool of all posts.
def test_no_exclusion_keeps_the_old_behaviour():
    assert fit_pool(100, 0, None) is None      # fit on all
    assert fit_pool(100, 100, None) is None    # sample as large as the corpus = fit on all
    assert fit_pool(100, 30, None).tolist() == list(range(100))  # sample 30 of all 100


# Posts marked not eligible are never in the fit pool, with or without a sample limit.
def test_excluded_posts_never_enter_the_fit_pool():
    eligible = np.ones(100, dtype=bool)
    eligible[[3, 50, 99]] = False
    pool = fit_pool(100, 30, eligible)
    assert len(pool) == 97 and not {3, 50, 99} & set(pool.tolist())
    # even without a sample limit the excluded posts are left out of the fit
    assert fit_pool(100, 0, eligible).tolist() == [i for i in range(100) if i not in (3, 50, 99)]


# A mask that excludes nothing falls back to fitting on every post.
def test_all_eligible_mask_is_the_same_as_no_mask():
    assert fit_pool(100, 0, np.ones(100, dtype=bool)) is None
