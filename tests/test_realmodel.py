"""Real-model adapter units that need no model weights: topic reconfiguration,
prompt rendering, capability scoring. The generation path itself is covered
by the smoke mode of scripts/reproduce_real.py (needs the downloaded model)."""

import numpy as np
import pytest

import entropyllm.features as features
from entropyllm.capability import PROBES, score, wilson_interval
from entropyllm.features import K, STYLE_DIM, configure_topics, topic_vector
from entropyllm.realmodel import (
    GRID_MODEL_NAME,
    GRID_MODEL_REVISION,
    PILOT_MODEL_NAME,
    PILOT_MODEL_REVISION,
    REAL_LEXICONS,
    REAL_TOPICS,
    render_system,
    render_user,
)


@pytest.fixture(autouse=True)
def restore_synthetic_topics():
    saved = [list(lx) for lx in features.TOPIC_WORDS]
    yield
    configure_topics(saved)


def test_real_lexicons_valid_and_configurable():
    assert len(REAL_LEXICONS) == len(REAL_TOPICS) == 6
    configure_topics(REAL_LEXICONS)  # raises on overlap/length problems
    tv = topic_vector("we prune the roses and add compost near the shrub.")
    assert tv.argmax() == 0 and tv[0] > 0.9  # gardening words dominate


def test_archived_models_are_revision_pinned():
    assert PILOT_MODEL_NAME.endswith("Qwen2.5-0.5B-Instruct-4bit")
    assert GRID_MODEL_NAME.endswith("Qwen2.5-1.5B-Instruct-4bit")
    assert len(PILOT_MODEL_REVISION) == len(GRID_MODEL_REVISION) == 40


def test_configure_topics_rejects_overlap():
    bad = [list(lx) for lx in REAL_LEXICONS]
    bad[1][0] = bad[0][0]  # duplicate across topics
    with pytest.raises(ValueError):
        configure_topics(bad)


def test_render_system_reflects_state():
    c = np.full(K, 0.1)
    c[0] = 1.0                      # long sentences, determiner group
    c[STYLE_DIM + 4] = 0.9          # chess primary
    c[STYLE_DIM + 5] = 0.5          # music secondary
    s = render_system(c)
    assert "16 words" in s          # 4 + 12*1.0
    assert "chess" in s and "music" in s
    assert "'the'" in s and "'this'" in s  # top style group = determiners, full group listed


def test_render_user_deterministic_given_rng():
    c = np.zeros(K)
    c[STYLE_DIM + 2] = 1.0  # cooking
    a = render_user(c, np.random.default_rng(5))
    b = render_user(c, np.random.default_rng(5))
    assert a == b and any(w in a for w in REAL_LEXICONS[2])


def test_capability_scoring():
    assert score("The capital of France is Paris.", ["paris"]) == 1
    assert score("I do not know.", ["paris"]) == 0
    lo, hi = wilson_interval(9, 10)
    assert 0.55 < lo < 0.9 < hi <= 1.0
    assert len(PROBES) == 10
