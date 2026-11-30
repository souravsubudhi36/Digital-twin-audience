"""Hand-computed checks for trait scoring on synthetic rows."""
import numpy as np
import pandas as pd

from twin.features.traits import _likert, _numeric_correct


def test_likert_reverse_coding():
    df = pd.DataFrame({"Q_1": [5, 1], "Q_2": [1, 5]})
    s = _likert(df, "Q", 5, [1, 2], [2])
    assert np.allclose(s, [5.0, 1.0])


def test_numeric_answer_key_accepts_cents():
    df = pd.DataFrame({"QID50_TEXT": ["0.05", "5", "0.1", "abc"]})
    assert _numeric_correct(df, "QID50_TEXT").tolist() == [1.0, 1.0, 0.0, 0.0]
