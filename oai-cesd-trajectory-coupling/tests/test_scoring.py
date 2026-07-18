import numpy as np
import pandas as pd

from src.rebuild_long_from_oai import DOMAINS, numeric, row_sum_complete


def test_numeric_parses_oai_labels():
    source = pd.Series(['1: Rarely or none of the time', '4: Most or all of the time', np.nan])
    result = numeric(source)
    assert result.iloc[0] == 1
    assert result.iloc[1] == 4
    assert np.isnan(result.iloc[2])


def test_complete_sum_requires_every_item():
    frame = pd.DataFrame({'a': [1.0, 1.0], 'b': [2.0, np.nan]})
    result = row_sum_complete(frame, ['a', 'b'])
    assert result.iloc[0] == 3
    assert np.isnan(result.iloc[1])


def test_standard_four_factor_item_assignment():
    assert DOMAINS["somatic"] == [1, 2, 5, 7, 11, 13, 20]
    assert DOMAINS["depressed"] == [3, 6, 9, 10, 14, 17, 18]
    assert set(DOMAINS["somatic"]).isdisjoint(DOMAINS["depressed"])
