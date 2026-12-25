"""Tests for data validation and preprocessing (OrdinalData)."""
import numpy as np
import pandas as pd
import pytest

import ordinal_pnm as op
from ordinal_pnm.exceptions import DataValidationError
from ordinal_pnm.preprocessing import check_monotone_mapping


def test_valid_construction():
    X = np.array([[1, 2], [3, 4], [5, 1], [2, 2]])
    d = op.OrdinalData(X, n_categories=5)
    assert d.n_obs == 4
    assert d.n_categories == (5, 5)
    assert d.node_names == ["V1", "V2"]


def test_rejects_fractional_codes():
    with pytest.raises(DataValidationError):
        op.OrdinalData(np.array([[1.5, 2.0]]), n_categories=5)


def test_rejects_codes_outside_range():
    with pytest.raises(DataValidationError):
        op.OrdinalData(np.array([[0, 2]]), n_categories=5)
    with pytest.raises(DataValidationError):
        op.OrdinalData(np.array([[1, 6]]), n_categories=5)


def test_rejects_single_category_column():
    with pytest.raises(DataValidationError):
        op.OrdinalData(np.array([[1, 1], [1, 1]]), n_categories=1)


def test_missing_rows_dropped_complete_case():
    X = np.array([[1, 2], [np.nan, 4], [5, 1], [2, np.nan], [3, 3]])
    d = op.OrdinalData(X, n_categories=5)
    assert d.n_obs == 3
    assert d.dropped_rows == 2


def test_dataframe_with_names_and_labels():
    df = pd.DataFrame(
        {"worry": [1, 2, 3, 4], "mood": [4, 3, 2, 1]}
    )
    d = op.OrdinalData(df, n_categories=4,
                       category_labels={"worry": ["none", "mild", "moderate", "severe"]})
    assert d.node_names == ["worry", "mood"]
    assert d.category_labels["worry"][2] == "moderate"


def test_label_count_must_match_h():
    with pytest.raises(DataValidationError):
        op.OrdinalData(
            pd.DataFrame({"a": [1, 2]}), n_categories=4,
            category_labels={"a": ["x", "y"]},
        )


def test_category_counts_and_frequencies():
    X = np.array([[1, 1], [1, 2], [2, 2], [5, 2]])
    d = op.OrdinalData(X, n_categories=5)
    counts = d.category_counts()
    assert counts["V1"].tolist() == [2, 1, 0, 0, 1]
    freqs = d.category_frequencies()
    assert freqs["V1"][0] == pytest.approx(0.5)


def test_sparse_categories_flagged():
    X = np.tile([[1, 2]], (20, 1))
    X[0, 0] = 5  # category 5 seen once
    d = op.OrdinalData(X, n_categories=5)
    sparse = d.sparse_categories(min_count=5)
    assert ("V1", 3, 0) in sparse
    assert ("V1", 5, 1) in sparse


def test_monotone_mapping_checker():
    check_monotone_mapping([1, 2, 3, 4, 5], [1, 1, 2, 2, 3])  # merging adjacent is fine
    with pytest.raises(DataValidationError):
        check_monotone_mapping([1, 2, 3], [3, 2, 1])  # reversal is not monotone
    with pytest.raises(DataValidationError):
        check_monotone_mapping([1, 2, 3], [1, 1, 1])  # collapses to a single category


def test_harmonize_remaps_codes():
    X = np.array([[5, 4], [3, 2], [1, 1], [2, 3]])
    d = op.OrdinalData(X, n_categories=5)
    h = d.harmonize({"V1": {1: 1, 2: 1, 3: 2, 4: 2, 5: 3}})
    assert h.n_categories == (3, 5)
    assert h.X[:, 0].max() == 3
    assert h.X[:, 1].tolist() == [4, 2, 1, 3]  # untouched


def test_harmonize_rejects_reordering():
    d = op.OrdinalData(np.array([[1, 2], [2, 1]]), n_categories=2)
    with pytest.raises(DataValidationError):
        d.harmonize({"V1": {1: 2, 2: 1}})


def test_harmonize_rejects_incomplete_mapping():
    d = op.OrdinalData(np.array([[1, 2], [2, 1]]), n_categories=2)
    with pytest.raises(DataValidationError):
        d.harmonize({"V1": {1: 1}})  # code 2 observed but unmapped


def test_reverse_coding():
    X = np.array([[1, 1], [2, 2], [3, 3], [4, 4], [5, 5]])
    d = op.OrdinalData(X, n_categories=5)
    r = d.reverse("V1")
    assert r.X[:, 0].tolist() == [5, 4, 3, 2, 1]
    assert r.X[:, 1].tolist() == [1, 2, 3, 4, 5]  # other column untouched
    assert r.n_categories == d.n_categories


def test_report_mentions_issues():
    X = np.array([[np.nan, 2], [1, 2], [2, 1]])
    d = op.OrdinalData(X, n_categories=3)
    rep = d.report()
    assert "dropped" in rep
    X2 = np.tile([[1, 2]], (10, 1))
    d2 = op.OrdinalData(X2, n_categories=5)
    assert "sparse" in d2.report()


def test_to_dataframe_roundtrip():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [3, 2, 1]})
    d = op.OrdinalData(df, n_categories=3)
    df2 = d.to_dataframe()
    assert list(df2.columns) == ["a", "b"]
    assert df2.values.tolist() == df.values.tolist()


def test_inferred_categories_note():
    d = op.OrdinalData(np.array([[1, 1], [3, 2]]))  # max observed: 3 and 2
    assert d.n_categories == (3, 2)
    assert any("inferred" in note for note in d.notes)
