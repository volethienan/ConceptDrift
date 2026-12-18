import pytest

from tools.analyze_jtit_closure import summarize_paired


def records():
    return [dict(dataset=d, stream_seed=str(s), model_seed=str(m), condition=c,
                 suffix_macro_f1=base + (0.1 if c == "early" else 0))
            for d, base in (("capture-a", 0.5), ("capture-b", 0.7))
            for s in (1, 2) for m in (91, 92) for c in ("early", "late")]


def test_analysis_preserves_pairing_and_does_not_count_models_as_streams():
    result = summarize_paired(records(), "early", "late", "suffix_macro_f1")
    assert result["effect_pp"] == pytest.approx(10)
    assert result["n_streams"] == 4 and result["n_sources"] == 2
    assert result["model_pairs_per_stream"] == [2]
    assert set(result["leave_one_source_out_pp"]) == {"capture-a", "capture-b"}


def test_analysis_refuses_missing_or_duplicate_pairs():
    rows = records()
    with pytest.raises(ValueError, match="missing pair"):
        summarize_paired(rows[:-1], "early", "late", "suffix_macro_f1")
    with pytest.raises(ValueError, match="duplicate"):
        summarize_paired(rows + rows[:1], "early", "late", "suffix_macro_f1")
