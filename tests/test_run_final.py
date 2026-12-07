import pytest

from eval.run_final import assert_not_run_before, headline_table


def test_refuses_second_run(tmp_path):
    assert_not_run_before(tmp_path)  # nothing yet: fine
    (tmp_path / "test_run_20260101T000000Z.json").write_text("{}")
    with pytest.raises(SystemExit):
        assert_not_run_before(tmp_path)


def test_headline_table_handles_missing():
    t = headline_table({"a": {"mrr": 0.5}, "b": {}})
    assert "0.500" in t and "n/a" in t
