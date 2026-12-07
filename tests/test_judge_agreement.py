import csv
import json
import pytest

from eval.judge_agreement import compute_agreement


def test_judge_agreement_on_fake_csv(tmp_path):
    csv_p = tmp_path / "judge_checks.csv"
    ref_p = tmp_path / "judge_labels_ref.json"

    ref = {
        "q1": {"answerable": True, "refused": False, "judge_correctness_label": "correct", "judge_faithfulness": 1.0},
        "q2": {"answerable": True, "refused": False, "judge_correctness_label": "partial", "judge_faithfulness": 1.0},
        "q3": {"answerable": True, "refused": True, "judge_correctness_label": "incorrect", "judge_faithfulness": None},
        "q4": {"answerable": False, "refused": True, "judge_correctness_label": None, "judge_faithfulness": None},
        "q5": {"answerable": True, "refused": False, "judge_correctness_label": "incorrect", "judge_faithfulness": 0.0},
    }
    ref_p.write_text(json.dumps(ref), encoding="utf-8")

    with csv_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "question",
                "gold_answer",
                "system_answer",
                "cited_sections_text",
                "human_correctness",
                "human_faithfulness",
            ],
        )
        w.writeheader()
        w.writerow({"id": "q1", "question": "Q1", "gold_answer": "G1", "system_answer": "A1", "cited_sections_text": "", "human_correctness": "correct", "human_faithfulness": "supported"})
        w.writerow({"id": "q2", "question": "Q2", "gold_answer": "G2", "system_answer": "A2", "cited_sections_text": "", "human_correctness": "partial", "human_faithfulness": "supported"})
        w.writerow({"id": "q3", "question": "Q3", "gold_answer": "G3", "system_answer": "INSUFFICIENT", "cited_sections_text": "", "human_correctness": "incorrect", "human_faithfulness": ""})
        w.writerow({"id": "q4", "question": "Q4", "gold_answer": "G4", "system_answer": "INSUFFICIENT", "cited_sections_text": "", "human_correctness": "correct", "human_faithfulness": ""})
        w.writerow({"id": "q5", "question": "Q5", "gold_answer": "G5", "system_answer": "A5", "cited_sections_text": "", "human_correctness": "partial", "human_faithfulness": "unsupported"})

    out = compute_agreement(csv_p, ref_p)
    assert out["correctness_3class"]["n"] == 5
    assert out["correctness_3class"]["agreement"] == pytest.approx(0.8)
    assert out["correctness_collapsed"]["n"] == 5
    assert out["correctness_collapsed"]["agreement"] == pytest.approx(1.0)
    assert out["correctness_collapsed"]["kappa"] == pytest.approx(1.0)
    assert out["faithfulness"]["n"] == 3  # blank rows skipped
    assert out["faithfulness"]["agreement"] == pytest.approx(1.0)
    assert out["faithfulness"]["kappa"] == pytest.approx(1.0)
