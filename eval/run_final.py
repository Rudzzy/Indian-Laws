"""T20: the one and only test-set run (baseline + pre-registered final config).

Refuses to run if any results/test_run_*.json exists, or if configs/final.json has
uncommitted changes. Never re-run to improve numbers.
"""
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import eval.run_eval as run_eval
from lexrag.config import CONFIGS_DIR, RESULTS_DIR, ROOT_DIR
from lexrag.types import Config

logger = logging.getLogger(__name__)

HEADLINE = ["recall_at_k_any", "recall_at_k_all", "mrr", "correctness", "faithfulness",
            "false_refusal_rate", "refusal_accuracy", "partial_rate", "citation_validity",
            "citation_precision", "judge_errors"]


def assert_not_run_before(results_dir: Path = RESULTS_DIR) -> None:
    existing = sorted(results_dir.glob("test_run_*.json"))
    if existing:
        raise SystemExit(f"REFUSED: test already run once ({existing[0].name}). Not running again.")


def assert_final_committed(path: Path = CONFIGS_DIR / "final.json") -> None:
    out = subprocess.run(["git", "status", "--porcelain", "--", str(path)], cwd=ROOT_DIR,
                         capture_output=True, text=True, check=True).stdout.strip()
    if out:
        raise SystemExit(f"REFUSED: {path.name} has uncommitted changes; commit it first ({out}).")


def _find_dev_result(cfg: Config, results_dir: Path = RESULTS_DIR) -> dict[str, Any] | None:
    target = cfg.model_dump()
    for p in sorted(results_dir.glob("2026*.json"), reverse=True):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("split") == "dev" and not d.get("retrieval_only") and not d.get("generate_only") \
                and d.get("config") == target:
            d["file"] = p.name
            return d
    return None


def _fmt(v: Any) -> str:
    return "n/a" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def headline_table(rows: dict[str, dict[str, Any]]) -> str:
    cols = list(rows)
    lines = ["metric".ljust(22) + "".join(c.rjust(18) for c in cols)]
    for m in HEADLINE:
        lines.append(m.ljust(22) + "".join(_fmt(rows[c].get(m)).rjust(18) for c in cols))
    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    assert_not_run_before()
    assert_final_committed()
    cfgs = {name: Config.model_validate_json((CONFIGS_DIR / f"{name}.json").read_text(encoding="utf-8"))
            for name in ("baseline", "final")}
    print("Running the TEST set once for: baseline, final. Max ~54 API calls each (cached = 0).")
    run_eval._ALLOW_TEST_SPLIT = True
    out: dict[str, Any] = {"timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "runs": {}}
    table: dict[str, dict[str, Any]] = {}
    for name, cfg in cfgs.items():
        res = run_eval.run_evaluation(split="test", cfg=cfg, output_path=RESULTS_DIR / f"_tmp_test_{name}.json")
        Path(res["output_path"]).unlink(missing_ok=True)
        res.pop("output_path", None)
        out["runs"][name] = res
        table[f"{name}/test"] = res["aggregate"]
        dev = _find_dev_result(cfg)
        table[f"{name}/dev"] = dev["aggregate"] if dev else {}
        out.setdefault("dev_result_files", {})[name] = dev["file"] if dev else None
    path = RESULTS_DIR / f"test_run_{out['timestamp_utc']}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(headline_table({k: table[k] for k in ("baseline/dev", "baseline/test", "final/dev", "final/test")}))
    print(f"Saved {path}. Do NOT change code or config to improve these numbers.")


if __name__ == "__main__":
    sys.exit(main())
