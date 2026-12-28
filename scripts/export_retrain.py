"""Precompute champion/challenger decisions for the static live demo.

Writes docs/retrain.json. The browser never retrains: it reads these results.
Current production champions come from champions.json. A second block shows what
the gate does when the champion is last generation's GBM, which is a real promote.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forecast import registry  # noqa: E402
from forecast.config import load_config  # noqa: E402
from forecast.data import SERIES  # noqa: E402
from forecast.retrain import load_manifest, retrain_series  # noqa: E402
from forecast.train import train  # noqa: E402


def _round_side(side):
    if side is None:
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in side.items()}


def _public(result: dict) -> dict:
    rel = result["relative_improvement"]
    return {
        "decision": result["decision"],
        "relative_improvement": None if rel is None else round(rel, 4),
        "reasons": result["reasons"],
        "champion": _round_side(result["champion"]),
        "challenger": _round_side(result["challenger"]),
    }


def main(out: Path = ROOT / "docs" / "retrain.json", work: Path | None = None) -> dict:
    cfg = load_config()
    manifest = load_manifest()
    work = work or (ROOT / "artifacts" / "_retrain_demo")
    payload = {
        "thresholds": {
            "min_relative_improvement": cfg.retrain_min_relative_improvement,
            "min_coverage": cfg.retrain_min_coverage,
            "max_coverage_drop": cfg.retrain_max_coverage_drop,
        },
        "series": {},
    }
    for name in SERIES:
        current = retrain_series(name, cfg, root=work / "current", manifest=manifest, dry_run=True)
        # Promotion example: register GBM as the champion, then let auto-selection challenge it.
        example_root = work / "gbm" / name
        weak = train(name, cfg, root=example_root, model="gbm_lags")
        registry.set_champion(name, weak["version"], example_root)
        example = retrain_series(name, cfg, root=example_root, manifest={}, dry_run=True)
        payload["series"][name] = {"current": _public(current), "weaker_champion": _public(example)}
    out.write_text(json.dumps(payload, separators=(",", ":")))
    return payload


if __name__ == "__main__":
    p = main()
    print(f"wrote docs/retrain.json for {len(p['series'])} series")
    for name, block in p["series"].items():
        print(f"  {name}: current={block['current']['decision']}, "
              f"vs gbm champion={block['weaker_champion']['decision']}")
