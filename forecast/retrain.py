"""Champion/challenger retraining: python -m forecast.retrain [--dry-run] [--report path]

Retrain every series with the current config, score the challenger and the registered
champion on the same rolling-origin backtest, and promote only when the challenger
wins by a configured MAPE margin, still beats seasonal naive, and interval coverage
does not collapse. The registry champion pointer moves only on promotion.

Exit codes: 0 no change, 1 promotion proposed, 2 error.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import registry
from .backtest import backtest
from .config import ROOT, Config, load_config
from .data import SERIES, load_series
from .intervals import calibrate, coverage
from .models import CANDIDATES, build_model
from .train import resolve_model
from .validation import check_series

MANIFEST = ROOT / "champions.json"
DECISIONS = ("promote", "keep_champion", "no_champion")


def relative_improvement(champion_mape: float, challenger_mape: float) -> float:
    """How much of the champion's MAPE the challenger removed. 0.02 = 2% relative."""
    if champion_mape <= 0:
        return 0.0 if challenger_mape <= 0 else float("-inf")
    return (champion_mape - challenger_mape) / champion_mape


def rolling_coverage(y, make_model, cfg: Config) -> float:
    """Mean interval coverage on the same rolling-origin folds as the backtest."""
    scores = []
    for k in range(cfg.folds, 0, -1):
        cut = len(y) - k * cfg.horizon
        train, test = y.iloc[:cut], y.iloc[cut: cut + cfg.horizon]
        calib = calibrate(train, make_model, cfg.horizon, cfg.interval_level, cfg.interval_origins)
        pred = make_model().fit(train).predict(len(test))
        band = calib.apply(pred)
        scores.append(coverage(test.to_numpy(), band.lower, band.upper))
    return float(np.mean(scores))


def evaluate_model(y, model_name: str, cfg: Config) -> dict:
    """Backtest one named model and the seasonal-naive baseline on the same folds."""
    if model_name not in CANDIDATES:
        raise ValueError(f"unknown model {model_name!r}; choose from {CANDIDATES}")
    mc = replace(cfg.model, name=model_name)
    make = lambda: build_model(mc)  # noqa: E731
    model_bt = backtest(y, make, cfg.horizon, cfg.folds)
    base_bt = backtest(y, lambda: build_model(replace(cfg.model, name="seasonal_naive")), cfg.horizon, cfg.folds)
    cov = rolling_coverage(y, make, cfg)
    return {
        "model": model_name,
        "version": f"{model_name}-{mc.version_hash()}",
        "mape": model_bt["mape"],
        "smape": model_bt["smape"],
        "rmse": model_bt["rmse"],
        "baseline_mape": base_bt["mape"],
        "beats_baseline": model_bt["mape"] < base_bt["mape"],
        "coverage": cov,
        "folds": model_bt["folds"],
    }


def decide(champion: dict | None, challenger: dict, cfg: Config) -> dict:
    """Return the promotion decision and the reasons that produced it.

    champion is None when nothing is registered yet. Challenger metrics must include
    mape, baseline_mape, beats_baseline and coverage. Champion metrics need mape and coverage.
    """
    reasons = []
    beats = bool(challenger["beats_baseline"])
    cov_ok = challenger["coverage"] + 1e-12 >= cfg.retrain_min_coverage
    if not beats:
        reasons.append(
            f"challenger MAPE {challenger['mape']:.2f}% does not beat seasonal-naive "
            f"{challenger['baseline_mape']:.2f}%"
        )
    if not cov_ok:
        reasons.append(
            f"challenger interval coverage {challenger['coverage']:.0%} is below the "
            f"{cfg.retrain_min_coverage:.0%} floor"
        )

    if champion is None:
        if beats and cov_ok:
            reasons.append("no champion registered yet; challenger clears the baseline and coverage guards")
            return {"decision": "no_champion", "register": True, "promote": True, "reasons": reasons,
                    "relative_improvement": None}
        reasons.append("no champion registered yet, and the challenger failed a guard, so nothing was registered")
        return {"decision": "no_champion", "register": False, "promote": False, "reasons": reasons,
                "relative_improvement": None}

    rel = relative_improvement(champion["mape"], challenger["mape"])
    # Tiny slack so an exact 2% cut is not rejected by binary floating point.
    margin_ok = rel + 1e-12 >= cfg.retrain_min_relative_improvement
    drop = champion["coverage"] - challenger["coverage"]
    drop_ok = drop <= cfg.retrain_max_coverage_drop + 1e-12
    if not margin_ok:
        reasons.append(
            f"relative MAPE improvement {rel:.1%} is below the "
            f"{cfg.retrain_min_relative_improvement:.1%} margin "
            f"(champion {champion['mape']:.2f}%, challenger {challenger['mape']:.2f}%)"
        )
    if not drop_ok:
        reasons.append(
            f"interval coverage fell {drop:.0%} vs the champion "
            f"({champion['coverage']:.0%} → {challenger['coverage']:.0%}), "
            f"more than the {cfg.retrain_max_coverage_drop:.0%} allowed drop"
        )

    if beats and cov_ok and margin_ok and drop_ok:
        reasons.append(
            f"challenger MAPE {challenger['mape']:.2f}% beats champion {champion['mape']:.2f}% "
            f"by {rel:.1%} relative, still beats seasonal-naive, and coverage holds"
        )
        return {"decision": "promote", "register": True, "promote": True, "reasons": reasons,
                "relative_improvement": rel}

    reasons.append("keeping the current champion")
    return {"decision": "keep_champion", "register": False, "promote": False, "reasons": reasons,
            "relative_improvement": rel}


def load_manifest(path: Path = MANIFEST) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def write_manifest(data: dict, path: Path = MANIFEST) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def lookup_champion(series: str, root: Path, manifest: dict) -> dict | None:
    """Champion identity from the registry pointer, then the committed manifest."""
    version = registry.champion_version(series, root)
    if version:
        model = version.rsplit("-", 1)[0]
        return {"model": model, "version": version, "source": "registry"}
    entry = manifest.get(series)
    if entry:
        return {"model": entry["model"], "version": entry["version"], "source": "manifest"}
    return None


def _fit_and_save(series: str, y, model_name: str, metrics: dict, cfg: Config, root: Path) -> str:
    mc = replace(cfg.model, name=model_name)
    fitted = build_model(mc).fit(y)
    version = f"{model_name}-{mc.version_hash()}"
    calib = calibrate(y, lambda: build_model(mc), cfg.max_horizon, cfg.interval_level, cfg.interval_origins)
    registry.save(fitted, series, version, metrics, root, intervals=calib.to_dict(), update_latest=False)
    return version


def retrain_series(series: str, cfg: Config | None = None, root: Path | None = None,
                   manifest: dict | None = None, dry_run: bool = False,
                   champion_override: dict | None = None) -> dict:
    """Retrain one series, compare with the champion, optionally promote."""
    cfg = cfg or load_config()
    root = registry.ARTIFACTS if root is None else root
    y = load_series(series)
    quality = check_series(y, series, season_length=cfg.model.season_length)
    manifest = load_manifest() if manifest is None else manifest
    champ_id = champion_override if champion_override is not None else lookup_champion(series, root, manifest)

    mc, sel = resolve_model(y, cfg)
    challenger = evaluate_model(y, mc.name, cfg)
    challenger["data_quality"] = quality.to_dict()
    if sel is not None:
        challenger["selection"] = sel

    champion = None
    if champ_id is not None:
        champion = evaluate_model(y, champ_id["model"], cfg)
        champion["version"] = champ_id["version"]
        champion["source"] = champ_id.get("source", "override")

    verdict = decide(champion, challenger, cfg)
    changed = False
    if verdict["register"] and not dry_run:
        save_metrics = {
            "model": {k: challenger[k] for k in ("folds", "mape", "smape", "rmse")},
            "baseline": {"mape": challenger["baseline_mape"]},
            "beats_baseline": challenger["beats_baseline"],
            "data_quality": quality.to_dict(),
            "coverage": challenger["coverage"],
        }
        if sel is not None:
            save_metrics["selection"] = sel
        version = _fit_and_save(series, y, challenger["model"], save_metrics, cfg, root)
        registry.set_champion(series, version, root)
        challenger["version"] = version
        changed = True

    return {
        "series": series,
        "decision": verdict["decision"],
        "promote": verdict["promote"],
        "register": verdict["register"],
        "changed": changed,
        "dry_run": dry_run,
        "relative_improvement": verdict["relative_improvement"],
        "reasons": verdict["reasons"],
        "champion": None if champion is None else {k: champion[k] for k in
                                                   ("model", "version", "mape", "smape", "rmse",
                                                    "baseline_mape", "beats_baseline", "coverage")},
        "challenger": {k: challenger[k] for k in
                       ("model", "version", "mape", "smape", "rmse",
                        "baseline_mape", "beats_baseline", "coverage")},
        "thresholds": {
            "min_relative_improvement": cfg.retrain_min_relative_improvement,
            "min_coverage": cfg.retrain_min_coverage,
            "max_coverage_drop": cfg.retrain_max_coverage_drop,
        },
    }


def retrain_all(cfg: Config | None = None, root: Path | None = None,
                manifest_path: Path | None = None, dry_run: bool = False,
                series: list[str] | None = None) -> dict:
    cfg = cfg or load_config()
    root = registry.ARTIFACTS if root is None else root
    manifest_path = MANIFEST if manifest_path is None else manifest_path
    manifest = load_manifest(manifest_path)
    names = series or sorted(SERIES)
    results = [retrain_series(s, cfg, root, manifest, dry_run=dry_run) for s in names]
    if not dry_run:
        updated = dict(manifest)
        for r in results:
            if r["changed"]:
                updated[r["series"]] = {"model": r["challenger"]["model"], "version": r["challenger"]["version"]}
        if updated != manifest:
            write_manifest(updated, manifest_path)
    promoted = any(r["changed"] or (dry_run and r["promote"]) for r in results)
    return {
        "dry_run": dry_run,
        "promoted": promoted,
        "series": results,
        "thresholds": results[0]["thresholds"] if results else {},
    }


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:.2f}%"


def _cov(x) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def _rel(x) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def render_report(report: dict) -> str:
    t = report.get("thresholds") or {}
    lines = [
        "# Champion vs challenger retrain",
        "",
        "Each series was retrained with the current config and scored on the same rolling-origin "
        "backtest as the registered champion. MAPE is the primary metric.",
        "",
        f"- Minimum relative MAPE improvement: {t.get('min_relative_improvement', 0.02):.1%}",
        f"- Coverage floor: {t.get('min_coverage', 0.50):.0%}",
        f"- Maximum coverage drop vs champion: {t.get('max_coverage_drop', 0.15):.0%}",
        f"- Dry run: {'yes' if report.get('dry_run') else 'no'}",
        "",
        "| Series | Decision | Champion | Challenger | Champion MAPE | Challenger MAPE | "
        "Relative improvement | Baseline MAPE | Challenger coverage |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    labels = {"promote": "promote", "keep_champion": "keep champion", "no_champion": "no champion yet"}
    for r in report["series"]:
        champ = r["champion"]
        chall = r["challenger"]
        lines.append(
            f"| {r['series']} | {labels[r['decision']]} | "
            f"{champ['version'] if champ else '—'} | {chall['version']} | "
            f"{_pct(champ['mape'] if champ else None)} | {_pct(chall['mape'])} | "
            f"{_rel(r['relative_improvement'])} | {_pct(chall['baseline_mape'])} | {_cov(chall['coverage'])} |"
        )
    lines.append("")
    for r in report["series"]:
        lines.append(f"## {r['series']}")
        lines.append("")
        lines.append(f"- Decision: **{labels[r['decision']]}**")
        if r["champion"]:
            c = r["champion"]
            lines.append(
                f"- Champion `{c['version']}`: MAPE {_pct(c['mape'])}, "
                f"coverage {_cov(c['coverage'])}, beats baseline: {c['beats_baseline']}"
            )
        else:
            lines.append("- Champion: none registered")
        h = r["challenger"]
        lines.append(
            f"- Challenger `{h['version']}`: MAPE {_pct(h['mape'])}, "
            f"coverage {_cov(h['coverage'])}, beats baseline: {h['beats_baseline']}"
        )
        for reason in r["reasons"]:
            lines.append(f"- {reason}")
        lines.append("")
    if report.get("promoted"):
        lines.append("A promotion is proposed. The champion pointer is updated only for series marked promote "
                     "or for a first registration.")
    else:
        lines.append("No champion pointer changed.")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Retrain all series and promote a challenger only if it beats the champion.")
    p.add_argument("--dry-run", action="store_true", help="score and report, but do not update the registry")
    p.add_argument("--report", default=None, help="write the Markdown report to this path")
    p.add_argument("--series", choices=sorted(SERIES), default=None, help="default: all")
    a = p.parse_args(argv)
    try:
        names = [a.series] if a.series else None
        report = retrain_all(dry_run=a.dry_run, series=names)
        text = render_report(report)
        if a.report:
            Path(a.report).write_text(text)
        for r in report["series"]:
            print(json.dumps({
                "series": r["series"], "decision": r["decision"],
                "champion": None if r["champion"] is None else r["champion"]["version"],
                "challenger": r["challenger"]["version"],
                "champion_mape": None if r["champion"] is None else round(r["champion"]["mape"], 2),
                "challenger_mape": round(r["challenger"]["mape"], 2),
                "relative_improvement": None if r["relative_improvement"] is None
                else round(r["relative_improvement"], 4),
            }))
        if a.report:
            print(f"wrote {a.report}")
        return 1 if report["promoted"] else 0
    except Exception as exc:  # CLI: any failure is exit 2, with the message on stderr
        print(f"retrain failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
