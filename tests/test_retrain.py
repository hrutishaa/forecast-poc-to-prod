from dataclasses import replace

import pytest

from forecast.config import load_config
from forecast.retrain import (decide, main, relative_improvement, render_report, retrain_all,
                              retrain_series)
from forecast.train import train
from forecast import registry


def _metrics(mape, coverage=0.9, baseline=20.0, beats=None):
    return {"mape": mape, "coverage": coverage, "baseline_mape": baseline,
            "beats_baseline": mape < baseline if beats is None else beats,
            "model": "x", "version": "x-1", "smape": mape, "rmse": mape}


def test_relative_improvement_and_zero_champion_mape():
    assert relative_improvement(10.0, 9.8) == pytest.approx(0.02)
    assert relative_improvement(0.0, 0.0) == 0.0
    assert relative_improvement(0.0, 1.0) == float("-inf")


def test_decide_promote_when_margin_and_guards_clear():
    cfg = load_config()
    v = decide(_metrics(10.0, coverage=0.90), _metrics(9.7, coverage=0.88), cfg)
    assert v["decision"] == "promote" and v["promote"] and v["register"]
    assert v["relative_improvement"] == pytest.approx(0.03)


def test_decide_keeps_champion_when_improvement_is_noise():
    cfg = load_config()
    v = decide(_metrics(10.0), _metrics(9.9), cfg)  # 1% relative, margin is 2%
    assert v["decision"] == "keep_champion" and not v["promote"]
    assert any("below the" in r and "margin" in r for r in v["reasons"])


def test_decide_margin_edge_exactly_two_percent_promotes():
    cfg = load_config()
    # 10.0 → 9.8 is exactly 2% relative.
    v = decide(_metrics(10.0), _metrics(9.8), cfg)
    assert v["relative_improvement"] == pytest.approx(cfg.retrain_min_relative_improvement)
    assert v["decision"] == "promote"
    just_under = decide(_metrics(10.0), _metrics(9.801), cfg)
    assert just_under["decision"] == "keep_champion"


def test_decide_no_champion_registers_when_guards_pass():
    cfg = load_config()
    v = decide(None, _metrics(5.0, coverage=0.8, baseline=12.0), cfg)
    assert v["decision"] == "no_champion" and v["register"] and v["promote"]


def test_decide_baseline_guard_blocks_promotion():
    cfg = load_config()
    champ = _metrics(30.0, baseline=20.0, beats=False)
    chall = _metrics(21.0, baseline=20.0, beats=False)  # better than champion, worse than naive
    v = decide(champ, chall, cfg)
    assert v["decision"] == "keep_champion" and not v["promote"]
    assert any("seasonal-naive" in r for r in v["reasons"])


def test_decide_coverage_collapse_blocks_promotion():
    cfg = load_config()
    v = decide(_metrics(10.0, coverage=0.92), _metrics(9.0, coverage=0.70), cfg)
    assert v["decision"] == "keep_champion"
    assert any("coverage" in r for r in v["reasons"])
    floor = decide(_metrics(10.0, coverage=0.80), _metrics(9.0, coverage=0.40), cfg)
    assert floor["decision"] == "keep_champion"
    assert any("floor" in r for r in floor["reasons"])


def test_no_champion_registers_first_model(tmp_path):
    manifest = tmp_path / "champions.json"
    r = retrain_series("energy_demand", root=tmp_path, manifest={}, dry_run=False)
    assert r["decision"] == "no_champion" and r["changed"]
    assert registry.champion_version("energy_demand", tmp_path) == r["challenger"]["version"]
    assert (tmp_path / "energy_demand" / "CHAMPION").read_text() == r["challenger"]["version"]


def test_keep_champion_when_retrain_matches_current_production(tmp_path):
    trained = train("retail_sales", root=tmp_path)
    registry.set_champion("retail_sales", trained["version"], tmp_path)
    r = retrain_series("retail_sales", root=tmp_path, manifest={})
    assert r["decision"] == "keep_champion" and not r["changed"]
    assert r["champion"]["version"] == trained["version"]
    assert registry.champion_version("retail_sales", tmp_path) == trained["version"]
    assert r["relative_improvement"] == pytest.approx(0.0, abs=1e-9)


def test_promote_when_challenger_beats_a_weaker_champion(tmp_path):
    weak = train("retail_sales", root=tmp_path, model="gbm_lags")
    registry.set_champion("retail_sales", weak["version"], tmp_path)
    r = retrain_series("retail_sales", root=tmp_path, manifest={})
    assert r["decision"] == "promote" and r["changed"]
    assert r["challenger"]["model"] == "ets_hw_mul"
    assert r["challenger"]["mape"] < r["champion"]["mape"]
    assert registry.champion_version("retail_sales", tmp_path) == r["challenger"]["version"]
    # The previous GBM artifact is still on disk for rollback.
    assert (tmp_path / "retail_sales" / weak["version"] / "model.pkl").exists()


def test_dry_run_does_not_move_the_champion_pointer(tmp_path):
    weak = train("energy_demand", root=tmp_path, model="gbm_lags")
    registry.set_champion("energy_demand", weak["version"], tmp_path)
    r = retrain_series("energy_demand", root=tmp_path, manifest={}, dry_run=True)
    assert r["decision"] == "promote" and r["dry_run"] and not r["changed"]
    assert registry.champion_version("energy_demand", tmp_path) == weak["version"]


def test_retrain_reads_committed_manifest_when_registry_is_empty(tmp_path):
    manifest = {"retail_sales": {"model": "gbm_lags", "version": "gbm_lags-d7811b8175"}}
    r = retrain_series("retail_sales", root=tmp_path, manifest=manifest)
    assert r["champion"]["model"] == "gbm_lags"
    assert r["decision"] == "promote"


def test_cli_exit_codes_and_report(tmp_path, monkeypatch, capsys):
    from forecast import retrain as retrain_mod
    monkeypatch.setattr(registry, "ARTIFACTS", tmp_path)
    manifest = tmp_path / "champions.json"
    monkeypatch.setattr(retrain_mod, "MANIFEST", manifest)

    report = tmp_path / "report.md"
    # Empty registry + empty manifest → first registration is a proposed promotion.
    code = main(["--report", str(report)])
    assert code == 1
    text = report.read_text()
    assert "no champion yet" in text and "retail_sales" in text
    assert json_lines_have_decision(capsys.readouterr().out, "no_champion")

    # Same config again → keep champion, exit 0.
    code = main(["--dry-run", "--report", str(report)])
    assert code == 0
    assert "keep champion" in report.read_text()

    # Force a weaker champion in the manifest and an empty pointer so the next run promotes.
    registry.set_champion("retail_sales", "gbm_lags-d7811b8175", tmp_path)
    # Need the GBM artifact? lookup uses the pointer version's model name only, then re-backtests.
    code = main(["--series", "retail_sales", "--dry-run"])
    assert code == 1
    out = capsys.readouterr().out
    assert '"decision": "promote"' in out


def json_lines_have_decision(out: str, decision: str) -> bool:
    return any(f'"decision": "{decision}"' in line for line in out.splitlines())


def test_cli_error_exit_code(monkeypatch, capsys):
    from forecast import retrain as retrain_mod

    def boom(*_a, **_k):
        raise RuntimeError("broken backtest")

    monkeypatch.setattr(retrain_mod, "retrain_all", boom)
    assert main([]) == 2
    assert "broken backtest" in capsys.readouterr().err


def test_report_lists_each_series_decision():
    cfg = load_config()
    fake = {
        "dry_run": True,
        "promoted": False,
        "thresholds": {"min_relative_improvement": cfg.retrain_min_relative_improvement,
                       "min_coverage": cfg.retrain_min_coverage,
                       "max_coverage_drop": cfg.retrain_max_coverage_drop},
        "series": [{
            "series": "retail_sales", "decision": "keep_champion", "relative_improvement": 0.0,
            "reasons": ["keeping the current champion"],
            "champion": {"version": "ets_hw_mul-4531438972", "mape": 0.91, "coverage": 1.0, "beats_baseline": True},
            "challenger": {"version": "ets_hw_mul-4531438972", "mape": 0.91, "coverage": 1.0,
                           "beats_baseline": True, "baseline_mape": 4.61},
        }],
    }
    text = render_report(fake)
    assert "keep champion" in text and "retail_sales" in text and "No champion pointer changed." in text


def test_retrain_all_updates_manifest_only_on_promotion(tmp_path):
    manifest = tmp_path / "champions.json"
    manifest.write_text("{}\n")
    report = retrain_all(root=tmp_path, manifest_path=manifest, series=["energy_demand"])
    assert report["promoted"] and report["series"][0]["decision"] == "no_champion"
    saved = manifest.read_text()
    assert "energy_demand" in saved
    again = retrain_all(root=tmp_path, manifest_path=manifest, series=["energy_demand"])
    assert not again["promoted"] and again["series"][0]["decision"] == "keep_champion"
    assert manifest.read_text() == saved


def test_config_exposes_retrain_knobs():
    cfg = load_config()
    assert cfg.retrain_min_relative_improvement == 0.02
    assert cfg.retrain_min_coverage == 0.50
    assert cfg.retrain_max_coverage_drop == 0.15
    tighter = replace(cfg, retrain_min_relative_improvement=0.50)
    v = decide(_metrics(10.0), _metrics(9.0), tighter)  # 10% relative < 50% margin
    assert v["decision"] == "keep_champion"
