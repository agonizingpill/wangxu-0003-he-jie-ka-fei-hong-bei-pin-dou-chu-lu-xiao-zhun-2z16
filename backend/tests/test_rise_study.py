"""Tests for the paired rise-rate method comparison study."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from domain import rise_study as rs
from domain.features import extract, from_record
from domain.rise_fixtures import canonical_demo_records, dense_study_records
from scripts.rise_rate_study import main as cli_main

SH = timezone(timedelta(hours=8))
AS_OF = datetime(2026, 12, 2, 12, 0, tzinfo=SH)


# ---------------------------------------------------------------------------
# Algorithm definitions
# ---------------------------------------------------------------------------


def test_original_rate_is_the_shipped_two_point_algorithm():
    from domain.demo_probes import seeded_traces

    for code, trace in seeded_traces().items():
        assert rs.original_rise_rate(trace.points) == pytest.approx(
            extract(trace).final_rise_celsius_per_min, rel=1e-12)
    # README handover snapshot: BR-1129-01 is the balanced 632s/534s roast.
    balanced = seeded_traces()["BR-1129-01"]
    features = extract(balanced)
    assert features.drop_celsius == 203.0
    assert features.development_percent == pytest.approx(100 * (632 - 534) / 632)
    assert features.development_percent == pytest.approx(15.5063, abs=1e-3)
    # The penultimate bean is rounded to 0.01 C in the probe payload, so the
    # 20 s secant of the nominal 7.0 C/min profile lands at 6.99.
    assert features.final_rise_celsius_per_min == pytest.approx(6.99, abs=1e-9)


def test_original_rate_matches_every_canonical_reference_curve():
    for record in canonical_demo_records(AS_OF):
        # Rebuild a TraceIn-like object is unnecessary: feature_values is the
        # shared implementation behind extract(); compare against it directly.
        from domain.features import feature_values

        assert rs.original_rise_rate(record.points) == pytest.approx(
            feature_values(record.points, record.first_crack_seconds)
            .final_rise_celsius_per_min, rel=1e-12)


def test_last_minute_fit_recovers_exact_linear_slope():
    # 10 C/min => 1/6 C per second; points every 5 s over the final minute.
    points = [
        rs.CurvePoint(seconds=t, bean_celsius=round(200 - 10 * (600 - t) / 60, 4),
                      exhaust_celsius=205.0)
        for t in range(540, 601, 5)
    ]
    assert rs.last_minute_fit_rise_rate(points, 60) == pytest.approx(10.0, abs=1e-4)
    # A wild old point far outside the window must not move the fit.
    points_with_old = [rs.CurvePoint(0, 143.0, 185.0)] + points
    assert rs.last_minute_fit_rise_rate(points_with_old, 60) == pytest.approx(10.0, abs=1e-4)


def test_final_jitter_spike_bias_is_smaller_for_last_minute_fit():
    true_rise = 7.0
    points = [
        rs.CurvePoint(seconds=t,
                      bean_celsius=round(203 - true_rise * (632 - t) / 60, 2),
                      exhaust_celsius=205.0)
        for t in range(572, 632, 5)
    ]
    # Last interval is 5 s; the drop reading carries an independent +8 C glitch.
    points.append(rs.CurvePoint(632, 203 + 8.0, 207.0))
    original = rs.original_rise_rate(points)
    fitted = rs.last_minute_fit_rise_rate(points, 60)
    assert abs(original - true_rise) > 30          # secant amplifies the glitch
    assert abs(fitted - true_rise) < 5             # whole-minute fit dilutes it
    assert rs.both_methods_computable(points)


def test_fit_is_not_computable_when_window_has_one_point():
    points = (rs.CurvePoint(0, 143.0, 185.0), rs.CurvePoint(1600, 220.0, 240.0))
    assert rs.original_rise_rate(points) == pytest.approx(77 * 60 / 1600)
    with pytest.raises(rs.RiseRateError):
        rs.last_minute_fit_rise_rate(points, 60)
    assert not rs.both_methods_computable(points)


# ---------------------------------------------------------------------------
# Corpus construction helpers
# ---------------------------------------------------------------------------


def _controlled_corpus(*, days=("2026-11-23", "2026-11-24", "2026-11-25"),
                      reps=3, spike_pattern=(8.0, -8.0, 6.0, -6.0),
                      rises=("underdeveloped", "balanced", "overdeveloped")):
    """Labels are carried almost entirely by the late-rise feature.

    All other feature columns are constant across classes; the final drop
    reading gets a rep-pattern spike that corrupts the two-point rate far more
    than the minute fit.
    """
    center = {"underdeveloped": 24.0, "balanced": 10.0, "overdeveloped": 2.0}
    records = []
    for day_index, day in enumerate(days):
        for class_index, cup in enumerate(rises):
            rise = center[cup]
            for rep in range(1, reps + 1):
                spike = spike_pattern[(rep - 1 + class_index + day_index) % len(spike_pattern)]
                points = [
                    {"seconds": 0, "bean_celsius": 140.0, "exhaust_celsius": 180.0},
                    {"seconds": 300, "bean_celsius": 150.0, "exhaust_celsius": 190.0},
                ]
                for t in range(540, 600, 5):
                    bean = 200 - rise * (600 - t) / 60
                    points.append({"seconds": t, "bean_celsius": round(bean, 3),
                                   "exhaust_celsius": 205.0})
                points.append({"seconds": 600, "bean_celsius": round(200 + spike, 3),
                               "exhaust_celsius": 205.0})
                records.append({
                    "reference_code": f"T-{day[8:].replace('-', '')}-{class_index + 1}{rep}",
                    "blend_code": "TEST-BLEND", "roaster": "drum-a",
                    "roast_day": day, "cup_class": cup,
                    "first_crack_seconds": 540, "points": points,
                    "received_at": "2026-11-28T09:00:00+08:00",
                })
    return records


def _run_controlled(**kwargs):
    records = rs.records_from_payload(_controlled_corpus())
    return rs.run_study(records, as_of=AS_OF, **kwargs)


# ---------------------------------------------------------------------------
# Freeze / late records / determinism
# ---------------------------------------------------------------------------


def test_freeze_is_deterministic_and_defers_late_records():
    payload = _controlled_corpus()
    payload.append({
        "reference_code": "T-LATE-1", "blend_code": "TEST-BLEND", "roaster": "drum-a",
        "roast_day": "2026-11-25", "cup_class": "balanced",
        "first_crack_seconds": 540,
        "points": [{"seconds": 0, "bean_celsius": 140.0, "exhaust_celsius": 180.0}]
        + [{"seconds": t,
            "bean_celsius": round(200 - 10 * (600 - t) / 60, 2),
            "exhaust_celsius": 205.0} for t in range(540, 601, 5)],
        "received_at": "2026-12-03T09:00:00+08:00",
    })
    payload.append({
        "reference_code": "T-ONTIME-1", "blend_code": "TEST-BLEND", "roaster": "drum-a",
        "roast_day": "2026-11-25", "cup_class": "balanced",
        "first_crack_seconds": 540,
        "points": [{"seconds": 0, "bean_celsius": 140.0, "exhaust_celsius": 180.0}]
        + [{"seconds": t,
            "bean_celsius": round(200 - 10 * (600 - t) / 60, 2),
            "exhaust_celsius": 205.0} for t in range(540, 601, 5)],
        "received_at": AS_OF.isoformat(),
    })
    records = rs.records_from_payload(payload)
    first = rs.run_study(records, as_of=AS_OF)
    second = rs.run_study(records, as_of=AS_OF)
    assert first.run_id == second.run_id
    assert json.dumps(rs.report_to_dict(first), sort_keys=True) == \
        json.dumps(rs.report_to_dict(second), sort_keys=True)

    scope = first.scope_reports[0]
    assert scope.status == "evaluated"
    excluded_codes = {item.reference_code: item.reason for item in scope.freeze.excluded}
    assert excluded_codes["T-LATE-1"] == "late_arrival"
    assert "T-ONTIME-1" not in excluded_codes
    sample_codes = {record.reference_code for record in scope.freeze.sample}
    assert "T-LATE-1" not in sample_codes
    assert "T-ONTIME-1" in sample_codes
    assert scope.sample_id.startswith("RS-TEST-BLEND-drum-a-")
    assert scope.sample_id.endswith(scope.freeze.manifest_sha256[:12])


def test_insufficient_calibration_sample_gives_no_metrics():
    # Two complete days only -> 18 references but fewer than 3 complete days.
    payload = _controlled_corpus(days=("2026-11-23", "2026-11-24"))
    report = rs.run_study(rs.records_from_payload(payload), as_of=AS_OF)
    assert report.overall_status == "completed"
    scope = report.scope_reports[0]
    assert scope.status == "insufficient_samples"
    assert scope.gate_reason and "2/3" in scope.gate_reason
    assert scope.methods == {}
    dumped = rs.scope_to_dict(scope)
    assert "methods" not in dumped
    assert dumped["calibration_gate"]["passed"] is False
    markdown = rs.render_markdown(report)
    assert "样本不足，不予评估" in markdown


def test_incomplete_day_records_are_excluded_from_sample():
    payload = _controlled_corpus()  # 3 complete days
    payload.append({
        "reference_code": "T-HALFDAY-1", "blend_code": "TEST-BLEND", "roaster": "drum-a",
        "roast_day": "2026-11-26", "cup_class": "balanced",
        "first_crack_seconds": 540,
        "points": [{"seconds": 0, "bean_celsius": 140.0, "exhaust_celsius": 180.0}]
        + [{"seconds": t, "bean_celsius": 190.0, "exhaust_celsius": 205.0}
           for t in range(540, 601, 5)],
        "received_at": "2026-11-28T09:00:00+08:00",
    })
    report = rs.run_study(rs.records_from_payload(payload), as_of=AS_OF)
    scope = report.scope_reports[0]
    reasons = {item.reference_code: item.reason for item in scope.freeze.excluded}
    assert reasons["T-HALFDAY-1"] == "incomplete_day"
    assert all(record.roast_day.isoformat() != "2026-11-26"
               for record in scope.freeze.sample)


# ---------------------------------------------------------------------------
# Paired evaluation
# ---------------------------------------------------------------------------


def test_both_methods_share_folds_and_report_per_fold_ba():
    report = _run_controlled()
    scope = report.scope_reports[0]
    assert scope.status == "evaluated"
    assert len(scope.shared_folds) == 3
    original = scope.methods[rs.METHOD_ORIGINAL]
    fitted = scope.methods[rs.METHOD_LAST_MINUTE_FIT]
    assert len(original.folds) == 3 and len(fitted.folds) == 3
    for plan, of, ff in zip(scope.shared_folds, original.folds, fitted.folds):
        assert of.test_days == plan.test_days
        assert ff.test_days == plan.test_days
        assert isinstance(of.balanced_accuracy, float)
    # The corrupted two-point feature is materially worse than the fit.
    assert fitted.mean_balanced_accuracy > original.mean_balanced_accuracy + 0.3
    assert scope.comparison["higher_mean_method"] == rs.METHOD_LAST_MINUTE_FIT
    assert len(scope.comparison["fold_delta_last_minus_original"]) == 3
    # The whole report must be JSON-serializable without NaN.
    json.dumps(rs.report_to_dict(report), allow_nan=False)


def test_original_arm_matches_production_classifier_validation():
    """Method A on the frozen sample must reproduce train_and_grade's CV."""
    from domain.classifier import train_and_grade

    as_of = datetime(2026, 11, 28, 12, 0, tzinfo=SH)
    report = rs.run_study(canonical_demo_records(as_of), as_of=as_of)
    scope = report.scope_reports[0]
    assert scope.status == "evaluated"
    archive = []
    for record in scope.freeze.sample:
        features = rs.feature_values(record.points, record.first_crack_seconds)
        row = {"reference_code": record.reference_code,
               "blend_code": record.blend_code, "roaster": record.roaster,
               "roast_day": record.roast_day, "cup_class": record.cup_class}
        row.update(dict(zip(rs.FEATURE_NAMES, features.row())))
        archive.append(row)
    graded = train_and_grade(archive, from_record(archive[0]))
    production_folds = graded["evidence"]["validation"]
    study_folds = rs.scope_to_dict(scope)["methods"][rs.METHOD_ORIGINAL]["folds"]
    assert [fold["balanced_accuracy"] for fold in study_folds] == \
           [fold["balanced_accuracy"] for fold in production_folds]
    assert [fold["test_days"] for fold in study_folds] == \
           [fold["test_days"] for fold in production_folds]
    assert scope.methods[rs.METHOD_ORIGINAL].mean_balanced_accuracy == \
           graded["balanced_accuracy"]


def test_dense_fixture_covers_all_scope_outcomes_and_is_reproducible():
    as_of = AS_OF
    records = dense_study_records(as_of)
    assert len(records) == 133
    report = rs.run_study(records, as_of=as_of)
    outcomes = {(s.blend_code, s.roaster): s.status for s in report.scope_reports}
    assert outcomes[("BROWN-42", "drum-a")] == "evaluated"
    assert outcomes[("BROWN-42", "drum-b")] == "evaluated"
    assert outcomes[("DOCK-17", "drum-a")] == "insufficient_samples"
    assert outcomes[("DOCK-17", "drum-b")] == "insufficient_samples"
    drum_b = next(s for s in report.scope_reports
                  if (s.blend_code, s.roaster) == ("BROWN-42", "drum-b"))
    assert any(item.reason == "not_computable" for item in drum_b.freeze.excluded)
    drum_a = next(s for s in report.scope_reports
                  if (s.blend_code, s.roaster) == ("BROWN-42", "drum-a"))
    assert set(drum_a.freeze.late_codes) == {"REF-DENSE-A-LATE1", "REF-DENSE-A-LATE2"}
    again = rs.run_study(dense_study_records(as_of), as_of=as_of)
    assert again.run_id == report.run_id


# ---------------------------------------------------------------------------
# Retry semantics: same frozen sample, no swap
# ---------------------------------------------------------------------------


def test_retry_after_transient_failure_keeps_frozen_sample(monkeypatch):
    report_baseline = _run_controlled()
    baseline_hash = report_baseline.scope_reports[0].manifest_sha256
    real_evaluate = rs.evaluate_method
    calls = {"original": 0}

    def flaky_evaluate(rows, method, fold_plans, window_seconds):
        if method == rs.METHOD_ORIGINAL:
            calls["original"] += 1
            if calls["original"] <= 2:
                raise RuntimeError("transient calculation failure")
        return real_evaluate(rows, method, fold_plans, window_seconds)

    monkeypatch.setattr(rs, "evaluate_method", flaky_evaluate)
    report = rs.run_study(rs.records_from_payload(_controlled_corpus()),
                          as_of=AS_OF, max_attempts=3)
    scope = report.scope_reports[0]
    assert scope.status == "evaluated"
    assert scope.manifest_sha256 == baseline_hash
    # Attempt log order is original-method attempts then fit-method attempts.
    original_attempts = [(a.attempt, a.status) for a in scope.attempts[:3]]
    fit_attempts = [(a.attempt, a.status) for a in scope.attempts[3:]]
    assert original_attempts == [(1, "failed"), (2, "failed"), (3, "ok")]
    assert fit_attempts == [(1, "ok")]
    assert calls["original"] == 3


def test_persistent_failure_reports_failed_scope_and_no_metrics(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("permanent calculation failure")

    monkeypatch.setattr(rs, "evaluate_method", boom)
    report = _run_controlled(max_attempts=2)
    assert report.overall_status == "failed"
    scope = report.scope_reports[0]
    assert scope.status == "failed"
    assert scope.methods == {}
    dumped = rs.scope_to_dict(scope)
    assert "methods" not in dumped
    assert len(scope.attempts) == 4  # two methods x two attempts
    assert all(attempt.status == "failed" for attempt in scope.attempts)
    assert scope.sample_id and scope.manifest_sha256  # frozen manifest retained
    json.dumps(rs.report_to_dict(report), allow_nan=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _write_corpus(path: Path) -> Path:
    path.write_text(json.dumps(_controlled_corpus(), ensure_ascii=False), encoding="utf-8")
    return path


def test_cli_json_source_writes_report_and_markdown(tmp_path, capsys):
    input_path = _write_corpus(tmp_path / "curves.json")
    out_dir = tmp_path / "artifacts"
    code = cli_main([
        "--source", "json", "--input", str(input_path),
        "--output-dir", str(out_dir), "--as-of", AS_OF.isoformat(),
    ])
    assert code == 0
    stdout = capsys.readouterr().out
    assert "逐折平衡准确率" in stdout
    latest = json.loads((out_dir / "latest-report.json").read_text(encoding="utf-8"))
    assert latest["overall_status"] == "completed"
    run_dir = out_dir / latest["run_id"]
    assert (run_dir / "report.json").exists()
    assert (run_dir / "report.md").exists()
    assert (out_dir / "latest-report.md").exists()


def test_cli_insufficient_corpus_is_a_valid_outcome(tmp_path, capsys):
    corpus = _controlled_corpus(days=("2026-11-23", "2026-11-24"))
    input_path = tmp_path / "small.json"
    input_path.write_text(json.dumps(corpus), encoding="utf-8")
    code = cli_main(["--source", "json", "--input", str(input_path),
                     "--output-dir", str(tmp_path / "out"),
                     "--as-of", AS_OF.isoformat()])
    assert code == 0
    assert "样本不足，不予评估" in capsys.readouterr().out


def test_cli_missing_input_returns_error(tmp_path, capsys):
    code = cli_main(["--source", "json", "--input", str(tmp_path / "nope.json"),
                     "--output-dir", str(tmp_path / "out")])
    assert code == 2
    assert "error" in capsys.readouterr().err.lower()


def test_cli_demo_source_runs(tmp_path):
    code = cli_main(["--source", "demo",
                     "--as-of", datetime(2026, 11, 28, 12, 0, tzinfo=SH).isoformat(),
                     "--output-dir", str(tmp_path / "out"), "--no-markdown"])
    assert code == 0
    latest = json.loads((tmp_path / "out" / "latest-report.json").read_text())
    assert latest["scope_count"] == 1
    scope = latest["scopes"][0]
    assert scope["status"] == "evaluated"
    assert len(scope["methods"]["original"]["folds"]) == 3
