"""Paired comparison of the original rise-rate algorithm and last-minute fit.

The daily roast grading path stays exactly as it was: ``domain.features.extract``
is still the production feature extractor and ``domain.scoring`` keeps training
the release model on its output.  This module is the offline QC study that
answers one question: after probe sampling became denser, does replacing the
last-two-point rise slope with an OLS fit over the final minute change the
grouped (blend x drum) calibration validation?

Operational rules implemented here (see the 品控 work order):

* A run freezes its sample at the evaluation instant.  Every later reference
  record (``received_at > as_of``) is deferred to the next run and is never
  swapped into this run.
* Only reference curves for which BOTH methods are computable enter the shared
  sample.  Both methods score the exact same rows and the exact same
  GroupKFold-by-day hold-out folds, so the comparison is paired.
* Calibration follows the production gate: every participating day must carry
  all three cup classes, at least three complete days and at least 18
  references.  Scopes that cannot assemble that sample get no metrics / no
  conclusion.
* Computation is retried on the frozen sample only; a retry never rebuilds or
  replaces the sample.  A scope reports numbers only after both methods finish.
* Balanced accuracy is reported for every fold for each method.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from zoneinfo import ZoneInfo

from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from domain.classifier import MIN_SAMPLE_DAYS, model as make_forest
from domain.contracts import CupClass
from domain.features import FEATURE_NAMES, RoastFeatures, feature_values

SHANGHAI = ZoneInfo("Asia/Shanghai")
WINDOW_SECONDS = 60
RISE_FEATURE_INDEX = FEATURE_NAMES.index("final_rise_celsius_per_min")
REQUIRED_CUP_CLASSES = {member.value for member in CupClass}
MIN_REFERENCES = MIN_SAMPLE_DAYS * 6  # 18, same floor as domain.classifier

METHOD_ORIGINAL = "original"
METHOD_LAST_MINUTE_FIT = "last_minute_fit"
METHOD_LABELS = {
    METHOD_ORIGINAL: "原升速算法（末两点斜率）",
    METHOD_LAST_MINUTE_FIT: "末分钟拟合（末60秒 OLS 斜率）",
}
METHOD_ORDER = (METHOD_ORIGINAL, METHOD_LAST_MINUTE_FIT)

LINEAGE_NEW_ORIGINAL = "new_original"
LINEAGE_LEGACY_BACKFILL = "legacy_backfill"


class RiseRateError(ValueError):
    """A rise-rate method cannot be computed from a curve."""


class StudyInputError(ValueError):
    """The study corpus input is malformed."""


class StudyComputationError(RuntimeError):
    """A method failed repeatedly even after retrying the frozen sample."""


# ---------------------------------------------------------------------------
# Curve primitives and the two rise-rate definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CurvePoint:
    seconds: int
    bean_celsius: float
    exhaust_celsius: float = 0.0


def original_rise_rate(points) -> float:
    """The shipped algorithm: slope of the final two readings, degrees/minute."""
    if len(points) < 2:
        raise RiseRateError("original rise requires at least two probe points")
    before_drop, drop = points[-2], points[-1]
    delta_seconds = drop.seconds - before_drop.seconds
    if delta_seconds <= 0:
        raise RiseRateError("the final two points must be strictly ordered")
    value = (drop.bean_celsius - before_drop.bean_celsius) * 60.0 / delta_seconds
    if not math.isfinite(value):
        raise RiseRateError("original rise rate is not finite")
    return value


def last_minute_fit_rise_rate(points, window_seconds: int = WINDOW_SECONDS) -> float:
    """OLS slope of bean temperature against seconds inside the trailing window.

    The window is ``[drop_seconds - window_seconds, drop_seconds]`` and always
    contains the drop point.  At least two readings on distinct timestamps are
    required; with dense sampling a single final jitter point is diluted by the
    whole minute instead of dominating a one-interval secant.
    """
    if window_seconds <= 0:
        raise RiseRateError("fit window must be positive")
    if not points:
        raise RiseRateError("empty curve")
    drop_seconds = points[-1].seconds
    window = [
        point for point in points
        if drop_seconds - window_seconds <= point.seconds <= drop_seconds
    ]
    if len(window) < 2 or len({point.seconds for point in window}) < 2:
        raise RiseRateError(
            f"last {window_seconds}s window needs at least two distinct timestamps"
        )
    xs = [float(point.seconds) for point in window]
    ys = [float(point.bean_celsius) for point in window]
    count = len(xs)
    mean_x = sum(xs) / count
    mean_y = sum(ys) / count
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if sxx <= 0:
        raise RiseRateError("fit window has zero time span")
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    value = (sxy / sxx) * 60.0
    if not math.isfinite(value):
        raise RiseRateError("last-minute fit rate is not finite")
    return value


def compute_both_rates(points, window_seconds: int = WINDOW_SECONDS):
    """Return ``(original, fit)`` or raise ``RiseRateError`` for either method."""
    original = original_rise_rate(points)
    fitted = last_minute_fit_rise_rate(points, window_seconds)
    return original, fitted


def both_methods_computable(points, window_seconds: int = WINDOW_SECONDS) -> bool:
    try:
        compute_both_rates(points, window_seconds)
    except RiseRateError:
        return False
    return True


# ---------------------------------------------------------------------------
# Corpus records and input loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CurveRecord:
    reference_code: str
    blend_code: str
    roaster: str
    roast_day: date
    cup_class: str
    first_crack_seconds: int
    points: tuple[CurvePoint, ...]
    received_at: datetime | None = None
    lineage: str = LINEAGE_NEW_ORIGINAL
    legacy_final_rise: float | None = None


def _parse_day(value, context: str) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    try:
        return date.fromisoformat(str(value))
    except (TypeError, ValueError) as exc:
        raise StudyInputError(f"{context}: invalid roast_day {value!r}") from exc


def _parse_datetime(value, context: str) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise StudyInputError(f"{context}: invalid received_at {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=SHANGHAI)
    return parsed.astimezone(SHANGHAI)


def record_from_dict(data: dict, index: int | str = 0) -> CurveRecord:
    context = f"record[{index}]"
    if not isinstance(data, dict):
        raise StudyInputError(f"{context}: expected an object")
    code = data.get("reference_code")
    if not code or not isinstance(code, str):
        raise StudyInputError(f"{context}: reference_code is required")
    context = f"record {code}"
    for key in ("blend_code", "roaster", "cup_class"):
        if not data.get(key):
            raise StudyInputError(f"{context}: {key} is required")
    cup_class = str(data["cup_class"])
    if cup_class not in REQUIRED_CUP_CLASSES:
        raise StudyInputError(
            f"{context}: cup_class must be one of {sorted(REQUIRED_CUP_CLASSES)}"
        )
    try:
        first_crack = int(data["first_crack_seconds"])
    except (KeyError, TypeError, ValueError) as exc:
        raise StudyInputError(f"{context}: first_crack_seconds is required") from exc
    raw_points = data.get("points")
    if not isinstance(raw_points, list) or not raw_points:
        raise StudyInputError(f"{context}: points must be a non-empty list")
    points: list[CurvePoint] = []
    for position, raw in enumerate(raw_points):
        try:
            points.append(CurvePoint(
                seconds=int(raw["seconds"]),
                bean_celsius=float(raw["bean_celsius"]),
                exhaust_celsius=float(raw.get("exhaust_celsius", 0.0)),
            ))
        except (KeyError, TypeError, ValueError) as exc:
            raise StudyInputError(f"{context}.points[{position}] is invalid") from exc
    seconds = [point.seconds for point in points]
    if seconds[0] != 0 or any(a >= b for a, b in zip(seconds, seconds[1:])):
        raise StudyInputError(f"{context}: trace seconds must start at 0 and increase")
    lineage = str(data.get("lineage", LINEAGE_NEW_ORIGINAL))
    if lineage not in (LINEAGE_NEW_ORIGINAL, LINEAGE_LEGACY_BACKFILL):
        raise StudyInputError(f"{context}: unknown lineage {lineage!r}")
    legacy_rise = None
    legacy = data.get("legacy_features")
    if isinstance(legacy, dict) and legacy.get("final_rise_celsius_per_min") is not None:
        legacy_rise = float(legacy["final_rise_celsius_per_min"])
    return CurveRecord(
        reference_code=str(code),
        blend_code=str(data["blend_code"]),
        roaster=str(data["roaster"]),
        roast_day=_parse_day(data["roast_day"], context),
        cup_class=cup_class,
        first_crack_seconds=first_crack,
        points=tuple(points),
        received_at=_parse_datetime(data.get("received_at"), context),
        lineage=lineage,
        legacy_final_rise=legacy_rise,
    )


def records_from_payload(payload) -> list[CurveRecord]:
    if isinstance(payload, dict) and "records" in payload:
        payload = payload["records"]
    if not isinstance(payload, list):
        raise StudyInputError("input must be a list of records or {'records': [...]}")
    return [record_from_dict(item, index) for index, item in enumerate(payload)]


def load_records(path) -> list[CurveRecord]:
    """Load a JSON array, a ``{"records": [...]}`` document or JSONL file."""
    from pathlib import Path

    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".jsonl":
        payload = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        payload = json.loads(text)
    return records_from_payload(payload)


# ---------------------------------------------------------------------------
# Frozen sample
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExcludedRecord:
    reference_code: str
    reason: str
    detail: str


@dataclass(frozen=True)
class CalibrationGate:
    complete_days: tuple[str, ...]
    usable_references: int
    required_days: int
    required_references: int

    @property
    def passed(self) -> bool:
        return (
            len(self.complete_days) >= self.required_days
            and self.usable_references >= self.required_references
        )


@dataclass(frozen=True)
class FrozenScope:
    blend_code: str
    roaster: str
    sample_id: str
    frozen_at: datetime
    window_seconds: int
    sample: tuple[CurveRecord, ...]
    eligible: tuple[CurveRecord, ...]
    excluded: tuple[ExcludedRecord, ...]
    gate: CalibrationGate
    manifest_sha256: str

    @property
    def late_codes(self) -> tuple[str, ...]:
        return tuple(item.reference_code for item in self.excluded
                     if item.reason == "late_arrival")


def _canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      default=_json_default)


def _json_default(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, CurvePoint):
        return {"seconds": value.seconds, "bean_celsius": value.bean_celsius,
                "exhaust_celsius": value.exhaust_celsius}
    if isinstance(value, CurveRecord):
        return {
            "reference_code": value.reference_code,
            "blend_code": value.blend_code,
            "roaster": value.roaster,
            "roast_day": value.roast_day.isoformat(),
            "cup_class": value.cup_class,
            "first_crack_seconds": value.first_crack_seconds,
            "points": [_json_default(p) for p in value.points],
            "received_at": value.received_at.isoformat() if value.received_at else None,
            "lineage": value.lineage,
            "legacy_final_rise": value.legacy_final_rise,
        }
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def _manifest_hash(scope: tuple[str, str], as_of: datetime, window: int,
                   eligible: list[CurveRecord], excluded: list[ExcludedRecord]) -> str:
    payload = {
        "scope": list(scope),
        "as_of": as_of.isoformat(),
        "window_seconds": window,
        "eligible": eligible,
        "excluded": [{"reference_code": e.reference_code, "reason": e.reason,
                      "detail": e.detail} for e in excluded],
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def freeze_scope(scope: tuple[str, str], pool: list[CurveRecord],
                 as_of: datetime, window_seconds: int) -> FrozenScope:
    blend_code, roaster = scope
    candidates = sorted(
        (record for record in pool
         if record.blend_code == blend_code and record.roaster == roaster),
        key=lambda record: (record.roast_day.isoformat(), record.cup_class,
                            record.reference_code),
    )
    excluded: list[ExcludedRecord] = []
    computable: list[CurveRecord] = []
    seen: set[str] = set()
    for record in candidates:
        if record.reference_code in seen:
            excluded.append(ExcludedRecord(
                record.reference_code, "duplicate",
                "重复参考编号，冻结时仅保留首次出现的记录"))
            continue
        seen.add(record.reference_code)
        if record.received_at is not None and record.received_at > as_of:
            excluded.append(ExcludedRecord(
                record.reference_code, "late_arrival",
                f"到达时间 {record.received_at.isoformat()} 晚于开评时刻 "
                f"{as_of.isoformat()}，本次不纳入，留待下次评估"))
            continue
        if not both_methods_computable(record.points, window_seconds):
            excluded.append(ExcludedRecord(
                record.reference_code, "not_computable",
                "两法之一无法从该曲线计算（末分钟窗口不足或斜率非有限）"))
            continue
        computable.append(record)

    labels_by_day: dict[date, set[str]] = defaultdict(set)
    for record in computable:
        labels_by_day[record.roast_day].add(record.cup_class)
    complete_days = tuple(sorted(
        day.isoformat() for day, labels in labels_by_day.items()
        if labels == REQUIRED_CUP_CLASSES
    ))
    complete_day_set = {date.fromisoformat(day) for day in complete_days}
    eligible = [record for record in computable if record.roast_day in complete_day_set]
    for record in computable:
        if record.roast_day not in complete_day_set:
            excluded.append(ExcludedRecord(
                record.reference_code, "incomplete_day",
                f"{record.roast_day.isoformat()} 未同时包含 "
                "underdeveloped/balanced/overdeveloped 三个杯测级别"))

    gate = CalibrationGate(
        complete_days=complete_days,
        usable_references=len(eligible),
        required_days=MIN_SAMPLE_DAYS,
        required_references=MIN_REFERENCES,
    )
    digest = _manifest_hash(scope, as_of, window_seconds, eligible, excluded)
    sample = tuple(eligible) if gate.passed else ()
    return FrozenScope(
        blend_code=blend_code,
        roaster=roaster,
        sample_id=f"RS-{blend_code}-{roaster}-{digest[:12]}",
        frozen_at=as_of,
        window_seconds=window_seconds,
        sample=sample,
        eligible=tuple(eligible),
        excluded=tuple(excluded),
        gate=gate,
        manifest_sha256=digest,
    )


def discover_scopes(records: list[CurveRecord],
                   blends: set[str] | None = None,
                   roasters: set[str] | None = None) -> list[tuple[str, str]]:
    scopes = {(record.blend_code, record.roaster) for record in records}
    if blends is not None:
        scopes = {scope for scope in scopes if scope[0] in blends}
    if roasters is not None:
        scopes = {scope for scope in scopes if scope[1] in roasters}
    return sorted(scopes)


# ---------------------------------------------------------------------------
# Shared folds and paired method evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnalysisRow:
    record: CurveRecord
    base_features: RoastFeatures


@dataclass(frozen=True)
class FoldPlan:
    fold: int
    train_index: tuple[int, ...]
    test_index: tuple[int, ...]
    test_days: tuple[str, ...]


@dataclass(frozen=True)
class FoldResult:
    fold: int
    test_days: tuple[str, ...]
    test_size: int
    balanced_accuracy: float


@dataclass(frozen=True)
class RiseValue:
    reference_code: str
    value: float


@dataclass(frozen=True)
class MethodResult:
    method: str
    label: str
    mean_balanced_accuracy: float
    folds: tuple[FoldResult, ...]
    rise_values: tuple[RiseValue, ...]


@dataclass(frozen=True)
class AttemptLog:
    attempt: int
    status: str
    error: str | None = None


@dataclass(frozen=True)
class LegacyReconciliation:
    compared: int
    matched: int
    max_abs_delta: float | None
    mismatches: tuple[dict, ...]


@dataclass(frozen=True)
class ScopeReport:
    blend_code: str
    roaster: str
    sample_id: str
    manifest_sha256: str
    status: str  # evaluated | insufficient_samples | failed
    freeze: FrozenScope
    shared_folds: tuple[FoldPlan, ...] = ()
    methods: dict[str, MethodResult] = field(default_factory=dict)
    comparison: dict | None = None
    lineage_counts: dict[str, int] = field(default_factory=dict)
    legacy_reconciliation: LegacyReconciliation | None = None
    attempts: tuple[AttemptLog, ...] = ()
    error: str | None = None
    gate_reason: str | None = None


@dataclass(frozen=True)
class StudyReport:
    run_id: str
    source: str
    as_of: datetime
    window_seconds: int
    record_count: int
    scope_reports: tuple[ScopeReport, ...]
    overall_status: str


def prepare_rows(sample: tuple[CurveRecord, ...]) -> list[AnalysisRow]:
    return [
        AnalysisRow(
            record=record,
            base_features=feature_values(record.points, record.first_crack_seconds),
        )
        for record in sample
    ]


def shared_fold_plans(rows: list[AnalysisRow], n_splits: int = MIN_SAMPLE_DAYS) -> list[FoldPlan]:
    groups = [row.record.roast_day.isoformat() for row in rows]
    splitter = GroupKFold(n_splits=n_splits)
    plans: list[FoldPlan] = []
    for fold, (train_index, test_index) in enumerate(
        splitter.split(list(range(len(rows))), [row.record.cup_class for row in rows], groups),
        start=1,
    ):
        plans.append(FoldPlan(
            fold=fold,
            train_index=tuple(int(i) for i in train_index),
            test_index=tuple(int(i) for i in test_index),
            test_days=tuple(sorted({groups[i] for i in test_index})),
        ))
    return plans


def _method_vector(row: AnalysisRow, method: str, window_seconds: int):
    base_row = row.base_features.row()
    if method == METHOD_ORIGINAL:
        rise = original_rise_rate(row.record.points)
    elif method == METHOD_LAST_MINUTE_FIT:
        rise = last_minute_fit_rise_rate(row.record.points, window_seconds)
    else:  # pragma: no cover - guarded by METHOD_ORDER
        raise StudyInputError(f"unknown rise method {method!r}")
    vector = base_row[:RISE_FEATURE_INDEX] + (rise,) + base_row[RISE_FEATURE_INDEX + 1:]
    return list(vector), rise


def evaluate_method(rows: list[AnalysisRow], method: str,
                    fold_plans: list[FoldPlan], window_seconds: int) -> MethodResult:
    """Fit the unchanged production forest config on one rise definition."""
    vectors: list[list[float]] = []
    labels: list[str] = []
    rises: list[RiseValue] = []
    for row in rows:
        vector, rise = _method_vector(row, method, window_seconds)
        vectors.append(vector)
        labels.append(row.record.cup_class)
        rises.append(RiseValue(row.record.reference_code, round(rise, 6)))

    fold_results: list[FoldResult] = []
    for plan in fold_plans:
        train_vectors = [vectors[i] for i in plan.train_index]
        train_labels = [labels[i] for i in plan.train_index]
        test_vectors = [vectors[i] for i in plan.test_index]
        test_labels = [labels[i] for i in plan.test_index]
        classifier = make_forest()
        classifier.fit(train_vectors, train_labels)
        predictions = classifier.predict(test_vectors)
        balanced = balanced_accuracy_score(test_labels, predictions)
        fold_results.append(FoldResult(
            fold=plan.fold,
            test_days=plan.test_days,
            test_size=len(plan.test_index),
            balanced_accuracy=round(float(balanced), 5),
        ))
    mean_balanced = round(
        sum(fold.balanced_accuracy for fold in fold_results) / len(fold_results), 5
    )
    return MethodResult(
        method=method,
        label=METHOD_LABELS[method],
        mean_balanced_accuracy=mean_balanced,
        folds=tuple(fold_results),
        rise_values=tuple(rises),
    )


def _run_with_retry(operation, *args, max_attempts: int, **kwargs):
    attempts: list[AttemptLog] = []
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            result = operation(*args, **kwargs)
            attempts.append(AttemptLog(attempt=attempt, status="ok"))
            return result, tuple(attempts), None
        except Exception as exc:  # computation failure: retry the SAME frozen sample
            attempts.append(AttemptLog(
                attempt=attempt, status="failed",
                error=f"{type(exc).__name__}: {exc}",
            ))
            last_error = exc
    return None, tuple(attempts), last_error


def _reconcile_legacy(sample: tuple[CurveRecord, ...],
                      original_result: MethodResult) -> LegacyReconciliation | None:
    legacy_records = [record for record in sample if record.legacy_final_rise is not None]
    if not legacy_records:
        return None
    mismatches: list[dict] = []
    deltas: list[float] = []
    matched = 0
    for record in legacy_records:
        recomputed = original_rise_rate(record.points)
        stored = float(record.legacy_final_rise)
        delta = recomputed - stored
        deltas.append(abs(delta))
        if abs(delta) <= 1e-6:
            matched += 1
        else:
            mismatches.append({
                "reference_code": record.reference_code,
                "stored_original_rise": round(stored, 6),
                "recomputed_from_backfill_curve": round(recomputed, 6),
                "delta": round(delta, 6),
            })
    return LegacyReconciliation(
        compared=len(legacy_records),
        matched=matched,
        max_abs_delta=round(max(deltas), 6) if deltas else None,
        mismatches=tuple(mismatches),
    )


def _evaluate_scope(frozen: FrozenScope, max_attempts: int) -> ScopeReport:
    lineage_counts = {
        LINEAGE_NEW_ORIGINAL: 0,
        LINEAGE_LEGACY_BACKFILL: 0,
    }
    for record in frozen.sample:
        lineage_counts[record.lineage] = lineage_counts.get(record.lineage, 0) + 1

    if not frozen.gate.passed:
        gate = frozen.gate
        reason = (
            f"完整杯测日 {len(gate.complete_days)}/{gate.required_days}，"
            f"校准参考 {gate.usable_references}/{gate.required_references}；"
            "凑不齐校准样本，本范围不给结论"
        )
        return ScopeReport(
            blend_code=frozen.blend_code, roaster=frozen.roaster,
            sample_id=frozen.sample_id, manifest_sha256=frozen.manifest_sha256,
            status="insufficient_samples", freeze=frozen,
            lineage_counts=lineage_counts, gate_reason=reason,
        )

    rows = prepare_rows(frozen.sample)
    fold_plans = shared_fold_plans(rows)

    original_result, attempts_original, error_original = _run_with_retry(
        evaluate_method, rows, METHOD_ORIGINAL, fold_plans, frozen.window_seconds,
        max_attempts=max_attempts,
    )
    fit_result, attempts_fit, error_fit = _run_with_retry(
        evaluate_method, rows, METHOD_LAST_MINUTE_FIT, fold_plans, frozen.window_seconds,
        max_attempts=max_attempts,
    )
    attempts = attempts_original + attempts_fit

    if original_result is None or fit_result is None:
        error = "; ".join(
            str(error) for error in (error_original, error_fit) if error is not None
        )
        return ScopeReport(
            blend_code=frozen.blend_code, roaster=frozen.roaster,
            sample_id=frozen.sample_id, manifest_sha256=frozen.manifest_sha256,
            status="failed", freeze=frozen, shared_folds=tuple(fold_plans),
            lineage_counts=lineage_counts, attempts=attempts,
            error=f"计算重试 {max_attempts} 次后仍失败，本次冻结样本不变：{error}",
        )

    legacy = _reconcile_legacy(frozen.sample, original_result)
    original_folds = {fold.fold: fold for fold in original_result.folds}
    fit_folds = {fold.fold: fold for fold in fit_result.folds}
    fold_deltas = [
        round(fit_folds[plan.fold].balanced_accuracy
              - original_folds[plan.fold].balanced_accuracy, 5)
        for plan in fold_plans
    ]
    mean_delta = round(fit_result.mean_balanced_accuracy
                       - original_result.mean_balanced_accuracy, 5)
    comparison = {
        "fold_delta_last_minus_original": fold_deltas,
        "mean_delta_last_minus_original": mean_delta,
        "mean_balanced_accuracy": {
            METHOD_ORIGINAL: original_result.mean_balanced_accuracy,
            METHOD_LAST_MINUTE_FIT: fit_result.mean_balanced_accuracy,
        },
        "higher_mean_method": (
            METHOD_LAST_MINUTE_FIT if mean_delta > 0
            else METHOD_ORIGINAL if mean_delta < 0
            else "tie"
        ),
    }
    return ScopeReport(
        blend_code=frozen.blend_code, roaster=frozen.roaster,
        sample_id=frozen.sample_id, manifest_sha256=frozen.manifest_sha256,
        status="evaluated", freeze=frozen, shared_folds=tuple(fold_plans),
        methods={METHOD_ORIGINAL: original_result,
                 METHOD_LAST_MINUTE_FIT: fit_result},
        comparison=comparison, lineage_counts=lineage_counts,
        legacy_reconciliation=legacy, attempts=attempts,
    )


def run_study(records: list[CurveRecord], *, as_of: datetime,
              window_seconds: int = WINDOW_SECONDS, max_attempts: int = 3,
              source: str = "unknown",
              blends: set[str] | None = None,
              roasters: set[str] | None = None) -> StudyReport:
    """Freeze one sample per scope at ``as_of`` and evaluate both methods."""
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=SHANGHAI)
    scopes = discover_scopes(records, blends=blends, roasters=roasters)
    scope_reports = tuple(
        _evaluate_scope(
            freeze_scope(scope, records, as_of, window_seconds), max_attempts
        )
        for scope in scopes
    )
    run_material = {
        "as_of": as_of.isoformat(),
        "window_seconds": window_seconds,
        "scopes": [
            {"scope": [report.blend_code, report.roaster],
             "manifest_sha256": report.manifest_sha256}
            for report in scope_reports
        ],
    }
    run_id = "STUDY-" + hashlib.sha256(
        _canonical_json(run_material).encode("utf-8")
    ).hexdigest()[:16]
    overall = "failed" if any(report.status == "failed" for report in scope_reports) else "completed"
    return StudyReport(
        run_id=run_id,
        source=source,
        as_of=as_of,
        window_seconds=window_seconds,
        record_count=len(records),
        scope_reports=scope_reports,
        overall_status=overall,
    )


# ---------------------------------------------------------------------------
# JSON / Markdown rendering
# ---------------------------------------------------------------------------


def _fold_dict(fold: FoldResult) -> dict:
    return {
        "fold": fold.fold,
        "test_days": list(fold.test_days),
        "test_size": fold.test_size,
        "balanced_accuracy": fold.balanced_accuracy,
    }


def method_to_dict(result: MethodResult) -> dict:
    return {
        "method": result.method,
        "label": result.label,
        "mean_balanced_accuracy": result.mean_balanced_accuracy,
        "folds": [_fold_dict(fold) for fold in result.folds],
        "rise_values": [{"reference_code": item.reference_code, "final_rise": item.value}
                         for item in result.rise_values],
    }


def scope_to_dict(report: ScopeReport) -> dict:
    freeze = report.freeze
    payload = {
        "blend_code": report.blend_code,
        "roaster": report.roaster,
        "sample_id": report.sample_id,
        "manifest_sha256": report.manifest_sha256,
        "status": report.status,
        "freeze": {
            "frozen_at": freeze.frozen_at.isoformat(),
            "window_seconds": freeze.window_seconds,
            "selected_count": len(freeze.sample),
            "calibration_eligible_count": len(freeze.eligible),
            "complete_days": list(freeze.gate.complete_days),
            "excluded": [
                {"reference_code": item.reference_code, "reason": item.reason,
                 "detail": item.detail}
                for item in freeze.excluded
            ],
            "late_arrival_codes": list(freeze.late_codes),
        },
        "calibration_gate": {
            "complete_days": list(freeze.gate.complete_days),
            "complete_day_count": len(freeze.gate.complete_days),
            "usable_references": freeze.gate.usable_references,
            "required_days": freeze.gate.required_days,
            "required_references": freeze.gate.required_references,
            "passed": freeze.gate.passed,
        },
        "lineage_counts": report.lineage_counts,
        "attempts": [{"attempt": item.attempt, "status": item.status,
                      "error": item.error} for item in report.attempts],
    }
    if report.gate_reason is not None:
        payload["reason"] = report.gate_reason
    if report.error is not None:
        payload["error"] = report.error
    if report.shared_folds:
        payload["shared_folds"] = [
            {"fold": plan.fold, "test_days": list(plan.test_days),
             "train_size": len(plan.train_index), "test_size": len(plan.test_index)}
            for plan in report.shared_folds
        ]
    if report.methods:
        payload["methods"] = {
            method: method_to_dict(result) for method, result in report.methods.items()
        }
    if report.comparison is not None:
        payload["comparison"] = report.comparison
    if report.legacy_reconciliation is not None:
        recon = report.legacy_reconciliation
        payload["legacy_reconciliation"] = {
            "compared": recon.compared,
            "matched": recon.matched,
            "max_abs_delta": recon.max_abs_delta,
            "mismatches": list(recon.mismatches),
        }
    return payload


def report_to_dict(report: StudyReport) -> dict:
    return {
        "report_type": "rise_rate_method_comparison",
        "schema_version": 1,
        "run_id": report.run_id,
        "source": report.source,
        "overall_status": report.overall_status,
        "as_of": report.as_of.isoformat(),
        "window_seconds": report.window_seconds,
        "method_definitions": {
            METHOD_ORIGINAL: METHOD_LABELS[METHOD_ORIGINAL]
            + "，与 domain.features.extract 同一公式（末两点）",
            METHOD_LAST_MINUTE_FIT: METHOD_LABELS[METHOD_LAST_MINUTE_FIT]
            + f"，窗口 {report.window_seconds}s，最小二乘斜率×60",
        },
        "calibration_rule": {
            "scope": "same blend_code and roaster",
            "complete_day_requires_all_three_cup_classes": True,
            "min_complete_days": MIN_SAMPLE_DAYS,
            "min_references": MIN_REFERENCES,
            "cv": f"GroupKFold(n_splits={MIN_SAMPLE_DAYS}) grouped by roast_day",
            "model": "RandomForestClassifier(n_estimators=72, max_depth=5, "
                     "min_samples_leaf=2, class_weight='balanced', random_state=89)",
            "shared_sample_and_folds": True,
        },
        "input_record_count": report.record_count,
        "scope_count": len(report.scope_reports),
        "scopes": [scope_to_dict(item) for item in report.scope_reports],
    }


def _ba(value: float) -> str:
    return f"{value:.5f}"


def render_markdown(report: StudyReport) -> str:
    lines: list[str] = []
    lines.append("# 末段升温率两法对照评估")
    lines.append("")
    lines.append(f"- 运行编号：`{report.run_id}`")
    lines.append(f"- 数据来源：`{report.source}`；输入参考记录 {report.record_count} 条")
    lines.append(f"- 开评时刻（样本冻结）：{report.as_of.isoformat()}")
    lines.append(f"- 末分钟拟合窗口：{report.window_seconds} 秒")
    lines.append("- 共用规则：同拼方同滚筒；仅纳入两法均可计算的曲线；"
                 "两法共用冻结样本与按烘焙日 GroupKFold 留出折；"
                 "每日期须含三个杯测级别，至少 3 个完整日、18 条参考；"
                 "凑不齐校准样本的范围不给结论。")
    lines.append(f"- 总体状态：**{report.overall_status}**"
                 + ("（存在计算失败的范围，本次不输出该范围结果）"
                    if report.overall_status == "failed" else ""))
    lines.append("")

    for scope in report.scope_reports:
        title = f"## 拼方 `{scope.blend_code}` × 滚筒 `{scope.roaster}`"
        lines.append(title)
        lines.append("")
        lines.append(f"- 冻结样本编号：`{scope.sample_id}`")
        lines.append(f"- 清单 SHA-256：`{scope.manifest_sha256}`")
        lines.append(f"- 曲线谱系：新参考原曲线 {scope.lineage_counts.get(LINEAGE_NEW_ORIGINAL, 0)} 条，"
                     f"旧参考补传曲线 {scope.lineage_counts.get(LINEAGE_LEGACY_BACKFILL, 0)} 条")
        excluded = scope.freeze.excluded
        if excluded:
            reason_counts: dict[str, int] = defaultdict(int)
            for item in excluded:
                reason_counts[item.reason] += 1
            summary = "，".join(f"{reason}×{count}" for reason, count in
                                sorted(reason_counts.items()))
            lines.append(f"- 冻结时排除：{len(excluded)} 条（{summary}）")
            late = scope.freeze.late_codes
            if late:
                lines.append(f"  - 迟到记录留待下次：{', '.join('`' + code + '`' for code in late)}")
        else:
            lines.append("- 冻结时排除：0 条")

        if scope.status == "insufficient_samples":
            lines.append("")
            lines.append("### 结论：样本不足，不予评估")
            lines.append("")
            lines.append(f"> {scope.gate_reason}")
            lines.append("")
            lines.append("| 校准条件 | 实际 | 要求 |")
            lines.append("|---|---|---|")
            gate = scope.freeze.gate
            lines.append(f"| 完整杯测日 | {len(gate.complete_days)}（{', '.join(gate.complete_days) or '无'}） "
                         f"| ≥ {gate.required_days} |")
            lines.append(f"| 完整日内参考数 | {gate.usable_references} | ≥ {gate.required_references} |")
            if excluded:
                lines.append("")
                lines.append("排除明细：")
                for item in excluded:
                    lines.append(f"- `{item.reference_code}` [{item.reason}] {item.detail}")
            lines.append("")
            continue

        if scope.status == "failed":
            lines.append("")
            lines.append("### 结论：计算失败，两法结果均不输出")
            lines.append("")
            lines.append(f"> {scope.error}")
            lines.append("")
            lines.append("重试记录（样本未更换）：")
            for attempt in scope.attempts:
                lines.append(f"- 第 {attempt.attempt} 次：{attempt.status}"
                              + (f" — {attempt.error}" if attempt.error else ""))
            lines.append("")
            continue

        lines.append("")
        lines.append("### 共用留出折（两法完全相同）")
        lines.append("")
        lines.append("| 折 | 留出烘焙日 | 训练条数 | 测试条数 |")
        lines.append("|---|---|---|---|")
        for plan in scope.shared_folds:
            lines.append(f"| {plan.fold} | {', '.join(plan.test_days)} | "
                          f"{len(plan.train_index)} | {len(plan.test_index)} |")
        lines.append("")
        lines.append("### 逐折平衡准确率")
        lines.append("")
        lines.append("| 折 | 留出烘焙日 | 原升速算法 | 末分钟拟合 | 差值（拟合−原） |")
        lines.append("|---|---|---|---|---|")
        orig = scope.methods[METHOD_ORIGINAL]
        fitted = scope.methods[METHOD_LAST_MINUTE_FIT]
        orig_by_fold = {fold.fold: fold for fold in orig.folds}
        fit_by_fold = {fold.fold: fold for fold in fitted.folds}
        for plan in scope.shared_folds:
            oa = orig_by_fold[plan.fold].balanced_accuracy
            fa = fit_by_fold[plan.fold].balanced_accuracy
            delta = round(fa - oa, 5)
            lines.append(f"| {plan.fold} | {', '.join(plan.test_days)} | "
                         f"{_ba(oa)} | {_ba(fa)} | {delta:+.5f} |")
        lines.append(f"| **均值** | 全部折 | **{_ba(orig.mean_balanced_accuracy)}** | "
                     f"**{_ba(fitted.mean_balanced_accuracy)}** | "
                     f"**{scope.comparison['mean_delta_last_minus_original']:+.5f}** |")
        lines.append("")
        higher = scope.comparison["higher_mean_method"]
        verdict = {"original": "原升速算法均值更高",
                   METHOD_LAST_MINUTE_FIT: "末分钟拟合均值更高",
                   "tie": "两法均值持平"}[higher]
        lines.append(f"- 配对比较：{verdict}（逐折差值见上表，正值表示末分钟拟合更优）。")
        lines.append("- 日常炉次评分仍使用 `domain.features.extract` 原升速算法，本次研究不改变放行口径。")

        recon = scope.legacy_reconciliation
        if recon is not None:
            lines.append("")
            lines.append("### 旧参考补传曲线回算原特征核对")
            lines.append("")
            lines.append(f"- 核对 {recon.compared} 条旧参考；与库内原特征一致 {recon.matched} 条；"
                         f"最大绝对偏差 {recon.max_abs_delta} °C/min。")
            for mismatch in recon.mismatches[:10]:
                lines.append(
                    f"  - `{mismatch['reference_code']}`：库内原升速 "
                    f"{mismatch['stored_original_rise']}，补传曲线按原算法回算 "
                    f"{mismatch['recomputed_from_backfill_curve']}，"
                    f"Δ={mismatch['delta']:+.4f}")
            if len(recon.mismatches) > 10:
                lines.append(f"  - 其余 {len(recon.mismatches) - 10} 条见 report.json")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("本报告由冻结样本清单驱动；重复运行同一开评时刻与同一语料应得到相同 run_id 与指标。")
    return "\n".join(lines) + "\n"
