"""Pure probe feature extraction shared by archive intake and live batches."""
from dataclasses import asdict, dataclass
from statistics import fmean

from domain.contracts import TraceIn

FEATURE_NAMES = (
    "drop_seconds", "drop_celsius", "development_percent",
    "final_rise_celsius_per_min", "mean_exhaust_celsius",
)


@dataclass(frozen=True)
class RoastFeatures:
    drop_seconds: int
    drop_celsius: float
    development_percent: float
    final_rise_celsius_per_min: float
    mean_exhaust_celsius: float

    def row(self):
        return tuple(getattr(self, key) for key in FEATURE_NAMES)

    def describe(self):
        return asdict(self)


def feature_values(points, first_crack_seconds: int) -> RoastFeatures:
    """Compute the five sealed features from ordered probe points.

    The original rise-rate algorithm is the slope of the final two readings;
    the rise-study module supplies alternative rise values while keeping the
    other four features identical.
    """
    before_drop, drop = points[-2:]
    development = [point for point in points if point.seconds >= first_crack_seconds]
    return RoastFeatures(
        drop_seconds=drop.seconds,
        drop_celsius=drop.bean_celsius,
        development_percent=100 * (drop.seconds - first_crack_seconds) / drop.seconds,
        final_rise_celsius_per_min=(drop.bean_celsius - before_drop.bean_celsius) * 60
        / (drop.seconds - before_drop.seconds),
        mean_exhaust_celsius=fmean(point.exhaust_celsius for point in development),
    )


def extract(trace: TraceIn) -> RoastFeatures:
    return feature_values(trace.points, trace.first_crack_seconds)


def from_record(row: dict) -> RoastFeatures:
    return RoastFeatures(**{key: row[key] for key in FEATURE_NAMES})
