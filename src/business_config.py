"""Configurable financial and operational scenario assumptions."""

from dataclasses import dataclass, asdict
from numbers import Real, Integral
import math
from decimal import Decimal, ROUND_CEILING

from src.config import (
    BASE_FAILURE_COST,
    BASE_MAINTENANCE_COST,
    MAINTENANCE_SEVERITY_MULTIPLIER,
    SEVERITY_THRESHOLDS,
    MAINTENANCE_DURATION_HOURS,
    HIGH_RISK_THRESHOLD,
    MAX_SELECTIONS,
    MAX_HOURS,
    MIN_HIGH_RISK_COVERAGE,
)


def validate_number(name, value, minimum=0, maximum=None):

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number")

    if value < minimum:
        raise ValueError(
            f"{name} must be at least {minimum}"
        )

    if maximum is not None and value > maximum:
        raise ValueError(
            f"{name} must not exceed {maximum}"
        )



def required_high_risk_selections(coverage, count):
    """Calculate the minimum integer risk requirement."""

    validate_number(
        "Minimum high-risk coverage",
        coverage,
        minimum=0,
        maximum=1,
    )

    if (
        isinstance(count, bool)
        or not isinstance(count, Integral)
        or count < 0
    ):
        raise ValueError(
            "High-risk count must be a non-negative integer"
        )

    product = Decimal(str(coverage)) * int(count)

    return int(
        product.to_integral_value(
            rounding=ROUND_CEILING
        )
    )


@dataclass(frozen=True)
class BusinessScenario:

    base_failure_cost: float = BASE_FAILURE_COST

    base_maintenance_cost: float = BASE_MAINTENANCE_COST

    maintenance_severity_multiplier: float = (
        MAINTENANCE_SEVERITY_MULTIPLIER
    )

    max_hours: float = MAX_HOURS

    max_selections: int = MAX_SELECTIONS

    high_risk_threshold: float = HIGH_RISK_THRESHOLD

    min_high_risk_coverage: float = (
        MIN_HIGH_RISK_COVERAGE
    )

    severity_thresholds: tuple = SEVERITY_THRESHOLDS

    maintenance_duration_hours: tuple = (
        MAINTENANCE_DURATION_HOURS
    )

    def __post_init__(self):

        validate_number(
            "Base failure cost",
            self.base_failure_cost
        )

        validate_number(
            "Base maintenance cost",
            self.base_maintenance_cost
        )

        validate_number(
            "Maintenance severity multiplier",
            self.maintenance_severity_multiplier
        )

        validate_number(
            "Available maintenance hours",
            self.max_hours
        )

        if (
            isinstance(self.max_selections, bool)
            or not isinstance(self.max_selections, Integral)
            or self.max_selections < 0
        ):
            raise ValueError(
                "Maximum selections must be "
                "a non-negative integer"
            )

        validate_number(
            "High-risk threshold",
            self.high_risk_threshold,
            minimum=0,
            maximum=1
        )

        validate_number(
            "Minimum high-risk coverage",
            self.min_high_risk_coverage,
            minimum=0,
            maximum=1
        )

        thresholds = self.severity_thresholds
        durations = self.maintenance_duration_hours

        if not isinstance(thresholds, tuple):
            raise ValueError(
                "Severity thresholds must be a tuple"
            )

        if not isinstance(durations, tuple):
            raise ValueError(
                "Maintenance durations must be a tuple"
            )

        if len(thresholds) != 3 or len(durations) != 4:
            raise ValueError(
                "Expected three severity thresholds "
                "and four maintenance durations"
            )

        for threshold in thresholds:
            validate_number(
                "Severity threshold", threshold
            )

        if any(
            a >= b
            for a, b in zip(
                thresholds[:-1], thresholds[1:]
            )
        ):
            raise ValueError(
                "Severity thresholds must be "
                "strictly increasing"
            )

        for duration in durations:

            validate_number(
                "Maintenance duration", duration
            )

            if duration <= 0:
                raise ValueError(
                    "Maintenance durations must be positive"
                )

        if any(
            a > b
            for a, b in zip(
                durations[:-1], durations[1:]
            )
        ):
            raise ValueError(
                "Maintenance durations must be non-decreasing"
            )

    def to_dict(self):
        """Export scenario assumptions for reporting."""
        return asdict(self)


DEFAULT_SCENARIO = BusinessScenario()
