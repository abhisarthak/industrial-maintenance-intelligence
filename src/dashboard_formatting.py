"""Presentation-only formatting for business dashboards."""

import math


def format_inr(value):
    """Format INR values using compact Indian currency units."""

    value = float(value)

    if not math.isfinite(value):
        return "N/A"

    sign = "-" if value < 0 else ""
    amount = abs(value)

    if amount >= 10_000_000:
        return f"{sign}₹{amount / 10_000_000:,.2f} Cr"

    if amount >= 100_000:
        return f"{sign}₹{amount / 100_000:,.2f} L"

    if amount >= 1_000:
        return f"{sign}₹{amount / 1_000:,.2f} K"

    return f"{sign}₹{amount:,.2f}"
