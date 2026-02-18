"""
Canonical market parser for weather markets.

Extracts city, date, metric, and buckets from market titles AND outcome names.
Works for both Polymarket and Kalshi formats.

Examples:
  "Highest temperature in NYC on February 19?" → city=NYC, date=2026-02-19, metric=temperature_high
  Outcomes: "30-35°F", "35-40°F" → buckets=[(30,35), (35,40)]
  Outcomes: "Yes", "No" with title "...above 42°F" → threshold bucket
  Kalshi ticker "KXHIGHNY-26FEB19-T42" → city=NYC, date=2026-02-19, threshold=42
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Optional

# City name normalization
CITY_ALIASES = {
    "nyc": "NYC",
    "new york": "NYC",
    "manhattan": "NYC",
    "central park": "NYC",
    "london": "London",
    "chicago": "Chicago",
    "seoul": "Seoul",
    "los angeles": "Los Angeles",
    "la": "Los Angeles",
}

# Patterns
_DATE_PATTERNS = [
    # "February 19" / "Feb 19" / "February 19, 2026"
    re.compile(r"(?:on\s+)?(\w+)\s+(\d{1,2})(?:\s*,?\s*(\d{4}))?", re.IGNORECASE),
    # "2026-02-19"
    re.compile(r"(\d{4})-(\d{2})-(\d{2})"),
]

_BUCKET_PATTERN = re.compile(r"(-?\d+(?:\.\d+)?)\s*[-–to]+\s*(-?\d+(?:\.\d+)?)\s*°?\s*([FfCc])?")
_THRESHOLD_ABOVE = re.compile(r"(?:above|over|>=?|≥)\s*(-?\d+(?:\.\d+)?)\s*°?\s*([FfCc])?", re.IGNORECASE)
_THRESHOLD_BELOW = re.compile(r"(?:below|under|<=?|≤)\s*(-?\d+(?:\.\d+)?)\s*°?\s*([FfCc])?", re.IGNORECASE)

_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

# Kalshi ticker parsing
_KALSHI_TICKER = re.compile(r"KX(HIGH|LOW|RAIN)(\w{2,3})-(\d{2})(\w{3})(\d{2})-T?(\d+)?")

KALSHI_CITY_MAP = {"NY": "NYC", "LON": "London", "CHI": "Chicago", "SEO": "Seoul"}


def parse_city(text: str, configured_cities: dict | None = None) -> str:
    """Extract city from text."""
    text_lower = text.lower()

    # Check configured cities first (most accurate)
    if configured_cities:
        for city_name, city_data in configured_cities.items():
            keywords = city_data.get("keywords", [city_name.lower()])
            for kw in keywords:
                if kw.lower() in text_lower:
                    return city_name

    # Fallback to known aliases
    for alias, canonical in CITY_ALIASES.items():
        if alias in text_lower:
            return canonical

    return ""


def parse_date(text: str) -> Optional[datetime]:
    """Extract date from text. Returns timezone-aware UTC datetime."""
    # Try ISO format first
    iso_match = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
    if iso_match:
        try:
            return datetime(
                int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3)),
                tzinfo=timezone.utc,
            )
        except ValueError:
            pass

    # Try natural language date
    for pattern in _DATE_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        groups = match.groups()

        # Check if first group is a month name
        month_str = groups[0].lower()
        if month_str in _MONTH_MAP:
            month = _MONTH_MAP[month_str]
            day = int(groups[1])
            year = int(groups[2]) if groups[2] else datetime.now(timezone.utc).year
            try:
                return datetime(year, month, day, tzinfo=timezone.utc)
            except ValueError:
                continue

    return None


def parse_metric(text: str) -> str:
    """Determine weather metric from text."""
    text_lower = text.lower()
    if any(kw in text_lower for kw in ["precipitation", "rain", "rainfall", "snow"]):
        return "precipitation"
    if any(kw in text_lower for kw in ["highest", "high temp", "maximum temp", "max temp"]):
        return "temperature_high"
    if any(kw in text_lower for kw in ["lowest", "low temp", "minimum temp", "min temp"]):
        return "temperature_low"
    if "temperature" in text_lower or "temp" in text_lower:
        return "temperature_high"  # default
    return ""


def parse_buckets_from_outcomes(outcome_names: list[str], market_title: str = "") -> list[tuple[float, float]]:
    """
    Extract temperature buckets from outcome names.

    Handles:
    - Range format: "30-35°F", "35-40°F"
    - Threshold format: "Above 42°F" → (42, 999)
    - Yes/No format: parse threshold from title
    """
    buckets = []

    for name in outcome_names:
        # Try range bucket
        match = _BUCKET_PATTERN.search(name)
        if match:
            low, high = float(match.group(1)), float(match.group(2))
            buckets.append((low, high))
            continue

        # Try threshold above
        match = _THRESHOLD_ABOVE.search(name)
        if match:
            threshold = float(match.group(1))
            buckets.append((threshold, threshold + 100))
            continue

        # Try threshold below
        match = _THRESHOLD_BELOW.search(name)
        if match:
            threshold = float(match.group(1))
            buckets.append((-100, threshold))
            continue

    # If no buckets from outcomes, try the market title (for Yes/No markets)
    if not buckets and market_title:
        match = _THRESHOLD_ABOVE.search(market_title)
        if match:
            threshold = float(match.group(1))
            buckets.append((threshold, threshold + 100))
        else:
            match = _THRESHOLD_BELOW.search(market_title)
            if match:
                threshold = float(match.group(1))
                buckets.append((-100, threshold))
        # Also try range in title
        if not buckets:
            match = _BUCKET_PATTERN.search(market_title)
            if match:
                low, high = float(match.group(1)), float(match.group(2))
                buckets.append((low, high))

    return buckets


def parse_kalshi_ticker(ticker: str) -> dict:
    """
    Parse a Kalshi ticker like KXHIGHNY-26FEB19-T42.

    Returns:
        {city, metric, date, threshold}
    """
    match = _KALSHI_TICKER.search(ticker)
    if not match:
        return {}

    metric_code = match.group(1)
    city_code = match.group(2)
    year_2d = int(match.group(3))
    month_str = match.group(4).lower()
    day = int(match.group(5))
    threshold = int(match.group(6)) if match.group(6) else None

    metric = {
        "HIGH": "temperature_high",
        "LOW": "temperature_low",
        "RAIN": "precipitation",
    }.get(metric_code, "")

    city = KALSHI_CITY_MAP.get(city_code, city_code)

    year = 2000 + year_2d
    month = _MONTH_MAP.get(month_str[:3], 0)

    date = None
    if month and day:
        try:
            date = datetime(year, month, day, tzinfo=timezone.utc)
        except ValueError:
            pass

    return {
        "city": city,
        "metric": metric,
        "date": date,
        "threshold": threshold,
    }


def canonicalize_event(
    title: str,
    outcome_names: list[str],
    platform: str = "",
    ticker: str = "",
    configured_cities: dict | None = None,
) -> dict:
    """
    Full canonical parse of a market event.

    Returns:
        {
            city: str,
            date: Optional[datetime],
            metric: str,
            buckets: list[tuple[float, float]],
            unit: str,
        }
    """
    result = {
        "city": "",
        "date": None,
        "metric": "",
        "buckets": [],
        "unit": "fahrenheit",
    }

    # Try Kalshi ticker first (most structured)
    if ticker:
        parsed = parse_kalshi_ticker(ticker)
        if parsed:
            result["city"] = parsed.get("city", "")
            result["date"] = parsed.get("date")
            result["metric"] = parsed.get("metric", "")
            if parsed.get("threshold"):
                result["buckets"] = [(parsed["threshold"], parsed["threshold"] + 5)]

    # Parse from title (fills in blanks)
    if not result["city"]:
        result["city"] = parse_city(title, configured_cities)
    if not result["date"]:
        result["date"] = parse_date(title)
    if not result["metric"]:
        result["metric"] = parse_metric(title)

    # Parse buckets from outcomes
    outcome_buckets = parse_buckets_from_outcomes(outcome_names, title)
    if outcome_buckets:
        result["buckets"] = outcome_buckets

    # Detect unit
    combined = title + " " + " ".join(outcome_names)
    if "°c" in combined.lower() or "celsius" in combined.lower():
        result["unit"] = "celsius"

    return result
