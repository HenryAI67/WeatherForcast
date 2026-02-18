"""Open-Meteo GFS 31-member ensemble API client."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional

import aiohttp
import numpy as np

logger = logging.getLogger(__name__)

ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
NUM_MEMBERS = 31


def _member_keys() -> list[str]:
    """Return the 31 ensemble member keys as Open-Meteo names them."""
    # Member 0 = 'temperature_2m', members 1-30 = 'temperature_2m_member01' .. '_member30'
    keys = ["temperature_2m"]
    for m in range(1, NUM_MEMBERS):
        keys.append(f"temperature_2m_member{m:02d}")
    return keys


class OpenMeteoClient:
    """Fetches probabilistic weather forecasts from Open-Meteo ensemble API."""

    def __init__(self):
        self._session: Optional[aiohttp.ClientSession] = None

    async def _ensure_session(self):
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=20)
            )

    async def get_ensemble_forecast(
        self, lat: float, lon: float, forecast_days: int = 3
    ) -> dict:
        """
        Fetch raw 31-member ensemble forecast.

        Returns:
            {
                'hourly': {
                    'time': [...],
                    'temperature_2m_member0': [...],
                    ...
                    'temperature_2m_member30': [...]
                }
            }
        """
        await self._ensure_session()

        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "temperature_2m",
            "models": "gfs_seamless",
            "forecast_days": forecast_days,
            "temperature_unit": "fahrenheit",
        }

        try:
            async with self._session.get(ENSEMBLE_URL, params=params) as resp:
                resp.raise_for_status()
                data = await resp.json()
                return data
        except Exception as e:
            logger.error("Open-Meteo ensemble fetch failed: %s", e)
            return {}

    async def get_bucket_probability(
        self,
        lat: float,
        lon: float,
        target_date: datetime,
        bucket_low: float,
        bucket_high: float,
        metric: str = "temperature_high",
    ) -> float:
        """
        Calculate probability of temperature falling in [bucket_low, bucket_high)
        using ensemble member distribution.

        Returns probability 0.0-1.0.
        """
        days_ahead = max(1, (target_date.date() - datetime.utcnow().date()).days + 1)
        data = await self.get_ensemble_forecast(lat, lon, forecast_days=min(days_ahead + 1, 7))

        if not data or "hourly" not in data:
            return 0.0

        hourly = data["hourly"]
        times = hourly.get("time", [])

        # Find indices for the target date
        target_str = target_date.strftime("%Y-%m-%d")
        date_indices = [i for i, t in enumerate(times) if t.startswith(target_str)]

        if not date_indices:
            logger.warning("No data for target date %s", target_str)
            return 0.0

        # Extract max/min temperature per ensemble member for the target date
        member_extremes = []
        for key in _member_keys():
            if key not in hourly:
                continue
            member_temps = hourly[key]
            day_temps = [member_temps[i] for i in date_indices if i < len(member_temps) and member_temps[i] is not None]
            if not day_temps:
                continue

            if metric == "temperature_high":
                member_extremes.append(max(day_temps))
            elif metric == "temperature_low":
                member_extremes.append(min(day_temps))
            else:
                # For precipitation or other, use mean
                member_extremes.append(sum(day_temps) / len(day_temps))

        if not member_extremes:
            return 0.0

        # Count members in bucket (Laplace smoothing)
        in_bucket = sum(1 for t in member_extremes if bucket_low <= t < bucket_high)
        prob = (in_bucket + 1) / (len(member_extremes) + 2)

        logger.debug(
            "Open-Meteo bucket [%.1f, %.1f): %d/%d members → prob=%.3f",
            bucket_low, bucket_high, in_bucket, len(member_extremes), prob,
        )

        return prob

    async def get_full_distribution(
        self,
        lat: float,
        lon: float,
        target_date: datetime,
        metric: str = "temperature_high",
    ) -> list[float]:
        """
        Get all ensemble member extreme values for a target date.
        Returns list of temperatures (one per member).
        """
        days_ahead = max(1, (target_date.date() - datetime.utcnow().date()).days + 1)
        data = await self.get_ensemble_forecast(lat, lon, forecast_days=min(days_ahead + 1, 7))

        if not data or "hourly" not in data:
            return []

        hourly = data["hourly"]
        times = hourly.get("time", [])
        target_str = target_date.strftime("%Y-%m-%d")
        date_indices = [i for i, t in enumerate(times) if t.startswith(target_str)]

        if not date_indices:
            return []

        member_extremes = []
        for key in _member_keys():
            if key not in hourly:
                continue
            member_temps = hourly[key]
            day_temps = [member_temps[i] for i in date_indices if i < len(member_temps) and member_temps[i] is not None]
            if not day_temps:
                continue

            if metric == "temperature_high":
                member_extremes.append(max(day_temps))
            elif metric == "temperature_low":
                member_extremes.append(min(day_temps))
            else:
                member_extremes.append(sum(day_temps) / len(day_temps))

        return member_extremes

    async def get_precipitation_probability(
        self, lat: float, lon: float, target_date: datetime
    ) -> dict:
        """Get precipitation probability and amounts."""
        await self._ensure_session()

        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": "precipitation_sum,precipitation_probability_max",
            "forecast_days": 7,
            "temperature_unit": "fahrenheit",
            "precipitation_unit": "inch",
        }

        try:
            async with self._session.get(FORECAST_URL, params=params) as resp:
                resp.raise_for_status()
                data = await resp.json()

            daily = data.get("daily", {})
            times = daily.get("time", [])
            target_str = target_date.strftime("%Y-%m-%d")

            for i, t in enumerate(times):
                if t == target_str:
                    return {
                        "precip_sum": daily.get("precipitation_sum", [0])[i] or 0,
                        "precip_prob": (daily.get("precipitation_probability_max", [0])[i] or 0) / 100,
                    }

            return {"precip_sum": 0, "precip_prob": 0}

        except Exception as e:
            logger.error("Precipitation fetch failed: %s", e)
            return {"precip_sum": 0, "precip_prob": 0}

    async def close(self):
        if self._session:
            await self._session.close()
