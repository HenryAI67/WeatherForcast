"""NOAA National Weather Service API client."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)

NWS_BASE = "https://api.weather.gov"
USER_AGENT = "WeatherArbBot/2.0 (personal-use)"


class NWSClient:
    """Fetches probabilistic forecast data from NOAA NWS API."""

    def __init__(self):
        self._session: Optional[aiohttp.ClientSession] = None
        self._grid_cache: dict[str, dict] = {}  # (lat,lon) -> {office, gridX, gridY}

    async def _ensure_session(self):
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=15),
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "application/geo+json",
                },
            )

    async def _get_grid_point(self, lat: float, lon: float) -> dict:
        """Resolve lat/lon to NWS grid point. Cached."""
        cache_key = f"{lat:.4f},{lon:.4f}"
        if cache_key in self._grid_cache:
            return self._grid_cache[cache_key]

        await self._ensure_session()

        try:
            url = f"{NWS_BASE}/points/{lat:.4f},{lon:.4f}"
            async with self._session.get(url) as resp:
                if resp.status == 404:
                    # NWS only covers US locations
                    logger.debug("NWS: location %.4f,%.4f not in US coverage", lat, lon)
                    return {}
                resp.raise_for_status()
                data = await resp.json()

            props = data.get("properties", {})
            result = {
                "office": props.get("gridId", ""),
                "gridX": props.get("gridX", 0),
                "gridY": props.get("gridY", 0),
                "forecast_url": props.get("forecast", ""),
                "gridpoints_url": props.get("forecastGridData", ""),
            }
            self._grid_cache[cache_key] = result
            return result

        except Exception as e:
            logger.warning("NWS grid point lookup failed: %s", e)
            return {}

    async def get_gridpoint_forecast(self, lat: float, lon: float) -> dict:
        """
        Get detailed gridpoint forecast with probability data.

        Returns raw NWS gridpoint data including:
        - temperature distributions
        - probabilityOfPrecipitation
        - maxTemperature / minTemperature
        """
        grid = await self._get_grid_point(lat, lon)
        if not grid or not grid.get("office"):
            return {}

        await self._ensure_session()

        try:
            url = f"{NWS_BASE}/gridpoints/{grid['office']}/{grid['gridX']},{grid['gridY']}"
            async with self._session.get(url) as resp:
                resp.raise_for_status()
                data = await resp.json()
            return data.get("properties", {})

        except Exception as e:
            logger.warning("NWS gridpoint forecast failed: %s", e)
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
        Estimate probability of temperature in bucket from NWS data.

        NWS doesn't give ensemble members directly, but provides:
        - Point forecast (most likely value)
        - Max/min temperature ranges

        We model this as a Gaussian distribution centered on the forecast
        with std dev derived from the forecast range.
        """
        props = await self.get_gridpoint_forecast(lat, lon)
        if not props:
            return 0.0

        target_str = target_date.strftime("%Y-%m-%d")

        # Get temperature forecast
        if metric == "temperature_high":
            temp_data = props.get("maxTemperature", {})
        elif metric == "temperature_low":
            temp_data = props.get("minTemperature", {})
        else:
            temp_data = props.get("temperature", {})

        values = temp_data.get("values", [])
        if not values:
            return 0.0

        # Find the forecast value for target date
        forecast_temp = None
        for entry in values:
            valid_time = entry.get("validTime", "")
            if target_str in valid_time:
                value = entry.get("value")
                if value is not None:
                    # NWS returns Celsius, convert to Fahrenheit
                    unit = temp_data.get("uom", "wmoUnit:degC")
                    if "degC" in unit:
                        value = value * 9 / 5 + 32
                    forecast_temp = value
                    break

        if forecast_temp is None:
            return 0.0

        # Model as Gaussian with estimated std dev
        # NWS 1-2 day forecasts are accurate to ±3°F (85-90%)
        # So std_dev ≈ 3°F / 1.65 ≈ 1.8°F for 1-day, wider for further out
        days_ahead = max(1, (target_date.date() - datetime.utcnow().date()).days)
        std_dev = 1.8 + (days_ahead - 1) * 0.8  # Wider uncertainty further out

        try:
            from scipy.stats import norm
            prob = norm.cdf(bucket_high, loc=forecast_temp, scale=std_dev) - \
                   norm.cdf(bucket_low, loc=forecast_temp, scale=std_dev)
        except ImportError:
            # Fallback: simple triangular approximation
            if bucket_low <= forecast_temp < bucket_high:
                prob = 0.5
            elif abs(forecast_temp - (bucket_low + bucket_high) / 2) < std_dev * 2:
                prob = 0.15
            else:
                prob = 0.05

        logger.debug(
            "NWS bucket [%.1f, %.1f): forecast=%.1f°F, std=%.1f, prob=%.3f",
            bucket_low, bucket_high, forecast_temp, std_dev, prob,
        )

        return max(0.0, min(1.0, prob))

    async def get_precipitation_probability(
        self, lat: float, lon: float, target_date: datetime
    ) -> float:
        """Get probability of precipitation from NWS."""
        props = await self.get_gridpoint_forecast(lat, lon)
        if not props:
            return 0.0

        target_str = target_date.strftime("%Y-%m-%d")
        pop_data = props.get("probabilityOfPrecipitation", {})
        values = pop_data.get("values", [])

        for entry in values:
            valid_time = entry.get("validTime", "")
            if target_str in valid_time:
                value = entry.get("value")
                if value is not None:
                    return value / 100  # Convert percentage to probability

        return 0.0

    async def close(self):
        if self._session:
            await self._session.close()
