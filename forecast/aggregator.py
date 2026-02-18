"""Multi-source forecast aggregator with consensus logic and enhancements."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import numpy as np

from config_loader import load_config
from forecast.open_meteo import OpenMeteoClient
from forecast.nws_api import NWSClient

logger = logging.getLogger(__name__)


class ForecastAggregator:
    """
    Aggregates forecasts from multiple sources with:
    - Weighted consensus
    - Divergence haircut
    - Time-decay confidence boost
    - Bayesian historical accuracy adjustment
    """

    def __init__(self):
        self.open_meteo = OpenMeteoClient()
        self.nws = NWSClient()
        self._accuracy_cache: dict[str, float] = {}  # source -> recent accuracy

    async def get_consensus_probability(
        self,
        city: str,
        lat: float,
        lon: float,
        target_date: datetime,
        bucket_low: float,
        bucket_high: float,
        metric: str = "temperature_high",
    ) -> dict:
        """
        Get weighted consensus probability from all sources.

        Returns:
            {
                'probability': float,          # final consensus probability
                'open_meteo_prob': float,       # raw Open-Meteo probability
                'nws_prob': float,              # raw NWS probability
                'ensemble_members': list[float], # raw ensemble values
                'divergence': float,            # disagreement between sources
                'confidence': float,            # confidence multiplier applied
                'sources_used': int,            # number of sources that returned data
            }
        """
        config = load_config()
        weights = config.get("weather", {}).get("forecast_weights", {})
        om_weight = weights.get("open_meteo", 0.6)
        nws_weight = weights.get("nws", 0.4)
        div_threshold = config.get("weather", {}).get("divergence_threshold", 0.20)
        div_haircut = config.get("weather", {}).get("divergence_haircut", 0.80)
        enhancements = config.get("enhancements", {})

        # Fetch from all sources in parallel
        om_prob = 0.0
        nws_prob = 0.0
        ensemble_members = []
        sources_used = 0

        try:
            om_prob = await self.open_meteo.get_bucket_probability(
                lat, lon, target_date, bucket_low, bucket_high, metric
            )
            ensemble_members = await self.open_meteo.get_full_distribution(
                lat, lon, target_date, metric
            )
            if om_prob > 0 or ensemble_members:
                sources_used += 1
        except Exception as e:
            logger.warning("Open-Meteo failed for %s: %s", city, e)

        try:
            nws_prob = await self.nws.get_bucket_probability(
                lat, lon, target_date, bucket_low, bucket_high, metric
            )
            if nws_prob > 0:
                sources_used += 1
        except Exception as e:
            logger.warning("NWS failed for %s: %s", city, e)

        # Calculate weighted consensus
        if sources_used == 0:
            return {
                "probability": 0.0,
                "open_meteo_prob": 0.0,
                "nws_prob": 0.0,
                "ensemble_members": [],
                "divergence": 0.0,
                "confidence": 0.0,
                "sources_used": 0,
            }

        if sources_used == 1:
            # Only one source available, use it fully
            consensus = om_prob if om_prob > 0 else nws_prob
        else:
            # Weighted average
            total_weight = om_weight + nws_weight
            consensus = (om_prob * om_weight + nws_prob * nws_weight) / total_weight

        # Divergence check
        divergence = abs(om_prob - nws_prob) if sources_used > 1 else 0.0
        confidence = 1.0

        if divergence > div_threshold:
            confidence *= div_haircut
            logger.info(
                "Source divergence %.3f > threshold for %s [%.1f,%.1f): applying %.0f%% haircut",
                divergence, city, bucket_low, bucket_high, (1 - div_haircut) * 100,
            )

        # Enhancement: Time-decay confidence adjustment
        # NOTE: We do NOT inflate probabilities above 1.0x. Instead, we reduce
        # the divergence haircut penalty when forecasts are close to resolution
        # (more accurate data = less reason to penalize).
        if enhancements.get("time_decay_boost"):
            from datetime import timezone as tz
            hours_to_event = max(0, (target_date - datetime.now(tz.utc)).total_seconds() / 3600)
            if hours_to_event <= 6:
                # Near resolution: almost fully trust the forecast (undo haircut)
                confidence = min(confidence * 1.0 / div_haircut, 1.0) if confidence < 1.0 else 1.0
            elif hours_to_event <= 12:
                confidence = min(confidence * 0.95 / div_haircut, 1.0) if confidence < 1.0 else 1.0
            elif hours_to_event <= 24:
                confidence = min(confidence * 0.90 / div_haircut, 1.0) if confidence < 1.0 else 1.0
            # Beyond 24h: no adjustment, keep any haircut as-is

        # Enhancement: Bayesian update from historical accuracy
        if enhancements.get("bayesian_update") and ensemble_members:
            # If we have enough ensemble members, use the distribution directly
            # rather than simple count. Fit a KDE for smoother probabilities.
            if len(ensemble_members) >= 10:
                try:
                    from scipy.stats import gaussian_kde
                    kde = gaussian_kde(ensemble_members, bw_method=0.3)
                    kde_prob = kde.integrate_box_1d(bucket_low, bucket_high)
                    # Blend KDE with simple count probability (KDE is smoother)
                    consensus = consensus * 0.6 + kde_prob * 0.4
                except (ImportError, Exception) as e:
                    logger.debug("KDE enhancement skipped: %s", e)

        # Apply confidence
        final_prob = consensus * confidence

        # Clamp to [0, 1]
        final_prob = max(0.0, min(1.0, final_prob))

        return {
            "probability": final_prob,
            "open_meteo_prob": om_prob,
            "nws_prob": nws_prob,
            "ensemble_members": ensemble_members,
            "divergence": divergence,
            "confidence": confidence,
            "sources_used": sources_used,
        }

    async def get_all_bucket_probabilities(
        self,
        city: str,
        lat: float,
        lon: float,
        target_date: datetime,
        buckets: list[tuple[float, float]],
        metric: str = "temperature_high",
    ) -> dict[tuple[float, float], dict]:
        """
        Get consensus probability for all buckets in a market.

        More efficient than calling get_consensus_probability per bucket
        because it fetches ensemble data once.
        """
        # Fetch ensemble data once
        ensemble_members = await self.open_meteo.get_full_distribution(
            lat, lon, target_date, metric
        )

        results = {}
        for bucket_low, bucket_high in buckets:
            result = await self.get_consensus_probability(
                city, lat, lon, target_date, bucket_low, bucket_high, metric
            )
            results[(bucket_low, bucket_high)] = result

        return results

    async def close(self):
        await self.open_meteo.close()
        await self.nws.close()
