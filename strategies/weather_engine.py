"""
Weather Forecast Arbitrage Engine - All 4 Strategy Modes.

Mode A (Ensemble Edge): Model probability vs market price
Mode B (Price Rules): gopfan2 style simple price rules
Mode C (Ladder): neobrother style multi-bucket laddering
Mode D (Lag Exploit): Post-model-update rush trading
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from clients.base import Market, Orderbook, Platform
from config_loader import load_config
from forecast.aggregator import ForecastAggregator
from strategies.market_parser import canonicalize_event, parse_buckets_from_outcomes

logger = logging.getLogger(__name__)


@dataclass
class WeatherOpportunity:
    """A detected weather trading opportunity."""
    market: Market
    token_id: str
    side: str                    # YES or NO
    edge: float                  # model_prob - market_price
    ev: float                    # expected value per dollar
    model_prob: float
    market_price: float
    mode: str                    # A, B, C, D
    confidence: float = 1.0
    sources_used: int = 0
    divergence: float = 0.0
    orderbook_depth: float = 0.0
    bucket: tuple[float, float] = (0, 0)
    # For ladder mode
    ladder_positions: list[dict] = field(default_factory=list)
    total_cost: float = 0.0


class WeatherEngine:
    """Scans markets for weather arbitrage opportunities using 4 modes."""

    def __init__(self, aggregator: ForecastAggregator):
        self.aggregator = aggregator

    async def scan(
        self,
        markets: list[Market],
        orderbook_fetcher=None,
    ) -> list[WeatherOpportunity]:
        """
        Scan all weather markets for opportunities.

        Args:
            markets: List of active weather markets
            orderbook_fetcher: async callable(token_id) -> Orderbook

        Returns:
            List of opportunities sorted by edge (highest first)
        """
        config = load_config()
        weather_cfg = config.get("weather", {})
        modes = weather_cfg.get("modes", {})

        if not weather_cfg.get("enabled", True):
            return []

        opportunities = []
        cities = weather_cfg.get("cities", {})
        max_resolution_hours = weather_cfg.get("max_resolution_hours", 48)
        min_edge = weather_cfg.get("min_edge", 0.08)

        weather_markets = [m for m in markets if m.is_weather and m.is_active]
        logger.info("Scanning %d weather markets", len(weather_markets))

        for market in weather_markets:
            # Skip if too far from resolution
            if market.hours_to_resolution > max_resolution_hours:
                continue

            # Get city coordinates
            city_name = market.city
            if not city_name:
                continue

            city_data = cities.get(city_name)
            if not city_data:
                # Try fuzzy match
                for name, data in cities.items():
                    keywords = data.get("keywords", [name.lower()])
                    if any(kw.lower() in market.title.lower() for kw in keywords):
                        city_name = name
                        city_data = data
                        break

            if not city_data:
                continue

            lat = city_data["lat"]
            lon = city_data["lon"]

            # Mode A: Ensemble Edge
            if modes.get("ensemble_edge", True):
                opps = await self._mode_a_ensemble(
                    market, lat, lon, city_name, min_edge, orderbook_fetcher
                )
                opportunities.extend(opps)

            # Mode B: Price Rules
            if modes.get("price_rules", True):
                opps = self._mode_b_price_rules(market, weather_cfg)
                opportunities.extend(opps)

            # Mode C: Ladder
            if modes.get("ladder", False):
                opps = await self._mode_c_ladder(
                    market, lat, lon, city_name, weather_cfg, orderbook_fetcher
                )
                opportunities.extend(opps)

            # Mode D: Lag Exploit
            if modes.get("lag_exploit", False):
                opps = await self._mode_d_lag_exploit(
                    market, lat, lon, city_name, weather_cfg, orderbook_fetcher
                )
                opportunities.extend(opps)

        # Sort by edge descending
        opportunities.sort(key=lambda o: o.edge, reverse=True)

        # Deduplicate (same token_id, keep highest edge)
        seen_tokens = set()
        unique_opps = []
        for opp in opportunities:
            if opp.token_id not in seen_tokens:
                seen_tokens.add(opp.token_id)
                unique_opps.append(opp)

        logger.info("Found %d weather opportunities", len(unique_opps))
        return unique_opps

    async def _mode_a_ensemble(
        self,
        market: Market,
        lat: float,
        lon: float,
        city: str,
        min_edge: float,
        orderbook_fetcher,
    ) -> list[WeatherOpportunity]:
        """Mode A: Ensemble model probability vs market price."""
        opportunities = []
        config = load_config()
        enhancements = config.get("enhancements", {})
        min_liquidity = config.get("risk", {}).get("min_liquidity_usd", 50)

        target_date = market.target_date or market.resolution_date
        if not target_date:
            return []

        for outcome in market.outcomes:
            # Use canonical parser to extract buckets from outcome name + market title
            parsed_buckets = parse_buckets_from_outcomes([outcome.name], market.title)
            if not parsed_buckets:
                continue

            bucket_low, bucket_high = parsed_buckets[0]
            # Clamp unreasonable sentinel values from threshold parsing
            bucket_low = max(bucket_low, -60)
            bucket_high = min(bucket_high, 160)

            # Get consensus probability
            forecast = await self.aggregator.get_consensus_probability(
                city, lat, lon, target_date, bucket_low, bucket_high,
                market.metric or "temperature_high",
            )

            if forecast["sources_used"] == 0:
                continue

            model_prob = forecast["probability"]
            yes_price = outcome.yes_price or outcome.yes_ask

            if yes_price <= 0 or yes_price >= 1:
                continue

            # Calculate edge for YES side
            yes_edge = model_prob - yes_price
            yes_ev = (model_prob * 1.0) - yes_price

            # Calculate edge for NO side
            no_price = outcome.no_price or outcome.no_ask or (1.0 - yes_price)
            no_model_prob = 1.0 - model_prob
            no_edge = no_model_prob - no_price

            # Enhancement: orderbook imbalance signal
            imbalance_boost = 1.0
            if enhancements.get("orderbook_imbalance") and orderbook_fetcher:
                try:
                    book = await orderbook_fetcher(outcome.token_id)
                    bid_depth = sum(l.size for l in book.bids[:5])
                    ask_depth = sum(l.size for l in book.asks[:5])
                    if ask_depth > 0:
                        ratio = bid_depth / ask_depth
                        threshold = enhancements.get("imbalance_threshold", 2.0)
                        if ratio > threshold:
                            # More buyers than sellers → price likely to rise
                            imbalance_boost = 1.05
                        elif ratio < 1 / threshold:
                            # More sellers → price may drop
                            imbalance_boost = 0.95
                except Exception:
                    pass

            # Check liquidity
            depth = 0.0
            if orderbook_fetcher:
                try:
                    book = await orderbook_fetcher(outcome.token_id)
                    depth = book.depth_at_price("BUY", yes_price + 0.05)
                except Exception:
                    pass

            # Pick the better side
            best_edge = max(yes_edge, no_edge)
            if best_edge * imbalance_boost < min_edge:
                continue

            if yes_edge >= no_edge and yes_edge >= min_edge:
                side = "YES"
                edge = yes_edge * imbalance_boost
                ev = yes_ev
                price = yes_price
                prob = model_prob
            elif no_edge >= min_edge:
                side = "NO"
                edge = no_edge * imbalance_boost
                ev = (no_model_prob * 1.0) - no_price
                price = no_price
                prob = no_model_prob
            else:
                continue

            # Check minimum liquidity
            if depth > 0 and depth < min_liquidity:
                logger.debug("Skipping %s: insufficient liquidity ($%.2f)", outcome.name, depth)
                continue

            opportunities.append(WeatherOpportunity(
                market=market,
                token_id=outcome.token_id,
                side=side,
                edge=edge,
                ev=ev,
                model_prob=prob,
                market_price=price,
                mode="A",
                confidence=forecast["confidence"],
                sources_used=forecast["sources_used"],
                divergence=forecast["divergence"],
                orderbook_depth=depth,
                bucket=(bucket_low, bucket_high),
            ))

        return opportunities

    def _mode_b_price_rules(
        self, market: Market, weather_cfg: dict
    ) -> list[WeatherOpportunity]:
        """Mode B: gopfan2 style simple price rules."""
        opportunities = []
        rules = weather_cfg.get("price_rules", {})
        buy_yes_below = rules.get("buy_yes_below", 0.12)
        buy_no_above = rules.get("buy_no_above", 0.88)

        for outcome in market.outcomes:
            yes_price = outcome.yes_price or outcome.yes_ask
            if yes_price <= 0:
                continue

            # Buy YES when very cheap (even 20% hit rate is profitable at these prices)
            if 0 < yes_price < buy_yes_below:
                # At $0.10, even 15% win rate = +EV ($1 * 0.15 - $0.10 * 0.85 = $0.065)
                implied_min_prob = yes_price * 1.5  # Need 1.5x price as min probability
                edge = implied_min_prob - yes_price

                opportunities.append(WeatherOpportunity(
                    market=market,
                    token_id=outcome.token_id,
                    side="YES",
                    edge=edge,
                    ev=(implied_min_prob * 1.0) - yes_price,
                    model_prob=implied_min_prob,
                    market_price=yes_price,
                    mode="B",
                ))

            # Buy NO when YES is expensive (YES > 0.88 → NO < 0.12)
            no_price = outcome.no_price or (1.0 - yes_price)
            if yes_price > buy_no_above and no_price > 0:
                implied_min_prob = no_price * 1.5
                edge = implied_min_prob - no_price

                opportunities.append(WeatherOpportunity(
                    market=market,
                    token_id=outcome.token_id,
                    side="NO",
                    edge=edge,
                    ev=(implied_min_prob * 1.0) - no_price,
                    model_prob=implied_min_prob,
                    market_price=no_price,
                    mode="B",
                ))

        return opportunities

    async def _mode_c_ladder(
        self,
        market: Market,
        lat: float,
        lon: float,
        city: str,
        weather_cfg: dict,
        orderbook_fetcher,
    ) -> list[WeatherOpportunity]:
        """
        Mode C: neobrother style laddering.
        Buy YES across multiple adjacent buckets. As long as actual temp
        falls in any of them, one pays $1 and others lose their cost.
        """
        opportunities = []
        ladder_cfg = weather_cfg.get("ladder", {})
        max_buckets = ladder_cfg.get("max_buckets", 5)
        max_total_cost = ladder_cfg.get("max_total_cost", 0.85)
        min_edge = weather_cfg.get("min_edge", 0.08)

        if not market.is_neg_risk or len(market.outcomes) < 3:
            return []

        target_date = market.target_date or market.resolution_date
        if not target_date:
            return []

        # Get probabilities for ALL buckets
        bucket_data = []  # (outcome, bucket_low, bucket_high, price, prob)

        for outcome in market.outcomes:
            parsed = parse_buckets_from_outcomes([outcome.name], market.title)
            if not parsed:
                continue

            bucket_low, bucket_high = parsed[0]
            bucket_low = max(bucket_low, -60)
            bucket_high = min(bucket_high, 160)
            yes_price = outcome.yes_price or outcome.yes_ask
            if yes_price <= 0:
                continue

            forecast = await self.aggregator.get_consensus_probability(
                city, lat, lon, target_date, bucket_low, bucket_high,
                market.metric or "temperature_high",
            )

            bucket_data.append({
                "outcome": outcome,
                "bucket": (bucket_low, bucket_high),
                "price": yes_price,
                "prob": forecast["probability"],
            })

        if len(bucket_data) < 3:
            return []

        # Sort by bucket range
        bucket_data.sort(key=lambda x: x["bucket"][0])

        # Sliding window: find best window of 3-5 adjacent buckets
        for window_size in range(3, min(max_buckets + 1, len(bucket_data) + 1)):
            for start in range(len(bucket_data) - window_size + 1):
                window = bucket_data[start : start + window_size]
                total_cost = sum(b["price"] for b in window)
                total_prob = sum(b["prob"] for b in window)

                if total_cost >= max_total_cost:
                    continue

                # EV = total_prob * $1 - total_cost
                ev = total_prob - total_cost
                edge = ev / total_cost if total_cost > 0 else 0

                if edge < min_edge:
                    continue

                ladder_positions = [
                    {
                        "token_id": b["outcome"].token_id,
                        "name": b["outcome"].name,
                        "price": b["price"],
                        "prob": b["prob"],
                        "bucket": b["bucket"],
                    }
                    for b in window
                ]

                opportunities.append(WeatherOpportunity(
                    market=market,
                    token_id=window[len(window) // 2]["outcome"].token_id,  # center bucket
                    side="YES",
                    edge=edge,
                    ev=ev,
                    model_prob=total_prob,
                    market_price=total_cost,
                    mode="C",
                    ladder_positions=ladder_positions,
                    total_cost=total_cost,
                ))

        return opportunities

    async def _mode_d_lag_exploit(
        self,
        market: Market,
        lat: float,
        lon: float,
        city: str,
        weather_cfg: dict,
        orderbook_fetcher,
    ) -> list[WeatherOpportunity]:
        """
        Mode D: Post-model-update rush trading.
        Monitor when GFS/NWS models update and trade if significant probability shift.
        """
        opportunities = []
        lag_cfg = weather_cfg.get("lag_exploit", {})
        min_prob_shift = lag_cfg.get("min_prob_shift", 0.15)
        window_minutes = lag_cfg.get("window_minutes", 30)

        # Check if we're in a model update window
        now_utc = datetime.now(timezone.utc)
        update_times = lag_cfg.get("model_update_times_utc", ["00:00", "06:00", "12:00", "18:00"])

        in_window = False
        for time_str in update_times:
            hour, minute = map(int, time_str.split(":"))
            # Models typically available ~3.5 hours after nominal time
            # e.g., 00z run available ~03:30 UTC
            available_hour = (hour + 3) % 24
            available_minute = 30

            update_minute_of_day = available_hour * 60 + available_minute
            current_minute_of_day = now_utc.hour * 60 + now_utc.minute

            if 0 <= (current_minute_of_day - update_minute_of_day) <= window_minutes:
                in_window = True
                break

        if not in_window:
            return []

        logger.info("Mode D: In model update window, checking for probability shifts")

        target_date = market.target_date or market.resolution_date
        if not target_date:
            return []

        for outcome in market.outcomes:
            parsed_buckets = parse_buckets_from_outcomes([outcome.name], market.title)
            if not parsed_buckets:
                continue

            bucket_low, bucket_high = parsed_buckets[0]
            bucket_low = max(bucket_low, -60)
            bucket_high = min(bucket_high, 160)
            yes_price = outcome.yes_price or outcome.yes_ask
            if yes_price <= 0:
                continue

            forecast = await self.aggregator.get_consensus_probability(
                city, lat, lon, target_date, bucket_low, bucket_high,
                market.metric or "temperature_high",
            )

            if forecast["sources_used"] == 0:
                continue

            model_prob = forecast["probability"]
            prob_shift = abs(model_prob - yes_price)

            if prob_shift >= min_prob_shift:
                if model_prob > yes_price:
                    side = "YES"
                    edge = model_prob - yes_price
                    ev = (model_prob * 1.0) - yes_price
                    price = yes_price
                else:
                    side = "NO"
                    no_price = 1.0 - yes_price
                    no_prob = 1.0 - model_prob
                    edge = no_prob - no_price
                    ev = (no_prob * 1.0) - no_price
                    price = no_price

                opportunities.append(WeatherOpportunity(
                    market=market,
                    token_id=outcome.token_id,
                    side=side,
                    edge=edge,
                    ev=ev,
                    model_prob=model_prob,
                    market_price=price,
                    mode="D",
                    confidence=forecast["confidence"],
                    sources_used=forecast["sources_used"],
                    bucket=(bucket_low, bucket_high),
                ))

                logger.info(
                    "Mode D LAG EXPLOIT: %s %s @ %.2f (model=%.3f, shift=%.3f)",
                    side, outcome.name, price, model_prob, prob_shift,
                )

        return opportunities
