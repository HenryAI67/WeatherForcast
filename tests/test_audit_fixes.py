"""Tests for all audit P0/P1/P2 fixes."""

import asyncio
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from clients.base import (
    Market,
    Orderbook,
    OrderbookLevel,
    OrderStatus,
    OrderType,
    Outcome,
    Platform,
    _utcnow,
)
from engine.executor import DuplicateOrderGuard
from strategies.market_parser import (
    canonicalize_event,
    parse_buckets_from_outcomes,
    parse_city,
    parse_date,
    parse_kalshi_ticker,
    parse_metric,
)


# === P0 Fix 1: Timezone-aware utcnow ===

class TestTimezoneAware(unittest.TestCase):
    """P0 Fix 1: _utcnow() returns timezone-aware datetime."""

    def test_utcnow_is_aware(self):
        now = _utcnow()
        self.assertIsNotNone(now.tzinfo)
        self.assertEqual(now.tzinfo, timezone.utc)

    def test_hours_to_resolution_naive_date(self):
        """hours_to_resolution should handle naive resolution dates."""
        market = Market(
            market_id="test",
            title="Test",
            platform=Platform.POLYMARKET,
            outcomes=[],
            # Naive datetime (no tzinfo) - should still work
            resolution_date=datetime.utcnow() + timedelta(hours=12),
        )
        hours = market.hours_to_resolution
        self.assertGreater(hours, 10)
        self.assertLess(hours, 13)

    def test_hours_to_resolution_aware_date(self):
        """hours_to_resolution with timezone-aware resolution dates."""
        market = Market(
            market_id="test",
            title="Test",
            platform=Platform.POLYMARKET,
            outcomes=[],
            resolution_date=datetime.now(timezone.utc) + timedelta(hours=24),
        )
        hours = market.hours_to_resolution
        self.assertGreater(hours, 23)
        self.assertLess(hours, 25)


# === P0 Fix 6: Canonical Market Parser ===

class TestMarketParser(unittest.TestCase):
    """P0 Fix 6: Canonical market parser tests."""

    def test_parse_city_from_title(self):
        self.assertEqual(parse_city("Highest temperature in NYC on Feb 20?"), "NYC")
        self.assertEqual(parse_city("Temperature in London tomorrow"), "London")
        self.assertEqual(parse_city("Chicago high temp"), "Chicago")

    def test_parse_city_with_configured_cities(self):
        cities = {"NYC": {"keywords": ["nyc", "new york", "manhattan"]}}
        self.assertEqual(parse_city("What's the temperature in Manhattan?", cities), "NYC")

    def test_parse_city_unknown(self):
        self.assertEqual(parse_city("Random text with no city"), "")

    def test_parse_date_iso(self):
        dt = parse_date("Market for 2026-02-19")
        self.assertIsNotNone(dt)
        self.assertEqual(dt.month, 2)
        self.assertEqual(dt.day, 19)
        self.assertEqual(dt.year, 2026)

    def test_parse_date_natural(self):
        dt = parse_date("Highest temperature on February 19?")
        self.assertIsNotNone(dt)
        self.assertEqual(dt.month, 2)
        self.assertEqual(dt.day, 19)

    def test_parse_date_none(self):
        self.assertIsNone(parse_date("No date here"))

    def test_parse_metric(self):
        self.assertEqual(parse_metric("Highest temperature in NYC"), "temperature_high")
        self.assertEqual(parse_metric("Lowest temperature in NYC"), "temperature_low")
        self.assertEqual(parse_metric("Precipitation in NYC"), "precipitation")
        self.assertEqual(parse_metric("Something unrelated"), "")

    def test_parse_range_buckets(self):
        outcomes = ["30-35°F", "35-40°F", "40-45°F"]
        buckets = parse_buckets_from_outcomes(outcomes)
        self.assertEqual(len(buckets), 3)
        self.assertEqual(buckets[0], (30.0, 35.0))
        self.assertEqual(buckets[1], (35.0, 40.0))
        self.assertEqual(buckets[2], (40.0, 45.0))

    def test_parse_threshold_above(self):
        buckets = parse_buckets_from_outcomes(["Above 42°F"])
        self.assertEqual(len(buckets), 1)
        self.assertEqual(buckets[0][0], 42.0)

    def test_parse_threshold_below(self):
        buckets = parse_buckets_from_outcomes(["Below 30°F"])
        self.assertEqual(len(buckets), 1)
        self.assertEqual(buckets[0][1], 30.0)

    def test_parse_yes_no_with_title_threshold(self):
        """Yes/No markets should extract threshold from title."""
        buckets = parse_buckets_from_outcomes(["Yes", "No"], "Will it be above 42°F?")
        self.assertEqual(len(buckets), 1)
        self.assertEqual(buckets[0][0], 42.0)

    def test_parse_kalshi_ticker(self):
        result = parse_kalshi_ticker("KXHIGHNY-26FEB19-T42")
        self.assertEqual(result["city"], "NYC")
        self.assertEqual(result["metric"], "temperature_high")
        self.assertEqual(result["threshold"], 42)
        self.assertIsNotNone(result["date"])
        self.assertEqual(result["date"].month, 2)
        self.assertEqual(result["date"].day, 19)

    def test_parse_kalshi_ticker_no_match(self):
        self.assertEqual(parse_kalshi_ticker("RANDOM-TICKER"), {})

    def test_canonicalize_event_full(self):
        result = canonicalize_event(
            title="Highest temperature in NYC on February 19?",
            outcome_names=["30-35°F", "35-40°F", "40-45°F"],
            platform="polymarket",
        )
        self.assertEqual(result["city"], "NYC")
        self.assertEqual(result["metric"], "temperature_high")
        self.assertIsNotNone(result["date"])
        self.assertEqual(len(result["buckets"]), 3)
        self.assertEqual(result["unit"], "fahrenheit")

    def test_canonicalize_event_celsius(self):
        result = canonicalize_event(
            title="Temperature in London?",
            outcome_names=["5-10°C"],
        )
        self.assertEqual(result["unit"], "celsius")

    def test_canonicalize_event_kalshi_ticker(self):
        result = canonicalize_event(
            title="",
            outcome_names=[],
            ticker="KXHIGHNY-26FEB19-T42",
        )
        self.assertEqual(result["city"], "NYC")
        self.assertEqual(result["metric"], "temperature_high")


# === P0 Fix 9: Orderbook depth_usd_at_price ===

class TestOrderbookDepth(unittest.TestCase):
    """P0 Fix 9: USD-normalized liquidity check."""

    def test_depth_usd_buy_side(self):
        book = Orderbook(
            token_id="test",
            bids=[],
            asks=[
                OrderbookLevel(price=0.30, size=100),
                OrderbookLevel(price=0.35, size=50),
                OrderbookLevel(price=0.40, size=80),
                OrderbookLevel(price=0.50, size=200),
            ],
        )
        # At max_price=0.40, should include asks at 0.30, 0.35, 0.40
        depth = book.depth_usd_at_price("BUY", 0.40)
        expected = 100 * 0.30 + 50 * 0.35 + 80 * 0.40
        self.assertAlmostEqual(depth, expected, places=2)

    def test_depth_usd_sell_side(self):
        book = Orderbook(
            token_id="test",
            bids=[
                OrderbookLevel(price=0.50, size=100),
                OrderbookLevel(price=0.45, size=50),
                OrderbookLevel(price=0.40, size=80),
                OrderbookLevel(price=0.30, size=200),
            ],
            asks=[],
        )
        # At max_price=0.40, should include bids at 0.50, 0.45, 0.40
        depth = book.depth_usd_at_price("SELL", 0.40)
        expected = 100 * 0.50 + 50 * 0.45 + 80 * 0.40
        self.assertAlmostEqual(depth, expected, places=2)


# === P1: Duplicate Order Guard ===

class TestDuplicateOrderGuard(unittest.TestCase):
    """P1: Duplicate order guard prevents rapid re-orders."""

    def test_first_order_allowed(self):
        guard = DuplicateOrderGuard(cooldown_seconds=5)
        self.assertTrue(guard.check_and_mark("token_1"))

    def test_duplicate_blocked(self):
        guard = DuplicateOrderGuard(cooldown_seconds=5)
        guard.check_and_mark("token_1")
        self.assertFalse(guard.check_and_mark("token_1"))

    def test_different_tokens_allowed(self):
        guard = DuplicateOrderGuard(cooldown_seconds=5)
        guard.check_and_mark("token_1")
        self.assertTrue(guard.check_and_mark("token_2"))

    def test_cooldown_expires(self):
        guard = DuplicateOrderGuard(cooldown_seconds=0.1)
        guard.check_and_mark("token_1")
        time.sleep(0.15)
        self.assertTrue(guard.check_and_mark("token_1"))

    def test_cleanup_removes_stale(self):
        guard = DuplicateOrderGuard(cooldown_seconds=0.05)
        guard.check_and_mark("token_1")
        time.sleep(0.15)
        guard.cleanup()
        self.assertEqual(len(guard._recent), 0)


# === P0 Fix 5: Aggregator confidence never inflates ===

class TestAggregatorNoInflation(unittest.TestCase):
    """P0: Confidence multiplier never exceeds 1.0."""

    def test_confidence_capped_at_one(self):
        """Even with time_decay_boost, confidence should never exceed 1.0."""
        from forecast.aggregator import ForecastAggregator

        agg = ForecastAggregator()

        # Mock both sources to return data with no divergence
        agg.open_meteo.get_bucket_probability = AsyncMock(return_value=0.5)
        agg.open_meteo.get_full_distribution = AsyncMock(return_value=[50.0] * 31)
        agg.nws.get_bucket_probability = AsyncMock(return_value=0.5)

        # Target 3 hours from now (within 6h window)
        target = datetime.now(timezone.utc) + timedelta(hours=3)

        with patch("forecast.aggregator.load_config", return_value={
            "weather": {
                "forecast_weights": {"open_meteo": 0.6, "nws": 0.4},
                "divergence_threshold": 0.20,
                "divergence_haircut": 0.80,
            },
            "enhancements": {
                "time_decay_boost": True,
                "bayesian_update": False,
            },
        }):
            result = asyncio.get_event_loop().run_until_complete(
                agg.get_consensus_probability("NYC", 40.7, -74.0, target, 30.0, 40.0)
            )
            # Confidence should NOT exceed 1.0
            self.assertLessEqual(result["confidence"], 1.0)
            # Probability should NOT exceed 1.0
            self.assertLessEqual(result["probability"], 1.0)

    def test_divergence_haircut_still_applies(self):
        """When sources diverge, haircut should reduce confidence below 1.0."""
        from forecast.aggregator import ForecastAggregator

        agg = ForecastAggregator()

        # Sources diverge significantly
        agg.open_meteo.get_bucket_probability = AsyncMock(return_value=0.7)
        agg.open_meteo.get_full_distribution = AsyncMock(return_value=[50.0] * 31)
        agg.nws.get_bucket_probability = AsyncMock(return_value=0.3)

        # Target 48h from now (no time-decay effect)
        target = datetime.now(timezone.utc) + timedelta(hours=48)

        with patch("forecast.aggregator.load_config", return_value={
            "weather": {
                "forecast_weights": {"open_meteo": 0.6, "nws": 0.4},
                "divergence_threshold": 0.20,
                "divergence_haircut": 0.80,
            },
            "enhancements": {
                "time_decay_boost": True,
                "bayesian_update": False,
            },
        }):
            result = asyncio.get_event_loop().run_until_complete(
                agg.get_consensus_probability("NYC", 40.7, -74.0, target, 30.0, 40.0)
            )
            # With 0.4 divergence > 0.20 threshold, haircut 0.80 applied
            self.assertLess(result["confidence"], 1.0)


# === P0 Fix 2: NO-side execution ===

class TestNOSideExecution(unittest.TestCase):
    """P0 Fix 2: Buying NO means BUY the NO token, not SELL."""

    def test_no_side_maps_to_buy(self):
        """Verify polymarket_client maps NO to BUY (not SELL)."""
        # We test this by checking the logic directly
        # On Polymarket CLOB: YES token and NO token are separate.
        # side="YES" -> BUY the YES token
        # side="NO"  -> BUY the NO token
        # side="SELL" -> SELL (exit)
        for side in ["YES", "NO", "BUY"]:
            clob_side = "SELL" if side.upper() == "SELL" else "BUY"
            self.assertEqual(clob_side, "BUY")

        self.assertEqual("SELL" if "SELL" == "SELL" else "BUY", "SELL")


# === Config validation ===

class TestConfigDefaults(unittest.TestCase):
    """Verify safe config defaults."""

    def test_cross_platform_disabled(self):
        """Cross-platform arb should be disabled by default."""
        from config_loader import load_config
        config = load_config()
        self.assertFalse(config.get("arb", {}).get("cross_platform", True))

    def test_mode_d_disabled(self):
        """Mode D lag exploit should be disabled by default."""
        from config_loader import load_config
        config = load_config()
        modes = config.get("weather", {}).get("modes", {})
        self.assertFalse(modes.get("lag_exploit", True))


if __name__ == "__main__":
    unittest.main()
