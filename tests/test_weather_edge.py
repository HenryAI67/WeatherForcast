"""Unit tests for weather edge calculation."""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from clients.base import Market, Outcome, Platform
from strategies.weather_engine import WeatherEngine


class TestWeatherEdgeCalculation(unittest.TestCase):
    """Test Mode A ensemble edge calculation."""

    def setUp(self):
        self.aggregator = MagicMock()
        self.engine = WeatherEngine(self.aggregator)

    def test_basic_edge_yes_side(self):
        """When model says 60% and market is at 30%, edge = 30%."""
        # Mock forecast
        self.aggregator.get_consensus_probability = AsyncMock(return_value={
            "probability": 0.60,
            "open_meteo_prob": 0.62,
            "nws_prob": 0.58,
            "ensemble_members": [42] * 19 + [38] * 12,  # 19/31 in bucket
            "divergence": 0.04,
            "confidence": 1.0,
            "sources_used": 2,
        })

        from datetime import datetime, timedelta
        market = Market(
            market_id="test1",
            title="Highest temperature in NYC on Feb 20?",
            platform=Platform.POLYMARKET,
            outcomes=[
                Outcome(
                    token_id="tok_40_45",
                    name="40-45°F",
                    yes_price=0.30,
                    yes_ask=0.30,
                    platform=Platform.POLYMARKET,
                ),
            ],
            resolution_date=datetime.utcnow() + timedelta(hours=24),
            city="NYC",
            target_date=datetime.utcnow() + timedelta(hours=24),
            metric="temperature_high",
        )

        with patch("strategies.weather_engine.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "weather": {
                    "enabled": True,
                    "min_edge": 0.08,
                    "max_resolution_hours": 48,
                    "cities": {
                        "NYC": {"lat": 40.7128, "lon": -74.006, "keywords": ["nyc"]},
                    },
                    "modes": {"ensemble_edge": True, "price_rules": False, "ladder": False, "lag_exploit": False},
                },
                "risk": {"min_liquidity_usd": 50},
                "enhancements": {},
            }

            opps = asyncio.run(self.engine.scan([market]))

        self.assertEqual(len(opps), 1)
        opp = opps[0]
        self.assertEqual(opp.side, "YES")
        self.assertAlmostEqual(opp.model_prob, 0.60, places=2)
        self.assertAlmostEqual(opp.market_price, 0.30, places=2)
        self.assertAlmostEqual(opp.edge, 0.30, places=2)
        self.assertEqual(opp.mode, "A")

    def test_no_edge_below_threshold(self):
        """When edge < min_edge (8%), no opportunity detected."""
        self.aggregator.get_consensus_probability = AsyncMock(return_value={
            "probability": 0.35,  # 35% model vs 30% market = 5% edge < 8%
            "open_meteo_prob": 0.35,
            "nws_prob": 0.35,
            "ensemble_members": [42] * 11 + [38] * 20,
            "divergence": 0.0,
            "confidence": 1.0,
            "sources_used": 2,
        })

        from datetime import datetime, timedelta
        market = Market(
            market_id="test2",
            title="Highest temperature in NYC on Feb 20?",
            platform=Platform.POLYMARKET,
            outcomes=[
                Outcome(token_id="tok1", name="40-45°F", yes_price=0.30, yes_ask=0.30, platform=Platform.POLYMARKET),
            ],
            resolution_date=datetime.utcnow() + timedelta(hours=24),
            city="NYC",
            target_date=datetime.utcnow() + timedelta(hours=24),
            metric="temperature_high",
        )

        with patch("strategies.weather_engine.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "weather": {
                    "enabled": True, "min_edge": 0.08, "max_resolution_hours": 48,
                    "cities": {"NYC": {"lat": 40.7128, "lon": -74.006, "keywords": ["nyc"]}},
                    "modes": {"ensemble_edge": True, "price_rules": False, "ladder": False, "lag_exploit": False},
                },
                "risk": {"min_liquidity_usd": 50},
                "enhancements": {},
            }
            opps = asyncio.run(self.engine.scan([market]))

        self.assertEqual(len(opps), 0)

    def test_no_side_preferred(self):
        """When model says low probability, NO side should be preferred."""
        self.aggregator.get_consensus_probability = AsyncMock(return_value={
            "probability": 0.10,  # Low probability for this bucket
            "open_meteo_prob": 0.10,
            "nws_prob": 0.10,
            "ensemble_members": [42] * 3 + [38] * 28,
            "divergence": 0.0,
            "confidence": 1.0,
            "sources_used": 2,
        })

        from datetime import datetime, timedelta
        market = Market(
            market_id="test3",
            title="Highest temperature in NYC on Feb 20?",
            platform=Platform.POLYMARKET,
            outcomes=[
                Outcome(
                    token_id="tok1", name="50-55°F",
                    yes_price=0.70, yes_ask=0.70,
                    no_price=0.30, no_ask=0.30,
                    platform=Platform.POLYMARKET,
                ),
            ],
            resolution_date=datetime.utcnow() + timedelta(hours=24),
            city="NYC",
            target_date=datetime.utcnow() + timedelta(hours=24),
            metric="temperature_high",
        )

        with patch("strategies.weather_engine.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "weather": {
                    "enabled": True, "min_edge": 0.08, "max_resolution_hours": 48,
                    "cities": {"NYC": {"lat": 40.7128, "lon": -74.006, "keywords": ["nyc"]}},
                    "modes": {"ensemble_edge": True, "price_rules": False, "ladder": False, "lag_exploit": False},
                },
                "risk": {"min_liquidity_usd": 50},
                "enhancements": {},
            }
            opps = asyncio.run(self.engine.scan([market]))

        self.assertEqual(len(opps), 1)
        self.assertEqual(opps[0].side, "NO")
        self.assertAlmostEqual(opps[0].model_prob, 0.90, places=2)


class TestModeBPriceRules(unittest.TestCase):
    """Test Mode B (gopfan2 style) price rules."""

    def setUp(self):
        self.aggregator = MagicMock()
        self.engine = WeatherEngine(self.aggregator)

    def test_buy_yes_below_threshold(self):
        """Buy YES when price < $0.12."""
        from datetime import datetime, timedelta
        market = Market(
            market_id="test_b",
            title="Highest temperature in NYC on Feb 20?",
            platform=Platform.POLYMARKET,
            outcomes=[
                Outcome(token_id="tok1", name="50-55°F", yes_price=0.08, yes_ask=0.08, platform=Platform.POLYMARKET),
            ],
            resolution_date=datetime.utcnow() + timedelta(hours=24),
            city="NYC",
            target_date=datetime.utcnow() + timedelta(hours=24),
            metric="temperature_high",
        )

        with patch("strategies.weather_engine.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "weather": {
                    "enabled": True, "min_edge": 0.08, "max_resolution_hours": 48,
                    "cities": {"NYC": {"lat": 40.7128, "lon": -74.006, "keywords": ["nyc"]}},
                    "modes": {"ensemble_edge": False, "price_rules": True, "ladder": False, "lag_exploit": False},
                    "price_rules": {"buy_yes_below": 0.12, "buy_no_above": 0.88, "max_per_position": 1.0},
                },
                "risk": {"min_liquidity_usd": 50},
                "enhancements": {},
            }
            opps = asyncio.run(self.engine.scan([market]))

        self.assertEqual(len(opps), 1)
        self.assertEqual(opps[0].side, "YES")
        self.assertEqual(opps[0].mode, "B")
        self.assertLess(opps[0].market_price, 0.12)


if __name__ == "__main__":
    unittest.main()
