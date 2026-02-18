"""Unit tests for sum-to-one arbitrage detection."""

import asyncio
import unittest
from unittest.mock import patch

from clients.base import Market, Outcome, Platform
from strategies.arb_engine import ArbEngine


class TestBinaryArb(unittest.TestCase):
    """Test binary market YES+NO < $1 detection."""

    def setUp(self):
        self.engine = ArbEngine()

    def test_detects_binary_arb(self):
        """YES=$0.48 + NO=$0.49 = $0.97 → 3.09% arb."""
        market = Market(
            market_id="bin1",
            title="Will it rain in NYC?",
            platform=Platform.POLYMARKET,
            outcomes=[
                Outcome(token_id="yes1", name="Yes", yes_price=0.48, yes_ask=0.48, platform=Platform.POLYMARKET),
                Outcome(token_id="no1", name="No", yes_price=0.49, yes_ask=0.49, platform=Platform.POLYMARKET),
            ],
            is_active=True,
        )

        with patch("strategies.arb_engine.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "arb": {
                    "enabled": True,
                    "min_edge": 0.015,
                    "order_size": 5.0,
                    "cross_platform": False,
                    "neg_risk": False,
                    "max_legs": 15,
                    "max_slippage_pct": 0.02,
                },
            }
            opps = asyncio.run(self.engine.scan([market]))

        self.assertEqual(len(opps), 1)
        opp = opps[0]
        self.assertEqual(opp.arb_type, "binary")
        self.assertAlmostEqual(opp.total_cost, 0.97, places=2)
        self.assertAlmostEqual(opp.raw_edge, 0.03, places=2)
        self.assertEqual(len(opp.legs), 2)

    def test_no_arb_when_sum_equals_one(self):
        """YES=$0.50 + NO=$0.50 = $1.00 → no arb."""
        market = Market(
            market_id="bin2",
            title="Will it snow?",
            platform=Platform.POLYMARKET,
            outcomes=[
                Outcome(token_id="yes1", name="Yes", yes_price=0.50, yes_ask=0.50, platform=Platform.POLYMARKET),
                Outcome(token_id="no1", name="No", yes_price=0.50, yes_ask=0.50, platform=Platform.POLYMARKET),
            ],
            is_active=True,
        )

        with patch("strategies.arb_engine.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "arb": {"enabled": True, "min_edge": 0.015, "order_size": 5.0,
                        "cross_platform": False, "neg_risk": False, "max_legs": 15, "max_slippage_pct": 0.02},
            }
            opps = asyncio.run(self.engine.scan([market]))

        self.assertEqual(len(opps), 0)

    def test_no_arb_below_min_edge(self):
        """YES=$0.49 + NO=$0.50 = $0.99 → 1% < 1.5% min edge."""
        market = Market(
            market_id="bin3",
            title="Test market",
            platform=Platform.POLYMARKET,
            outcomes=[
                Outcome(token_id="yes1", name="Yes", yes_price=0.49, yes_ask=0.49, platform=Platform.POLYMARKET),
                Outcome(token_id="no1", name="No", yes_price=0.50, yes_ask=0.50, platform=Platform.POLYMARKET),
            ],
            is_active=True,
        )

        with patch("strategies.arb_engine.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "arb": {"enabled": True, "min_edge": 0.015, "order_size": 5.0,
                        "cross_platform": False, "neg_risk": False, "max_legs": 15, "max_slippage_pct": 0.02},
            }
            opps = asyncio.run(self.engine.scan([market]))

        self.assertEqual(len(opps), 0)


class TestNegRiskArb(unittest.TestCase):
    """Test multi-outcome NegRisk arb detection."""

    def setUp(self):
        self.engine = ArbEngine()

    def test_detects_neg_risk_arb(self):
        """6 temperature buckets summing to $0.94 → 6.38% arb."""
        outcomes = [
            Outcome(token_id=f"tok{i}", name=f"{30+i*5}-{35+i*5}°F",
                    yes_price=p, yes_ask=p, platform=Platform.POLYMARKET)
            for i, p in enumerate([0.05, 0.12, 0.25, 0.30, 0.15, 0.07])
        ]
        # Sum = 0.94

        market = Market(
            market_id="neg1",
            title="NYC temp buckets",
            platform=Platform.POLYMARKET,
            outcomes=outcomes,
            is_active=True,
        )

        with patch("strategies.arb_engine.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "arb": {"enabled": True, "min_edge": 0.015, "order_size": 5.0,
                        "cross_platform": False, "neg_risk": True, "max_legs": 15, "max_slippage_pct": 0.02},
            }
            opps = asyncio.run(self.engine.scan([market]))

        self.assertEqual(len(opps), 1)
        opp = opps[0]
        self.assertEqual(opp.arb_type, "neg_risk")
        self.assertAlmostEqual(opp.total_cost, 0.94, places=2)
        self.assertAlmostEqual(opp.raw_edge, 0.06, places=2)
        self.assertEqual(len(opp.legs), 6)


class TestFeeEstimation(unittest.TestCase):
    """Test fee estimation."""

    def setUp(self):
        self.engine = ArbEngine()

    def test_polymarket_weather_zero_fees(self):
        """Polymarket weather markets have zero fees."""
        fee = self.engine._estimate_fees(Platform.POLYMARKET, [0.50, 0.50])
        self.assertEqual(fee, 0.0)

    def test_kalshi_has_fees(self):
        """Kalshi has quadratic fees."""
        fee = self.engine._estimate_fees(Platform.KALSHI, [0.50])
        self.assertGreater(fee, 0.0)


if __name__ == "__main__":
    unittest.main()
