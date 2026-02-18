"""Integration test: paper trading simulation."""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from clients.base import Market, Orderbook, OrderbookLevel, Outcome, Platform
from strategies.weather_engine import WeatherEngine
from strategies.arb_engine import ArbEngine
from engine.kelly import KellySizer
from engine.risk_manager import RiskManager


def make_config():
    return {
        "mode": "dry_run",
        "weather": {
            "enabled": True, "min_edge": 0.08, "max_resolution_hours": 48,
            "cities": {
                "NYC": {"lat": 40.7128, "lon": -74.006, "keywords": ["nyc", "new york"]},
                "London": {"lat": 51.5074, "lon": -0.1278, "keywords": ["london"]},
            },
            "modes": {"ensemble_edge": True, "price_rules": True, "ladder": False, "lag_exploit": False},
            "price_rules": {"buy_yes_below": 0.12, "buy_no_above": 0.88, "max_per_position": 1.0},
        },
        "arb": {
            "enabled": True, "min_edge": 0.015, "order_size": 5.0,
            "cross_platform": False, "neg_risk": True, "max_legs": 15, "max_slippage_pct": 0.02,
        },
        "risk": {
            "max_bet_per_trade": 5.0, "max_bankroll_pct": 0.02,
            "max_daily_loss_pct": 0.10, "max_open_positions": 15,
            "max_exposure_per_market": 10.0, "max_global_exposure_pct": 0.50,
            "max_slippage_pct": 0.02, "killswitch_cooldown_hours": 6,
            "min_liquidity_usd": 50, "max_orderbook_pct": 0.50,
        },
        "kelly": {"fraction": 0.5, "min_bet": 0.50, "max_bet": 5.00},
        "enhancements": {},
    }


class TestFullPipeline(unittest.TestCase):
    """Test the full scan → edge → size → risk pipeline."""

    def test_weather_pipeline(self):
        """Full pipeline: market → forecast → edge → kelly → risk check."""
        aggregator = MagicMock()
        aggregator.get_consensus_probability = AsyncMock(return_value={
            "probability": 0.55,
            "open_meteo_prob": 0.57,
            "nws_prob": 0.53,
            "ensemble_members": [42] * 17 + [38] * 14,
            "divergence": 0.04,
            "confidence": 1.0,
            "sources_used": 2,
        })

        engine = WeatherEngine(aggregator)

        from datetime import datetime, timedelta
        market = Market(
            market_id="sim1",
            title="Highest temperature in NYC on Feb 20?",
            platform=Platform.POLYMARKET,
            outcomes=[
                Outcome(token_id="tok_sim", name="40-45°F", yes_price=0.30, yes_ask=0.30, platform=Platform.POLYMARKET),
            ],
            resolution_date=datetime.utcnow() + timedelta(hours=24),
            city="NYC",
            target_date=datetime.utcnow() + timedelta(hours=24),
            metric="temperature_high",
        )

        with patch("strategies.weather_engine.load_config", return_value=make_config()):
            opps = asyncio.run(engine.scan([market]))

        self.assertGreater(len(opps), 0)
        opp = opps[0]

        # Size with Kelly
        with patch("engine.kelly.load_config", return_value=make_config()):
            kelly = KellySizer()
            size = kelly.calculate(opp.model_prob, opp.market_price, 200.0)

        self.assertGreater(size, 0)
        self.assertLessEqual(size, 5.0)

        # Risk check
        with patch("engine.risk_manager.load_config", return_value=make_config()):
            rm = RiskManager()
            allowed, reason = rm.can_trade(size, 200.0, "sim1", "NYC")

        self.assertTrue(allowed)

    def test_arb_pipeline(self):
        """Full arb pipeline: market → detection → sizing → risk."""
        engine = ArbEngine()

        market = Market(
            market_id="arb_sim",
            title="Test arb market",
            platform=Platform.POLYMARKET,
            outcomes=[
                Outcome(token_id="y1", name="Yes", yes_price=0.47, yes_ask=0.47, platform=Platform.POLYMARKET),
                Outcome(token_id="n1", name="No", yes_price=0.48, yes_ask=0.48, platform=Platform.POLYMARKET),
            ],
            is_active=True,
        )

        with patch("strategies.arb_engine.load_config", return_value=make_config()):
            opps = asyncio.run(engine.scan([market]))

        self.assertEqual(len(opps), 1)
        opp = opps[0]
        self.assertGreater(opp.net_edge, 0.015)

        # Kelly for arb
        with patch("engine.kelly.load_config", return_value=make_config()):
            kelly = KellySizer()
            size = kelly.calculate_arb(opp.net_edge, opp.total_cost, 200.0)

        self.assertGreater(size, 0)

    def test_no_trade_when_risk_blocked(self):
        """Pipeline stops when risk manager blocks."""
        with patch("engine.risk_manager.load_config", return_value=make_config()):
            rm = RiskManager()
            # Exhaust positions
            for i in range(15):
                rm.record_trade(1.0, f"mkt_{i}")

            allowed, reason = rm.can_trade(1.0, 200.0)
            self.assertFalse(allowed)

    def test_bankroll_compounding(self):
        """Simulate compounding over multiple winning trades."""
        with patch("engine.kelly.load_config", return_value=make_config()):
            kelly = KellySizer()

        bankroll = 200.0
        wins = 0
        losses = 0

        # Simulate 20 trades with 70% win rate
        import random
        random.seed(42)

        for _ in range(20):
            model_prob = 0.60
            market_price = 0.40
            size = kelly.calculate(model_prob, market_price, bankroll)

            if size <= 0:
                continue

            if random.random() < 0.70:  # Win
                pnl = (1.0 - market_price) * (size / market_price) * market_price - size
                pnl = (1.0 / market_price - 1) * size  # Simplified: win = (1/price - 1) * bet
                bankroll += pnl
                wins += 1
            else:  # Loss
                bankroll -= size
                losses += 1

        # With 70% win rate on +EV trades, bankroll should grow
        self.assertGreater(bankroll, 200.0)
        self.assertGreater(wins, losses)


class TestOrderbookWalk(unittest.TestCase):
    """Test orderbook depth analysis."""

    def test_walk_book_simple(self):
        """Walking orderbook for $5 target."""
        book = Orderbook(
            asks=[
                OrderbookLevel(price=0.30, size=10),
                OrderbookLevel(price=0.31, size=20),
                OrderbookLevel(price=0.32, size=50),
            ]
        )

        avg_fill = book.walk_book("BUY", 5.0)
        # $5 at $0.30 = ~16.67 contracts from first level
        # All fills at $0.30
        self.assertAlmostEqual(avg_fill, 0.30, places=2)

    def test_walk_book_crosses_levels(self):
        """Walking orderbook that crosses price levels."""
        book = Orderbook(
            asks=[
                OrderbookLevel(price=0.30, size=5),   # $1.50 available
                OrderbookLevel(price=0.35, size=5),   # $1.75 available
                OrderbookLevel(price=0.40, size=100),  # plenty
            ]
        )

        avg_fill = book.walk_book("BUY", 5.0)
        # Will need to cross into higher price levels
        self.assertGreater(avg_fill, 0.30)
        self.assertLess(avg_fill, 0.40)

    def test_depth_at_price(self):
        """Total depth available up to a price."""
        book = Orderbook(
            asks=[
                OrderbookLevel(price=0.30, size=10),
                OrderbookLevel(price=0.31, size=20),
                OrderbookLevel(price=0.35, size=50),
            ]
        )

        depth = book.depth_at_price("BUY", 0.32)
        self.assertEqual(depth, 30)  # 10 + 20 at prices <= 0.32


if __name__ == "__main__":
    unittest.main()
