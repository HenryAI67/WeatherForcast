"""Unit tests for risk manager."""

import unittest
from unittest.mock import patch

from engine.risk_manager import RiskManager


class TestRiskManager(unittest.TestCase):
    """Test risk management rules."""

    def setUp(self):
        with patch("engine.risk_manager.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "risk": {
                    "max_bet_per_trade": 5.0,
                    "max_bankroll_pct": 0.02,
                    "max_daily_loss_pct": 0.10,
                    "max_open_positions": 15,
                    "max_exposure_per_market": 10.0,
                    "max_global_exposure_pct": 0.50,
                    "max_slippage_pct": 0.02,
                    "killswitch_cooldown_hours": 6,
                    "min_liquidity_usd": 50,
                    "max_orderbook_pct": 0.50,
                },
                "enhancements": {"correlation_tracking": False},
            }
            self.rm = RiskManager()

    def test_allows_valid_trade(self):
        """Normal trade within all limits should be allowed."""
        with patch("engine.risk_manager.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "risk": {
                    "max_bet_per_trade": 5.0, "max_bankroll_pct": 0.02,
                    "max_daily_loss_pct": 0.10, "max_open_positions": 15,
                    "max_exposure_per_market": 10.0, "max_global_exposure_pct": 0.50,
                    "max_slippage_pct": 0.02, "killswitch_cooldown_hours": 6,
                    "min_liquidity_usd": 50, "max_orderbook_pct": 0.50,
                },
                "enhancements": {},
            }
            allowed, reason = self.rm.can_trade(2.0, 200.0, "mkt1")
        self.assertTrue(allowed)
        self.assertEqual(reason, "OK")

    def test_blocks_over_max_bet(self):
        """Trade exceeding max_bet should be blocked."""
        with patch("engine.risk_manager.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "risk": {
                    "max_bet_per_trade": 5.0, "max_bankroll_pct": 0.02,
                    "max_daily_loss_pct": 0.10, "max_open_positions": 15,
                    "max_exposure_per_market": 10.0, "max_global_exposure_pct": 0.50,
                    "max_slippage_pct": 0.02, "killswitch_cooldown_hours": 6,
                    "min_liquidity_usd": 50, "max_orderbook_pct": 0.50,
                },
                "enhancements": {},
            }
            allowed, reason = self.rm.can_trade(10.0, 200.0)
        self.assertFalse(allowed)
        self.assertIn("max", reason.lower())

    def test_blocks_over_bankroll_pct(self):
        """Trade > 2% of bankroll should be blocked."""
        with patch("engine.risk_manager.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "risk": {
                    "max_bet_per_trade": 50.0, "max_bankroll_pct": 0.02,
                    "max_daily_loss_pct": 0.10, "max_open_positions": 15,
                    "max_exposure_per_market": 100.0, "max_global_exposure_pct": 0.50,
                    "max_slippage_pct": 0.02, "killswitch_cooldown_hours": 6,
                    "min_liquidity_usd": 50, "max_orderbook_pct": 0.50,
                },
                "enhancements": {},
            }
            # 2% of $100 = $2, try $3
            allowed, reason = self.rm.can_trade(3.0, 100.0)
        self.assertFalse(allowed)
        self.assertIn("bankroll", reason.lower())

    def test_killswitch_on_daily_loss(self):
        """Killswitch triggers at max_daily_loss_pct."""
        with patch("engine.risk_manager.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "risk": {
                    "max_bet_per_trade": 5.0, "max_bankroll_pct": 0.10,
                    "max_daily_loss_pct": 0.10, "max_open_positions": 15,
                    "max_exposure_per_market": 100.0, "max_global_exposure_pct": 0.50,
                    "max_slippage_pct": 0.02, "killswitch_cooldown_hours": 6,
                    "min_liquidity_usd": 50, "max_orderbook_pct": 0.50,
                },
                "enhancements": {},
            }
            # Simulate losing 12% of $200 bankroll = -$24
            self.rm.state.daily_pnl = -24.0
            allowed, reason = self.rm.can_trade(1.0, 200.0)

        self.assertFalse(allowed)
        self.assertTrue(self.rm.state.killswitch_active)

    def test_max_positions_limit(self):
        """Block when max open positions reached."""
        self.rm.state.open_positions = 15
        with patch("engine.risk_manager.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "risk": {
                    "max_bet_per_trade": 5.0, "max_bankroll_pct": 0.02,
                    "max_daily_loss_pct": 0.10, "max_open_positions": 15,
                    "max_exposure_per_market": 10.0, "max_global_exposure_pct": 0.50,
                    "max_slippage_pct": 0.02, "killswitch_cooldown_hours": 6,
                    "min_liquidity_usd": 50, "max_orderbook_pct": 0.50,
                },
                "enhancements": {},
            }
            allowed, reason = self.rm.can_trade(1.0, 200.0)
        self.assertFalse(allowed)
        self.assertIn("position", reason.lower())

    def test_global_exposure_limit(self):
        """Block when 50% of bankroll is deployed."""
        self.rm.state.total_exposure = 95.0
        with patch("engine.risk_manager.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "risk": {
                    "max_bet_per_trade": 50.0, "max_bankroll_pct": 0.10,
                    "max_daily_loss_pct": 0.10, "max_open_positions": 15,
                    "max_exposure_per_market": 100.0, "max_global_exposure_pct": 0.50,
                    "max_slippage_pct": 0.02, "killswitch_cooldown_hours": 6,
                    "min_liquidity_usd": 50, "max_orderbook_pct": 0.50,
                },
                "enhancements": {},
            }
            # $95 + $10 = $105 > 50% of $200
            allowed, reason = self.rm.can_trade(10.0, 200.0)
        self.assertFalse(allowed)
        self.assertIn("global", reason.lower())

    def test_slippage_check(self):
        """Slippage within 2% is OK, beyond is not."""
        with patch("engine.risk_manager.load_config") as mock_cfg:
            mock_cfg.return_value = {"risk": {"max_slippage_pct": 0.02}}
            self.assertTrue(self.rm.check_slippage(0.50, 0.509))  # 1.8% OK
            self.assertFalse(self.rm.check_slippage(0.50, 0.55))  # 10% not OK

    def test_orderbook_depth_limit(self):
        """Don't take more than 50% of orderbook depth."""
        with patch("engine.risk_manager.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "risk": {
                    "max_bet_per_trade": 50.0, "max_bankroll_pct": 1.0,
                    "max_daily_loss_pct": 0.10, "max_open_positions": 15,
                    "max_exposure_per_market": 100.0, "max_global_exposure_pct": 0.50,
                    "max_slippage_pct": 0.02, "killswitch_cooldown_hours": 6,
                    "min_liquidity_usd": 50, "max_orderbook_pct": 0.50,
                },
                "enhancements": {},
            }
            # $30 bet vs $50 depth = 60% > 50% limit
            allowed, reason = self.rm.can_trade(30.0, 1000.0, orderbook_depth=50.0)
        self.assertFalse(allowed)
        self.assertIn("orderbook", reason.lower())

    def test_record_and_track(self):
        """Recording trades updates state correctly."""
        self.rm.record_trade(5.0, "mkt1", "NYC")
        self.assertEqual(self.rm.state.open_positions, 1)
        self.assertEqual(self.rm.state.total_exposure, 5.0)
        self.assertEqual(self.rm.state.exposure_by_market["mkt1"], 5.0)

        self.rm.record_pnl(2.0, "mkt1", 5.0, "NYC")
        self.assertEqual(self.rm.state.open_positions, 0)
        self.assertEqual(self.rm.state.total_exposure, 0.0)
        self.assertEqual(self.rm.state.daily_pnl, 2.0)

    def test_force_pause_and_resume(self):
        """Manual killswitch and resume."""
        with patch("engine.risk_manager.load_config") as mock_cfg:
            mock_cfg.return_value = {"risk": {"killswitch_cooldown_hours": 6}}
            self.rm.force_pause()
        self.assertTrue(self.rm.state.killswitch_active)

        self.rm.force_resume()
        self.assertFalse(self.rm.state.killswitch_active)


if __name__ == "__main__":
    unittest.main()
