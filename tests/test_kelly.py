"""Unit tests for Kelly criterion position sizing."""

import unittest
from unittest.mock import patch

from engine.kelly import KellySizer


class TestKellySizer(unittest.TestCase):
    """Test half-Kelly position sizing."""

    def setUp(self):
        with patch("engine.kelly.load_config") as mock_cfg:
            mock_cfg.return_value = {
                "kelly": {"fraction": 0.5, "min_bet": 0.50, "max_bet": 5.00},
            }
            self.kelly = KellySizer()

    def test_basic_kelly(self):
        """60% win at $0.30 price → f* = 0.4286, half = 0.2143."""
        size = self.kelly.calculate(
            model_prob=0.60,
            market_price=0.30,
            bankroll=200.0,
        )
        # f* = (0.60 - 0.30) / (1 - 0.30) = 0.4286
        # Half-Kelly = 0.2143
        # $200 * 0.2143 = $42.86
        # Capped at max_bet ($5) and max_bankroll_pct (2% = $4)
        self.assertGreater(size, 0)
        self.assertLessEqual(size, 5.0)  # max_bet cap
        self.assertLessEqual(size, 4.0)  # 2% of $200

    def test_no_edge_returns_zero(self):
        """When model_prob <= market_price, bet = 0."""
        size = self.kelly.calculate(
            model_prob=0.30,
            market_price=0.35,
            bankroll=200.0,
        )
        self.assertEqual(size, 0.0)

    def test_below_min_bet(self):
        """Tiny edge → below min_bet → 0."""
        size = self.kelly.calculate(
            model_prob=0.10,
            market_price=0.09,
            bankroll=10.0,
        )
        # f* = 0.01/0.91 = 0.011
        # half = 0.0055
        # $10 * 0.0055 = $0.055 < $0.50 min
        self.assertEqual(size, 0.0)

    def test_max_bet_cap(self):
        """Large edge + large bankroll → capped at max_bet."""
        size = self.kelly.calculate(
            model_prob=0.90,
            market_price=0.10,
            bankroll=10000.0,
            max_bankroll_pct=0.10,  # high cap to test max_bet
        )
        self.assertLessEqual(size, 5.0)

    def test_bankroll_pct_cap(self):
        """2% of bankroll is lower than max_bet."""
        size = self.kelly.calculate(
            model_prob=0.80,
            market_price=0.30,
            bankroll=100.0,
            max_bankroll_pct=0.02,
        )
        self.assertLessEqual(size, 2.0)  # 2% of $100

    def test_zero_bankroll(self):
        """Zero bankroll returns 0."""
        size = self.kelly.calculate(model_prob=0.60, market_price=0.30, bankroll=0.0)
        self.assertEqual(size, 0.0)

    def test_invalid_probabilities(self):
        """Invalid probabilities return 0."""
        self.assertEqual(self.kelly.calculate(0, 0.30, 100), 0.0)
        self.assertEqual(self.kelly.calculate(1, 0.30, 100), 0.0)
        self.assertEqual(self.kelly.calculate(0.5, 0, 100), 0.0)
        self.assertEqual(self.kelly.calculate(0.5, 1, 100), 0.0)

    def test_arb_sizing(self):
        """Arb sizing is more aggressive (risk-free)."""
        size = self.kelly.calculate_arb(
            net_edge=0.03,
            total_cost=0.97,
            bankroll=200.0,
        )
        self.assertGreater(size, 0)
        # Arb allows up to 2x normal max
        self.assertLessEqual(size, 10.0)

    def test_ladder_sizing(self):
        """Ladder sizing across multiple legs."""
        size = self.kelly.calculate_ladder(
            total_prob=0.80,
            total_cost=0.50,
            bankroll=200.0,
            num_legs=4,
        )
        self.assertGreater(size, 0)


if __name__ == "__main__":
    unittest.main()
