"""Telegram bot for alerts, monitoring, and remote control."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class TelegramAlert:
    """
    Telegram notification system.

    Commands:
    /status     - Current bankroll, open positions, daily PnL
    /positions  - List all open positions with current prices
    /history    - Last 20 trades with outcomes
    /pause      - Pause trading
    /resume     - Resume trading
    /kill       - Emergency stop
    /stats      - All-time statistics
    """

    def __init__(self):
        self.token = os.getenv("TELEGRAM_TOKEN", "")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
        self._bot = None
        self._handlers: dict[str, Callable] = {}

    async def initialize(self):
        """Start the Telegram bot."""
        if not self.token or not self.chat_id:
            logger.warning("Telegram not configured (missing TELEGRAM_TOKEN or TELEGRAM_CHAT_ID)")
            return

        try:
            from telegram import Bot
            self._bot = Bot(token=self.token)
            logger.info("Telegram bot initialized")
        except ImportError:
            logger.warning("python-telegram-bot not installed, alerts disabled")
        except Exception as e:
            logger.warning("Telegram init failed: %s", e)

    def register_handler(self, command: str, handler: Callable):
        """Register a command handler."""
        self._handlers[command] = handler

    async def send(self, message: str, parse_mode: str = "HTML"):
        """Send a message to the configured chat."""
        if not self._bot or not self.chat_id:
            logger.info("[Telegram OFF] %s", message[:100])
            return

        try:
            # Telegram max message length is 4096
            if len(message) > 4000:
                # Split into chunks
                for i in range(0, len(message), 4000):
                    await self._bot.send_message(
                        chat_id=self.chat_id,
                        text=message[i:i+4000],
                        parse_mode=parse_mode,
                    )
            else:
                await self._bot.send_message(
                    chat_id=self.chat_id,
                    text=message,
                    parse_mode=parse_mode,
                )
        except Exception as e:
            logger.error("Telegram send failed: %s", e)

    async def alert_trade(
        self,
        strategy: str,
        side: str,
        market_title: str,
        price: float,
        size: float,
        edge: float,
        mode: str = "",
        model_prob: float = 0.0,
        platform: str = "",
        is_dry_run: bool = False,
    ):
        """Send trade alert."""
        prefix = "[DRY RUN] " if is_dry_run else ""
        strategy_emoji = "W" if strategy == "weather" else "A"
        mode_str = f" Mode {mode}" if mode else ""

        msg = (
            f"{prefix}<b>[{strategy_emoji}]{mode_str} Trade Executed</b>\n"
            f"Market: {_escape(market_title[:60])}\n"
            f"Side: <b>{side}</b> @ ${price:.2f}\n"
            f"Size: ${size:.2f}\n"
            f"Edge: {edge:.1%}\n"
        )

        if model_prob > 0:
            msg += f"Model Prob: {model_prob:.1%}\n"
        if platform:
            msg += f"Platform: {platform}\n"

        msg += f"Time: {datetime.now(timezone.utc).strftime('%H:%M UTC')}"

        await self.send(msg)

    async def alert_arb(
        self,
        market_title: str,
        arb_type: str,
        num_legs: int,
        total_cost: float,
        net_edge: float,
        estimated_profit: float,
        is_dry_run: bool = False,
    ):
        """Send arb alert."""
        prefix = "[DRY RUN] " if is_dry_run else ""
        msg = (
            f"{prefix}<b>[A] Arbitrage Detected</b>\n"
            f"Market: {_escape(market_title[:60])}\n"
            f"Type: {arb_type}\n"
            f"Legs: {num_legs}\n"
            f"Total Cost: ${total_cost:.2f}\n"
            f"Net Edge: {net_edge:.2%}\n"
            f"Est. Profit: ${estimated_profit:.4f}\n"
            f"Time: {datetime.now(timezone.utc).strftime('%H:%M UTC')}"
        )
        await self.send(msg)

    async def alert_killswitch(self, reason: str, cooldown_hours: float):
        """Send killswitch alert."""
        msg = (
            f"<b>KILLSWITCH TRIGGERED</b>\n"
            f"Reason: {_escape(reason)}\n"
            f"Cooldown: {cooldown_hours:.1f}h\n"
            f"Trading paused until cooldown expires.\n"
            f"Use /resume to override."
        )
        await self.send(msg)

    async def send_daily_summary(
        self,
        bankroll: float,
        daily_pnl: float,
        daily_stats: dict,
        position_summary: dict,
        risk_status: dict,
    ):
        """Send daily summary report."""
        msg = (
            f"<b>Daily Summary - {datetime.now(timezone.utc).strftime('%Y-%m-%d')}</b>\n"
            f"{'='*30}\n"
            f"Bankroll: ${bankroll:.2f}\n"
            f"Daily PnL: ${daily_pnl:+.2f}\n"
            f"Trades: {daily_stats.get('total_trades', 0)} "
            f"(W:{daily_stats.get('weather_trades', 0)} A:{daily_stats.get('arb_trades', 0)})\n"
            f"Win Rate: {daily_stats.get('win_rate', 0):.1f}%\n"
            f"Avg Edge: {daily_stats.get('avg_edge', 0):.2%}\n"
            f"{'='*30}\n"
            f"Open Positions: {position_summary.get('open_positions', 0)}\n"
            f"Total Exposure: ${position_summary.get('total_cost_basis', 0):.2f}\n"
            f"Unrealized PnL: ${position_summary.get('total_unrealized_pnl', 0):+.2f}\n"
            f"Exposure %: {risk_status.get('exposure_pct', 0):.1f}%\n"
        )

        if risk_status.get("killswitch"):
            msg += f"\nKillswitch: ACTIVE until {risk_status.get('killswitch_until', 'N/A')}"

        await self.send(msg)

    async def alert_error(self, error: str):
        """Send error alert."""
        msg = f"<b>Error</b>\n{_escape(error[:500])}"
        await self.send(msg)

    async def close(self):
        """Cleanup."""
        pass


def _escape(text: str) -> str:
    """Escape HTML special characters for Telegram."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
