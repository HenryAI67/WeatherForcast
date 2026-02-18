"""
Unified Prediction Market Arbitrage Engine
Weather Forecast Arbitrage + Sum-to-One Guaranteed Profit
Polymarket + Kalshi Cross-Platform

Entry point and main scan loop.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from config_loader import load_config, setup_config_reload
from clients.base import Platform, Orderbook
from clients.polymarket_client import PolymarketClient
from clients.kalshi_client import KalshiClient
from forecast.aggregator import ForecastAggregator
from strategies.weather_engine import WeatherEngine
from strategies.arb_engine import ArbEngine
from engine.risk_manager import RiskManager
from engine.kelly import KellySizer
from engine.executor import Executor
from engine.position_manager import PositionManager
from monitoring.logger import TradeLogger
from monitoring.telegram_bot import TelegramAlert


def setup_logging(level: str = "INFO"):
    """Configure logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("bot.log", mode="a"),
        ],
    )


class APICircuitBreaker:
    """
    Trips after N consecutive errors on a data source.
    Prevents hammering a failing API.
    """

    def __init__(self, threshold: int = 5, cooldown_seconds: float = 300):
        self._errors: dict[str, int] = {}
        self._tripped: dict[str, float] = {}  # source -> trip_time
        self._threshold = threshold
        self._cooldown = cooldown_seconds

    def record_success(self, source: str):
        self._errors[source] = 0

    def record_error(self, source: str) -> bool:
        """Record error. Returns True if circuit is now open (should stop calling)."""
        self._errors[source] = self._errors.get(source, 0) + 1
        if self._errors[source] >= self._threshold:
            self._tripped[source] = time.monotonic()
            return True
        return False

    def is_open(self, source: str) -> bool:
        """True if circuit is open (source should not be called)."""
        if source not in self._tripped:
            return False
        elapsed = time.monotonic() - self._tripped[source]
        if elapsed >= self._cooldown:
            # Reset after cooldown
            del self._tripped[source]
            self._errors[source] = 0
            return False
        return True

    def status(self) -> dict:
        return {
            src: {
                "errors": self._errors.get(src, 0),
                "tripped": src in self._tripped,
            }
            for src in set(list(self._errors.keys()) + list(self._tripped.keys()))
        }


class StaleDataDetector:
    """Detects when market data hasn't been refreshed recently."""

    def __init__(self, max_age_seconds: float = 600):
        self._last_update: dict[str, float] = {}
        self._max_age = max_age_seconds

    def mark_updated(self, source: str):
        self._last_update[source] = time.monotonic()

    def is_stale(self, source: str) -> bool:
        last = self._last_update.get(source)
        if last is None:
            return True
        return (time.monotonic() - last) > self._max_age


class ArbitrageBot:
    """Main bot orchestrator."""

    def __init__(self):
        self.config = load_config()
        self.running = False
        self.paused = False

        # Components
        self.poly_client: PolymarketClient | None = None
        self.kalshi_client: KalshiClient | None = None
        self.aggregator = ForecastAggregator()
        self.weather_engine = WeatherEngine(self.aggregator)
        self.arb_engine = ArbEngine()
        self.risk_manager = RiskManager()
        self.kelly = KellySizer()
        self.executor: Executor | None = None
        self.position_manager: PositionManager | None = None
        self.trade_logger = TradeLogger()
        self.telegram = TelegramAlert()

        # Resilience
        self.circuit_breaker = APICircuitBreaker()
        self.stale_detector = StaleDataDetector()

        # State
        self.bankroll = 0.0
        self.scan_count = 0
        self._last_summary_date = ""

    async def initialize(self):
        """Initialize all components."""
        log = logging.getLogger(__name__)
        log.info("=" * 60)
        log.info("Unified Prediction Market Arbitrage Engine v2.1")
        log.info("Mode: %s", self.config.get("mode", "dry_run"))
        log.info("=" * 60)

        # Initialize clients
        if self.config.get("polymarket", {}).get("enabled", True):
            self.poly_client = PolymarketClient(self.config.get("polymarket", {}))
            await self.poly_client.connect()

        if self.config.get("kalshi", {}).get("enabled", True):
            self.kalshi_client = KalshiClient(self.config.get("kalshi", {}))
            await self.kalshi_client.connect()

        # Initialize executor
        self.executor = Executor(
            poly_client=self.poly_client,
            kalshi_client=self.kalshi_client,
            risk_manager=self.risk_manager,
        )

        # Initialize position manager
        self.position_manager = PositionManager(
            poly_client=self.poly_client,
            kalshi_client=self.kalshi_client,
        )

        # Initialize monitoring
        await self.trade_logger.initialize()
        await self.telegram.initialize()

        # Setup config reload on SIGHUP
        setup_config_reload()

        # Get initial bankroll
        await self._refresh_bankroll()

        # Safety: block live mode with zero bankroll
        if self.config.get("mode") == "live" and self.bankroll <= 0:
            log.critical(
                "LIVE MODE with $0 bankroll! Cannot determine real balance. "
                "Set bankroll in config or check API credentials. Falling back to dry_run."
            )
            self.config["mode"] = "dry_run"

        await self.telegram.send(
            f"<b>Bot Started</b>\n"
            f"Mode: {self.config.get('mode', 'dry_run')}\n"
            f"Bankroll: ${self.bankroll:.2f}\n"
            f"Weather: {'ON' if self.config.get('weather', {}).get('enabled') else 'OFF'}\n"
            f"Arb: {'ON' if self.config.get('arb', {}).get('enabled') else 'OFF'}\n"
            f"Platforms: "
            f"{'Poly ' if self.poly_client else ''}"
            f"{'Kalshi' if self.kalshi_client else ''}"
        )

        log.info("Initialization complete. Bankroll: $%.2f", self.bankroll)

    # -- Telegram command handlers --

    async def _cmd_status(self):
        risk = self.risk_manager.get_status(self.bankroll)
        daily = await self.trade_logger.get_daily_stats()
        pos = self.position_manager.get_summary()
        await self.telegram.send_daily_summary(
            self.bankroll, risk["daily_pnl"], daily, pos, risk
        )

    async def _cmd_positions(self):
        pos = self.position_manager.get_summary()
        if not pos["positions"]:
            await self.telegram.send("No open positions.")
            return
        msg = "<b>Open Positions</b>\n"
        for p in pos["positions"]:
            msg += (
                f"\n{p['title']}\n"
                f"  {p['side']} @ ${p['entry']:.2f} -> ${p['current']:.2f} "
                f"PnL: ${p['pnl']:+.2f} ({p['age_h']:.0f}h)\n"
            )
        await self.telegram.send(msg)

    async def _cmd_history(self):
        trades = await self.trade_logger.get_recent_trades(20)
        if not trades:
            await self.telegram.send("No trade history.")
            return
        msg = "<b>Last 20 Trades</b>\n"
        for t in trades:
            pnl = t.get("pnl")
            pnl_str = f"${pnl:+.2f}" if pnl is not None else "open"
            msg += (
                f"{t['timestamp'][:16]} {t['strategy'][0].upper()} "
                f"{t['side']} ${t['entry_price']:.2f} -> {pnl_str}\n"
            )
        await self.telegram.send(msg)

    async def _cmd_pause(self):
        self.paused = True
        await self.telegram.send("Trading PAUSED. Markets still scanned. Use /resume to continue.")

    async def _cmd_resume(self):
        self.paused = False
        self.risk_manager.force_resume()
        await self.telegram.send("Trading RESUMED.")

    async def _cmd_kill(self):
        self.risk_manager.force_pause()
        await self.telegram.send("EMERGENCY STOP. All trading halted. Use /resume to restart.")

    async def _cmd_stats(self):
        stats = await self.trade_logger.get_all_time_stats()
        cb = self.circuit_breaker.status()
        msg = (
            f"<b>All-Time Stats</b>\n"
            f"Total Trades: {stats.get('total_trades', 0)}\n"
            f"Total PnL: ${stats.get('total_pnl', 0):+.2f}\n"
            f"Win Rate: {stats.get('win_rate', 0):.1f}%\n"
            f"Best Trade: ${stats.get('best_trade', 0):+.2f}\n"
            f"Worst Trade: ${stats.get('worst_trade', 0):+.2f}\n"
            f"Total Volume: ${stats.get('total_volume', 0):,.2f}\n"
            f"Since: {stats.get('first_trade', 'N/A')}\n"
        )
        if cb:
            msg += "\n<b>Circuit Breakers</b>\n"
            for src, info in cb.items():
                status = "OPEN" if info["tripped"] else "ok"
                msg += f"  {src}: {status} (errors: {info['errors']})\n"
        await self.telegram.send(msg)

    async def _refresh_bankroll(self):
        """Refresh bankroll from wallet balances."""
        total = 0.0
        if self.poly_client:
            try:
                total += await self.poly_client.get_balance()
            except Exception:
                pass
        if self.kalshi_client:
            try:
                total += await self.kalshi_client.get_balance()
            except Exception:
                pass

        if total > 0:
            self.bankroll = total
        elif self.config.get("mode") != "live":
            # Only use fallback for dry_run/paper modes
            self.bankroll = self.config.get("starting_bankroll", 100.0)
        # For live mode with 0 balance, leave bankroll at 0 (safety)

    async def _start_telegram_polling(self):
        """Start polling for Telegram commands in the background."""
        if not self.telegram._bot or not self.telegram.chat_id:
            return

        handlers = {
            "status": self._cmd_status,
            "positions": self._cmd_positions,
            "history": self._cmd_history,
            "pause": self._cmd_pause,
            "resume": self._cmd_resume,
            "kill": self._cmd_kill,
            "stats": self._cmd_stats,
        }

        try:
            from telegram import Update
            from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes

            app = ApplicationBuilder().token(self.telegram.token).build()

            for cmd_name, handler_fn in handlers.items():
                async def make_handler(update: Update, context: ContextTypes.DEFAULT_TYPE, fn=handler_fn):
                    if str(update.effective_chat.id) == str(self.telegram.chat_id):
                        await fn()
                app.add_handler(CommandHandler(cmd_name, make_handler))

            # Run polling in background
            await app.initialize()
            await app.start()
            await app.updater.start_polling(drop_pending_updates=True)

            self._telegram_app = app
            logging.getLogger(__name__).info("Telegram command polling started")

        except ImportError:
            logging.getLogger(__name__).warning("python-telegram-bot not installed, command polling disabled")
        except Exception as e:
            logging.getLogger(__name__).warning("Telegram polling setup failed: %s", e)

    async def _stop_telegram_polling(self):
        """Stop Telegram polling."""
        app = getattr(self, "_telegram_app", None)
        if app:
            try:
                await app.updater.stop()
                await app.stop()
                await app.shutdown()
            except Exception:
                pass

    # -- Platform-aware orderbook fetcher --

    async def _fetch_orderbook(self, token_id: str, platform: Platform = Platform.POLYMARKET) -> Orderbook:
        """Fetch orderbook from the correct platform client."""
        if platform == Platform.KALSHI and self.kalshi_client:
            return await self.kalshi_client.get_orderbook(token_id)
        if self.poly_client:
            return await self.poly_client.get_orderbook(token_id)
        return Orderbook()

    async def run(self):
        """Main scan loop."""
        log = logging.getLogger(__name__)
        self.running = True
        scan_interval = self.config.get("scan_interval", 120)
        is_dry_run = self.config.get("mode", "dry_run") != "live"

        log.info("Starting main loop (interval=%ds, dry_run=%s)", scan_interval, is_dry_run)

        # Start Telegram command polling
        await self._start_telegram_polling()

        while self.running:
            try:
                self.scan_count += 1

                # Check killswitch
                can_trade, reason = self.risk_manager.can_trade(0, self.bankroll)
                if not can_trade and "Killswitch" in reason:
                    log.warning("Killswitch active: %s", reason)
                    await asyncio.sleep(300)
                    continue

                # Refresh config
                self.config = load_config()

                # Refresh bankroll periodically
                if self.scan_count % 10 == 1:
                    await self._refresh_bankroll()

                # Cleanup executor duplicate guard
                if self.executor:
                    self.executor.dup_guard.cleanup()

                # Fetch markets (with circuit breaker)
                all_markets = []

                if self.poly_client and not self.circuit_breaker.is_open("polymarket"):
                    try:
                        poly_weather = await self.poly_client.get_weather_markets()
                        all_markets.extend(poly_weather)
                        self.circuit_breaker.record_success("polymarket")
                        self.stale_detector.mark_updated("polymarket")

                        if self.config.get("arb", {}).get("enabled"):
                            poly_all = await self.poly_client.get_all_markets()
                            weather_ids = {m.market_id for m in poly_weather}
                            for m in poly_all:
                                if m.market_id not in weather_ids:
                                    all_markets.append(m)
                    except Exception as e:
                        tripped = self.circuit_breaker.record_error("polymarket")
                        log.error("Polymarket fetch failed: %s%s", e, " [CIRCUIT OPEN]" if tripped else "")
                        if tripped:
                            await self.telegram.alert_error(f"Polymarket circuit breaker tripped after repeated failures")

                if self.kalshi_client and not self.circuit_breaker.is_open("kalshi"):
                    try:
                        kalshi_weather = await self.kalshi_client.get_weather_markets()
                        all_markets.extend(kalshi_weather)
                        self.circuit_breaker.record_success("kalshi")
                        self.stale_detector.mark_updated("kalshi")
                    except Exception as e:
                        tripped = self.circuit_breaker.record_error("kalshi")
                        log.error("Kalshi fetch failed: %s%s", e, " [CIRCUIT OPEN]" if tripped else "")

                # Stale data check
                for source in ["polymarket", "kalshi"]:
                    if self.stale_detector.is_stale(source):
                        log.warning("Stale data from %s (>10min since last update)", source)

                log.info(
                    "Scan #%d: %d markets fetched (bankroll=$%.2f)",
                    self.scan_count, len(all_markets), self.bankroll,
                )

                if not self.paused:
                    # Strategy 1: Weather Arbitrage
                    await self._run_weather_strategy(all_markets, is_dry_run)

                    # Strategy 2: Sum-to-One Arbitrage
                    await self._run_arb_strategy(all_markets, is_dry_run)

                # Manage open positions (always, even when paused)
                await self._manage_positions()

                # Daily summary
                await self._check_daily_summary()

                await asyncio.sleep(scan_interval)

            except asyncio.CancelledError:
                break
            except Exception as e:
                log.exception("Main loop error: %s", e)
                await self.telegram.alert_error(f"Main loop: {e}")
                await asyncio.sleep(60)

    async def _run_weather_strategy(self, markets: list, is_dry_run: bool):
        """Execute weather strategy scan and trades."""
        log = logging.getLogger(__name__)

        if not self.config.get("weather", {}).get("enabled", True):
            return

        # Platform-aware orderbook fetcher using market's platform
        async def fetch_orderbook(token_id, platform=Platform.POLYMARKET):
            return await self._fetch_orderbook(token_id, platform)

        # Scan for opportunities
        opportunities = await self.weather_engine.scan(markets, fetch_orderbook)

        for opp in opportunities:
            # Size the trade
            if opp.mode == "C":
                total_size = self.kelly.calculate_ladder(
                    opp.model_prob, opp.total_cost, self.bankroll,
                    len(opp.ladder_positions),
                )
            elif opp.mode == "B":
                price_rules = self.config.get("weather", {}).get("price_rules", {})
                max_per = price_rules.get("max_per_position", 1.0)
                total_size = min(max_per, self.kelly.calculate(
                    opp.model_prob, opp.market_price, self.bankroll,
                    max_bet_override=max_per,
                ))
            else:
                total_size = self.kelly.calculate(
                    opp.model_prob, opp.market_price, self.bankroll,
                )

            if total_size <= 0:
                continue

            # Get USD-normalized depth for risk check
            depth_usd = opp.orderbook_depth
            if depth_usd <= 0:
                try:
                    book = await self._fetch_orderbook(opp.token_id, opp.market.platform)
                    depth_usd = book.depth_usd_at_price("BUY", opp.market_price + 0.05)
                except Exception:
                    depth_usd = float("inf")

            # Risk check
            can_trade, reason = self.risk_manager.can_trade(
                total_size, self.bankroll,
                market_id=opp.market.market_id,
                city=opp.market.city,
                orderbook_depth=depth_usd,
            )

            if not can_trade:
                log.debug("Risk blocked: %s (%s)", opp.market.title[:40], reason)
                continue

            # Execute
            if opp.mode == "C":
                for leg in opp.ladder_positions:
                    leg_size = total_size / len(opp.ladder_positions)
                    result = await self.executor.execute_weather_trade(
                        token_id=leg["token_id"],
                        side="YES",
                        price=leg["price"],
                        size_usd=leg_size,
                        platform=opp.market.platform,
                        edge=opp.edge,
                        model_prob=leg.get("prob", opp.model_prob),
                        mode="C",
                    )
                    if result.success:
                        await self._record_trade(result, opp, leg_size)
            else:
                result = await self.executor.execute_weather_trade(
                    token_id=opp.token_id,
                    side=opp.side,
                    price=opp.market_price,
                    size_usd=total_size,
                    platform=opp.market.platform,
                    edge=opp.edge,
                    model_prob=opp.model_prob,
                    mode=opp.mode,
                )

                if result.success:
                    await self._record_trade(result, opp, total_size)

    async def _run_arb_strategy(self, markets: list, is_dry_run: bool):
        """Execute arb strategy scan and trades."""
        log = logging.getLogger(__name__)

        if not self.config.get("arb", {}).get("enabled", True):
            return

        # Platform-aware orderbook fetcher
        async def fetch_orderbook(token_id, platform=Platform.POLYMARKET):
            return await self._fetch_orderbook(token_id, platform)

        opportunities = await self.arb_engine.scan(markets, fetch_orderbook)

        for opp in opportunities:
            arb_size = self.kelly.calculate_arb(
                opp.net_edge, opp.total_cost, self.bankroll,
            )

            if arb_size <= 0:
                continue

            can_trade, reason = self.risk_manager.can_trade(arb_size, self.bankroll)

            if not can_trade:
                log.debug("Risk blocked arb: %s (%s)", opp.market_title[:40], reason)
                continue

            legs = [
                {
                    "token_id": leg.token_id,
                    "side": leg.side,
                    "price": leg.price,
                    "size": max(1, int(arb_size / opp.total_cost)),
                    "platform": leg.platform,
                }
                for leg in opp.legs
            ]

            result = await self.executor.execute_arb_trade(legs)

            if result.success:
                await self.trade_logger.log_trade(
                    platform=opp.legs[0].platform.value if opp.legs else "multi",
                    strategy="sum_to_one",
                    mode=opp.arb_type,
                    market_id=opp.legs[0].market_id if opp.legs else "",
                    market_title=opp.market_title,
                    token_id=opp.legs[0].token_id if opp.legs else "",
                    side="BUY_ALL",
                    entry_price=opp.total_cost,
                    size_usd=arb_size,
                    quantity=len(opp.legs),
                    edge=opp.net_edge,
                )

                self.risk_manager.record_trade(arb_size, opp.legs[0].market_id if opp.legs else "")

                await self.telegram.alert_arb(
                    market_title=opp.market_title,
                    arb_type=opp.arb_type,
                    num_legs=len(opp.legs),
                    total_cost=opp.total_cost,
                    net_edge=opp.net_edge,
                    estimated_profit=opp.estimated_profit,
                    is_dry_run=is_dry_run,
                )

    async def _record_trade(self, result, opp, size_usd):
        """Record a successful weather trade."""
        is_dry_run = self.config.get("mode", "dry_run") != "live"

        await self.trade_logger.log_trade(
            platform=opp.market.platform.value,
            strategy="weather",
            mode=opp.mode,
            market_id=opp.market.market_id,
            market_title=opp.market.title,
            token_id=opp.token_id,
            side=opp.side,
            entry_price=opp.market_price,
            size_usd=size_usd,
            quantity=size_usd / opp.market_price if opp.market_price > 0 else 0,
            model_prob=opp.model_prob,
            edge=opp.edge,
            city=opp.market.city,
            bucket=f"{opp.bucket[0]}-{opp.bucket[1]}" if opp.bucket != (0, 0) else "",
            sources_used=opp.sources_used,
            confidence=opp.confidence,
        )

        self.risk_manager.record_trade(
            size_usd, opp.market.market_id, opp.market.city
        )

        self.position_manager.add_position(
            token_id=opp.token_id,
            market_id=opp.market.market_id,
            market_title=opp.market.title,
            side=opp.side,
            size=size_usd / opp.market_price if opp.market_price > 0 else 0,
            entry_price=opp.market_price,
            platform=opp.market.platform,
            strategy="weather",
            model_prob=opp.model_prob,
            edge=opp.edge,
            city=opp.market.city,
        )

        await self.telegram.alert_trade(
            strategy="weather",
            side=opp.side,
            market_title=opp.market.title,
            price=opp.market_price,
            size=size_usd,
            edge=opp.edge,
            mode=opp.mode,
            model_prob=opp.model_prob,
            platform=opp.market.platform.value,
            is_dry_run=is_dry_run,
        )

    async def _manage_positions(self):
        """Check and manage open positions. Avoids double PnL accounting."""
        if not self.position_manager:
            return

        # check_exits returns only signals NOT auto-closed
        exit_signals = await self.position_manager.check_exits()

        for signal in exit_signals:
            if signal.get("auto_closed"):
                # Already handled by position_manager auto-exit - skip
                continue

            pos = signal["position"]
            logging.getLogger(__name__).info(
                "Exit signal: %s - %s (price=$%.2f)",
                pos.market_title[:40], signal["reason"], signal["current_price"],
            )

            if signal["action"] == "sell":
                pnl = pos.unrealized_pnl
                self.risk_manager.record_pnl(
                    pnl, pos.market_id, pos.cost_basis, pos.city
                )
                await self.trade_logger.close_trade(
                    token_id=pos.token_id,
                    exit_price=pos.current_price,
                    pnl=pnl,
                )

    async def _check_daily_summary(self):
        """Send daily summary at configured time."""
        config = load_config()
        tg_cfg = config.get("telegram", {})
        if not tg_cfg.get("enabled"):
            return

        now = datetime.now(timezone.utc)
        summary_hour_aest = tg_cfg.get("daily_summary_hour", 8)
        summary_hour_utc = (summary_hour_aest - 10) % 24

        today_str = now.strftime("%Y-%m-%d")

        if now.hour == summary_hour_utc and self._last_summary_date != today_str:
            self._last_summary_date = today_str
            daily_stats = await self.trade_logger.get_daily_stats()
            pos_summary = self.position_manager.get_summary() if self.position_manager else {}
            risk_status = self.risk_manager.get_status(self.bankroll)

            await self.telegram.send_daily_summary(
                self.bankroll,
                risk_status["daily_pnl"],
                daily_stats,
                pos_summary,
                risk_status,
            )

            await self.trade_logger.save_daily_summary(
                today_str, self.bankroll, self.bankroll + risk_status["daily_pnl"]
            )

    async def shutdown(self):
        """Graceful shutdown."""
        log = logging.getLogger(__name__)
        log.info("Shutting down...")
        self.running = False

        await self._stop_telegram_polling()
        await self.telegram.send("<b>Bot Shutting Down</b>")

        if self.poly_client:
            await self.poly_client.close()
        if self.kalshi_client:
            await self.kalshi_client.close()
        await self.aggregator.close()
        await self.trade_logger.close()
        await self.telegram.close()

        log.info("Shutdown complete.")


async def main():
    """Entry point."""
    config = load_config()
    setup_logging(config.get("log_level", "INFO"))

    bot = ArbitrageBot()

    loop = asyncio.get_event_loop()

    def signal_handler():
        asyncio.ensure_future(bot.shutdown())

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, signal_handler)

    try:
        await bot.initialize()
        await bot.run()
    except KeyboardInterrupt:
        pass
    finally:
        await bot.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
