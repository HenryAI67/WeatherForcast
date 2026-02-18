"""SQLite trade logging and analytics."""

from __future__ import annotations

import csv
import io
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import aiosqlite

from config_loader import load_config

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    platform TEXT NOT NULL,
    strategy TEXT NOT NULL,
    mode TEXT DEFAULT '',
    market_id TEXT NOT NULL,
    market_title TEXT NOT NULL,
    token_id TEXT NOT NULL,
    side TEXT NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL DEFAULT NULL,
    size_usd REAL NOT NULL,
    quantity REAL NOT NULL,
    model_prob REAL DEFAULT NULL,
    edge REAL DEFAULT NULL,
    pnl REAL DEFAULT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    city TEXT DEFAULT '',
    bucket TEXT DEFAULT '',
    sources_used INTEGER DEFAULT 0,
    confidence REAL DEFAULT 1.0,
    created_at TEXT NOT NULL,
    closed_at TEXT DEFAULT NULL
);

CREATE TABLE IF NOT EXISTS daily_summary (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL UNIQUE,
    starting_bankroll REAL,
    ending_bankroll REAL,
    total_pnl REAL,
    weather_pnl REAL,
    arb_pnl REAL,
    total_trades INTEGER,
    weather_trades INTEGER,
    arb_trades INTEGER,
    win_rate REAL,
    weather_win_rate REAL,
    avg_edge REAL,
    max_drawdown REAL,
    killswitch_triggered INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS market_cache (
    market_id TEXT PRIMARY KEY,
    title TEXT,
    platform TEXT,
    data TEXT,
    updated_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status);
CREATE INDEX IF NOT EXISTS idx_trades_strategy ON trades(strategy);
CREATE INDEX IF NOT EXISTS idx_trades_timestamp ON trades(timestamp);
"""


class TradeLogger:
    """SQLite-based trade logger with analytics."""

    def __init__(self):
        config = load_config()
        self.db_path = config.get("db_path", "trades.db")
        self._db: Optional[aiosqlite.Connection] = None

    async def initialize(self):
        """Create database and tables."""
        self._db = await aiosqlite.connect(self.db_path)
        await self._db.executescript(SCHEMA)
        await self._db.commit()
        logger.info("Trade database initialized at %s", self.db_path)

    async def log_trade(
        self,
        platform: str,
        strategy: str,
        mode: str,
        market_id: str,
        market_title: str,
        token_id: str,
        side: str,
        entry_price: float,
        size_usd: float,
        quantity: float,
        model_prob: float = 0.0,
        edge: float = 0.0,
        city: str = "",
        bucket: str = "",
        sources_used: int = 0,
        confidence: float = 1.0,
    ) -> int:
        """Log a new trade. Returns trade ID."""
        now = datetime.now(timezone.utc).isoformat()
        cursor = await self._db.execute(
            """INSERT INTO trades
            (timestamp, platform, strategy, mode, market_id, market_title,
             token_id, side, entry_price, size_usd, quantity, model_prob,
             edge, status, city, bucket, sources_used, confidence, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?, ?)""",
            (now, platform, strategy, mode, market_id, market_title,
             token_id, side, entry_price, size_usd, quantity, model_prob,
             edge, city, bucket, sources_used, confidence, now),
        )
        await self._db.commit()
        return cursor.lastrowid

    async def close_trade(
        self,
        trade_id: int = 0,
        token_id: str = "",
        exit_price: float = 0.0,
        pnl: float = 0.0,
        status: str = "closed",
    ):
        """Close a trade with exit price and PnL."""
        now = datetime.now(timezone.utc).isoformat()
        if trade_id:
            await self._db.execute(
                "UPDATE trades SET exit_price=?, pnl=?, status=?, closed_at=? WHERE id=?",
                (exit_price, pnl, status, now, trade_id),
            )
        elif token_id:
            await self._db.execute(
                "UPDATE trades SET exit_price=?, pnl=?, status=?, closed_at=? WHERE token_id=? AND status='open'",
                (exit_price, pnl, status, now, token_id),
            )
        await self._db.commit()

    async def get_open_trades(self) -> list[dict]:
        """Get all open trades."""
        cursor = await self._db.execute(
            "SELECT * FROM trades WHERE status='open' ORDER BY timestamp DESC"
        )
        columns = [d[0] for d in cursor.description]
        rows = await cursor.fetchall()
        return [dict(zip(columns, row)) for row in rows]

    async def get_recent_trades(self, limit: int = 20) -> list[dict]:
        """Get most recent trades."""
        cursor = await self._db.execute(
            "SELECT * FROM trades ORDER BY timestamp DESC LIMIT ?", (limit,)
        )
        columns = [d[0] for d in cursor.description]
        rows = await cursor.fetchall()
        return [dict(zip(columns, row)) for row in rows]

    async def get_daily_stats(self, date: str = "") -> dict:
        """Get stats for a specific day (or today)."""
        if not date:
            date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        cursor = await self._db.execute(
            """SELECT
                COUNT(*) as total_trades,
                SUM(CASE WHEN strategy='weather' THEN 1 ELSE 0 END) as weather_trades,
                SUM(CASE WHEN strategy='sum_to_one' THEN 1 ELSE 0 END) as arb_trades,
                COALESCE(SUM(pnl), 0) as total_pnl,
                COALESCE(SUM(CASE WHEN strategy='weather' THEN pnl ELSE 0 END), 0) as weather_pnl,
                COALESCE(SUM(CASE WHEN strategy='sum_to_one' THEN pnl ELSE 0 END), 0) as arb_pnl,
                COALESCE(AVG(edge), 0) as avg_edge,
                SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END) as losses,
                SUM(CASE WHEN status='open' THEN 1 ELSE 0 END) as open_count
            FROM trades
            WHERE timestamp LIKE ?""",
            (f"{date}%",),
        )
        row = await cursor.fetchone()
        if not row:
            return {}

        total = row[0] or 0
        wins = row[7] or 0
        closed = wins + (row[8] or 0)

        return {
            "date": date,
            "total_trades": total,
            "weather_trades": row[1] or 0,
            "arb_trades": row[2] or 0,
            "total_pnl": round(row[3], 2),
            "weather_pnl": round(row[4], 2),
            "arb_pnl": round(row[5], 2),
            "avg_edge": round(row[6], 4),
            "win_rate": round(wins / closed * 100, 1) if closed > 0 else 0,
            "wins": wins,
            "losses": row[8] or 0,
            "open": row[9] or 0,
        }

    async def get_all_time_stats(self) -> dict:
        """Get all-time performance stats."""
        cursor = await self._db.execute(
            """SELECT
                COUNT(*) as total_trades,
                COALESCE(SUM(pnl), 0) as total_pnl,
                COALESCE(AVG(edge), 0) as avg_edge,
                SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                SUM(CASE WHEN pnl <= 0 AND status='closed' THEN 1 ELSE 0 END) as losses,
                MIN(timestamp) as first_trade,
                MAX(pnl) as best_trade,
                MIN(pnl) as worst_trade,
                COALESCE(SUM(size_usd), 0) as total_volume
            FROM trades"""
        )
        row = await cursor.fetchone()
        if not row:
            return {}

        closed = (row[3] or 0) + (row[4] or 0)
        return {
            "total_trades": row[0] or 0,
            "total_pnl": round(row[1], 2),
            "avg_edge": round(row[2], 4),
            "win_rate": round((row[3] or 0) / closed * 100, 1) if closed > 0 else 0,
            "wins": row[3] or 0,
            "losses": row[4] or 0,
            "first_trade": row[5],
            "best_trade": round(row[6] or 0, 2),
            "worst_trade": round(row[7] or 0, 2),
            "total_volume": round(row[8], 2),
        }

    async def export_csv(self) -> str:
        """Export all trades to CSV string."""
        cursor = await self._db.execute("SELECT * FROM trades ORDER BY timestamp")
        columns = [d[0] for d in cursor.description]
        rows = await cursor.fetchall()

        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(columns)
        writer.writerows(rows)
        return output.getvalue()

    async def save_daily_summary(self, date: str, bankroll_start: float, bankroll_end: float):
        """Save end-of-day summary."""
        stats = await self.get_daily_stats(date)
        await self._db.execute(
            """INSERT OR REPLACE INTO daily_summary
            (date, starting_bankroll, ending_bankroll, total_pnl, weather_pnl, arb_pnl,
             total_trades, weather_trades, arb_trades, win_rate, avg_edge)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (date, bankroll_start, bankroll_end,
             stats.get("total_pnl", 0), stats.get("weather_pnl", 0), stats.get("arb_pnl", 0),
             stats.get("total_trades", 0), stats.get("weather_trades", 0), stats.get("arb_trades", 0),
             stats.get("win_rate", 0), stats.get("avg_edge", 0)),
        )
        await self._db.commit()

    async def close(self):
        if self._db:
            await self._db.close()
