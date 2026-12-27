"""SQLite persistence layer for group emotion and member affinity."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path


def clamp(value: float, low: float, high: float) -> float:
    """Clamp a numeric value to [low, high]."""
    return max(low, min(high, value))


@dataclass(slots=True)
class MemberAffinityRecord:
    """Affinity state for one member in a specific group."""

    platform: str
    group_id: str
    user_id: str
    affinity: float = 0.0
    last_interact_at: float = 0.0
    cooldown_until: float = 0.0


@dataclass(slots=True)
class GroupEmotionRecord:
    """2D Valence-Arousal emotion state for one group."""

    platform: str
    group_id: str
    valence: float = 0.0
    arousal: float = 0.0
    label: str = "平静"
    updated_at: float = 0.0


class EmotionStorage:
    """Concurrency-safe SQLite store for member affinity and group emotion."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread_lock = threading.RLock()
        self._async_lock = asyncio.Lock()
        self._conn = sqlite3.connect(
            str(self._db_path),
            timeout=10.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._thread_lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA busy_timeout=10000;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS member_affinity (
                    platform TEXT NOT NULL,
                    group_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    affinity REAL NOT NULL DEFAULT 0.0,
                    last_interact_at REAL NOT NULL DEFAULT 0.0,
                    cooldown_until REAL NOT NULL DEFAULT 0.0,
                    PRIMARY KEY (platform, group_id, user_id)
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS group_emotion (
                    platform TEXT NOT NULL,
                    group_id TEXT NOT NULL,
                    valence REAL NOT NULL DEFAULT 0.0,
                    arousal REAL NOT NULL DEFAULT 0.0,
                    label TEXT NOT NULL DEFAULT '平静',
                    updated_at REAL NOT NULL DEFAULT 0.0,
                    PRIMARY KEY (platform, group_id)
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._thread_lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Synchronous helpers (protected by _thread_lock)
    # ------------------------------------------------------------------

    def get_member_affinity_sync(
        self, platform: str, group_id: str, user_id: str
    ) -> MemberAffinityRecord:
        with self._thread_lock:
            row = self._conn.execute(
                """
                SELECT platform, group_id, user_id, affinity, last_interact_at, cooldown_until
                FROM member_affinity
                WHERE platform = ? AND group_id = ? AND user_id = ?
                """,
                (platform, group_id, user_id),
            ).fetchone()
            if row is None:
                return MemberAffinityRecord(
                    platform=platform,
                    group_id=group_id,
                    user_id=user_id,
                )
            return MemberAffinityRecord(
                platform=row["platform"],
                group_id=row["group_id"],
                user_id=row["user_id"],
                affinity=float(row["affinity"]),
                last_interact_at=float(row["last_interact_at"]),
                cooldown_until=float(row["cooldown_until"]),
            )

    def upsert_member_affinity_sync(self, record: MemberAffinityRecord) -> None:
        with self._thread_lock:
            self._conn.execute(
                """
                INSERT INTO member_affinity (
                    platform, group_id, user_id, affinity, last_interact_at, cooldown_until
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(platform, group_id, user_id) DO UPDATE SET
                    affinity = excluded.affinity,
                    last_interact_at = excluded.last_interact_at,
                    cooldown_until = excluded.cooldown_until
                """,
                (
                    record.platform,
                    record.group_id,
                    record.user_id,
                    clamp(record.affinity, -100.0, 100.0),
                    record.last_interact_at,
                    record.cooldown_until,
                ),
            )
            self._conn.commit()

    def reset_member_affinity_sync(
        self, platform: str, group_id: str, user_id: str | None = None
    ) -> int:
        """Reset one member or all members in a group. Returns affected rows."""
        with self._thread_lock:
            if user_id is None:
                cur = self._conn.execute(
                    "DELETE FROM member_affinity WHERE platform = ? AND group_id = ?",
                    (platform, group_id),
                )
            else:
                cur = self._conn.execute(
                    """
                    DELETE FROM member_affinity
                    WHERE platform = ? AND group_id = ? AND user_id = ?
                    """,
                    (platform, group_id, user_id),
                )
            self._conn.commit()
            return int(cur.rowcount or 0)

    def get_group_emotion_sync(
        self, platform: str, group_id: str, now: float | None = None
    ) -> GroupEmotionRecord:
        ts = time.time() if now is None else now
        with self._thread_lock:
            row = self._conn.execute(
                """
                SELECT platform, group_id, valence, arousal, label, updated_at
                FROM group_emotion
                WHERE platform = ? AND group_id = ?
                """,
                (platform, group_id),
            ).fetchone()
            if row is None:
                return GroupEmotionRecord(
                    platform=platform,
                    group_id=group_id,
                    valence=0.0,
                    arousal=0.0,
                    label="平静",
                    updated_at=ts,
                )
            return GroupEmotionRecord(
                platform=row["platform"],
                group_id=row["group_id"],
                valence=float(row["valence"]),
                arousal=float(row["arousal"]),
                label=str(row["label"] or "平静"),
                updated_at=float(row["updated_at"]),
            )

    def upsert_group_emotion_sync(self, record: GroupEmotionRecord) -> None:
        with self._thread_lock:
            self._conn.execute(
                """
                INSERT INTO group_emotion (
                    platform, group_id, valence, arousal, label, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(platform, group_id) DO UPDATE SET
                    valence = excluded.valence,
                    arousal = excluded.arousal,
                    label = excluded.label,
                    updated_at = excluded.updated_at
                """,
                (
                    record.platform,
                    record.group_id,
                    clamp(record.valence, -100.0, 100.0),
                    clamp(record.arousal, -100.0, 100.0),
                    record.label,
                    record.updated_at,
                ),
            )
            self._conn.commit()

    def reset_group_emotion_sync(
        self, platform: str, group_id: str, now: float | None = None
    ) -> GroupEmotionRecord:
        ts = time.time() if now is None else now
        record = GroupEmotionRecord(
            platform=platform,
            group_id=group_id,
            valence=0.0,
            arousal=0.0,
            label="平静",
            updated_at=ts,
        )
        self.upsert_group_emotion_sync(record)
        return record

    # ------------------------------------------------------------------
    # Async wrappers serialized by _async_lock for safe read-modify-write
    # ------------------------------------------------------------------

    @property
    def lock(self) -> asyncio.Lock:
        """Async lock for atomic read-decay-modify-write transactions."""
        return self._async_lock

    async def get_member_affinity(
        self, platform: str, group_id: str, user_id: str
    ) -> MemberAffinityRecord:
        async with self._async_lock:
            return self.get_member_affinity_sync(platform, group_id, user_id)

    async def upsert_member_affinity(self, record: MemberAffinityRecord) -> None:
        async with self._async_lock:
            self.upsert_member_affinity_sync(record)

    async def reset_member_affinity(
        self, platform: str, group_id: str, user_id: str | None = None
    ) -> int:
        async with self._async_lock:
            return self.reset_member_affinity_sync(platform, group_id, user_id)

    async def get_group_emotion(
        self, platform: str, group_id: str, now: float | None = None
    ) -> GroupEmotionRecord:
        async with self._async_lock:
            return self.get_group_emotion_sync(platform, group_id, now=now)

    async def upsert_group_emotion(self, record: GroupEmotionRecord) -> None:
        async with self._async_lock:
            self.upsert_group_emotion_sync(record)

    async def reset_group_emotion(
        self, platform: str, group_id: str, now: float | None = None
    ) -> GroupEmotionRecord:
        async with self._async_lock:
            return self.reset_group_emotion_sync(platform, group_id, now=now)
