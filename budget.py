"""Spending guard. The bot may only spend a capped, sponsored OpenRouter key.

Every check fails closed: if we cannot prove there is capped credit left, we stop.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import requests

KEY_URL = "https://openrouter.ai/api/v1/key"


class BudgetStop(Exception):
    """Raised when the bot must not spend any more money."""


@dataclass(frozen=True)
class KeyStatus:
    limit: float
    remaining: float
    used_today: float


def fetch_key_status(api_key: str) -> KeyStatus:
    try:
        response = requests.get(
            KEY_URL, headers={"Authorization": f"Bearer {api_key}"}, timeout=30
        )
        response.raise_for_status()
        data = response.json()["data"]
    except Exception as e:
        # Only the error type is reported, so the key can never reach the log.
        raise BudgetStop(
            f"Could not read the OpenRouter key's balance ({type(e).__name__})."
        ) from None

    if data.get("limit") is None or data.get("limit_remaining") is None:
        raise BudgetStop(
            "This OpenRouter key has no credit limit, so it could charge a real "
            "account. Use the sponsored key from Metaculus."
        )
    return KeyStatus(
        limit=float(data["limit"]),
        remaining=float(data["limit_remaining"]),
        used_today=float(data.get("usage_daily") or 0),
    )


@dataclass(frozen=True)
class Budget:
    max_per_question: float = 1.50
    max_per_day: float = 10.0
    reserve: float = 1.0

    @classmethod
    def from_env(cls) -> Budget:
        return cls(
            max_per_question=_env_float("MAX_USD_PER_QUESTION", cls.max_per_question),
            max_per_day=_env_float("MAX_USD_PER_DAY", cls.max_per_day),
            reserve=_env_float("RESERVE_USD", cls.reserve),
        )

    def allowance_for_next_question(self, status: KeyStatus) -> float:
        """Dollars the next question may use. Raises BudgetStop if there are none."""
        left_on_key = status.remaining - self.reserve
        if left_on_key <= 0:
            raise BudgetStop(f"Sponsored credit is used up (${status.remaining:.2f} left).")
        left_today = self.max_per_day - status.used_today
        if left_today <= 0:
            raise BudgetStop(f"Daily cap reached (${status.used_today:.2f} used today).")
        return min(self.max_per_question, left_on_key, left_today)


def _env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    value = float(raw)
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return value
