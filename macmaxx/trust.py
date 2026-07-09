from __future__ import annotations

from typing import Literal

type Trust = Literal[
    "banked",
    "projected",
    "foreign-unverified",
    "reference",
    "user-supplied",
    "suspect",
]
