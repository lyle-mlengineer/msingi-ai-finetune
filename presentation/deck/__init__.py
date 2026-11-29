"""Sauti Sheng deck content package."""

from .core import DECK, PALETTE, CALLOUT_ACCENT, CALLOUT_LABEL, INK_2, INK_3, build_parts

__all__ = ["DECK", "PALETTE", "CALLOUT_ACCENT", "CALLOUT_LABEL", "INK_2", "INK_3", "build_parts", "PARTS"]

PARTS = build_parts()
