"""Feature-grid shape helpers for exact canonical inputs."""

from __future__ import annotations

from collections.abc import Sequence


def c4_hw_for_input(input_hw: Sequence[int]) -> tuple[int, int]:
    if len(input_hw) != 2:
        raise ValueError("input_hw must be [H,W]")
    height, width = (int(value) for value in input_hw)
    if height <= 0 or width <= 0:
        raise ValueError("input_hw must be positive")
    return ((height + 15) // 16, (width + 15) // 16)


def require_c4_alignment(
    cached_hw: Sequence[int], live_hw: Sequence[int], *, label: str = "sample"
) -> None:
    cached = tuple(int(value) for value in cached_hw)
    live = tuple(int(value) for value in live_hw)
    if len(cached) != 2 or len(live) != 2 or cached != live:
        raise ValueError(
            f"cached/live C4 shape mismatch for {label}: cached={cached}, live={live}"
        )


__all__ = ["c4_hw_for_input", "require_c4_alignment"]
