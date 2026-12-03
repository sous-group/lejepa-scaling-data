"""Deterministic epoch-varying BVD row selection at one clip per 10 seconds.

Storage rows are routing units, not permanently selected training samples.  A
source keeps the original ``ceil(frames / 80)`` sample budget, while its chosen
physical rows rotate by epoch.  Repeated row positions are intentional when a
single 8--12 second row must provide more than one logical training clip.
"""
from __future__ import annotations

from collections.abc import Sequence


INTERVAL_FRAMES = 80
DEFAULT_CONTEXT_FRAMES = 16


def clips_per_source(total_frames: int, *, interval_frames: int = INTERVAL_FRAMES) -> int:
    """Return the one-per-interval budget, with at least one logical clip."""

    total_frames = int(total_frames)
    interval_frames = int(interval_frames)
    if total_frames < 1 or interval_frames < 1:
        raise ValueError("total_frames and interval_frames must be positive")
    return max(1, (total_frames + interval_frames - 1) // interval_frames)


def epoch_row_positions(
    row_lengths: Sequence[int],
    *,
    source_selection_index: int,
    epoch: int,
    context_frames: int = DEFAULT_CONTEXT_FRAMES,
    interval_frames: int = INTERVAL_FRAMES,
) -> list[int]:
    """Map stable logical slots to eligible physical rows for one epoch.

    The returned values index ``row_lengths``.  Midpoint quantiles spread slots
    across the eligible rows, and an epoch/source-dependent cyclic offset keeps
    the selection from freezing.  Across ``len(eligible_rows)`` consecutive
    epochs every eligible row is selected at least once, without changing the
    source's logical-clip budget.
    """

    if int(epoch) < 0 or int(source_selection_index) < 0:
        raise ValueError("epoch and source_selection_index must be non-negative")
    context_frames = int(context_frames)
    if context_frames < 1:
        raise ValueError("context_frames must be positive")
    lengths = [int(length) for length in row_lengths]
    if not lengths or any(length < 1 for length in lengths):
        raise ValueError("row_lengths must contain positive frame counts")
    eligible = [index for index, length in enumerate(lengths) if length >= context_frames]
    if not eligible:
        return []
    desired = clips_per_source(sum(lengths), interval_frames=interval_frames)
    count = len(eligible)
    phase = (int(source_selection_index) + int(epoch)) % count
    midpoint_positions = [
        ((2 * slot + 1) * count) // (2 * desired) for slot in range(desired)
    ]
    return [eligible[(position + phase) % count] for position in midpoint_positions]
