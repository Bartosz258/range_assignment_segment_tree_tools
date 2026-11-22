"""Range-assignment lazy segment tree with sum, min, and max aggregates.

Each update assigns a constant ``c`` to every position in a range.  The
assignment is stored lazily at the highest node that fully covers the range so
that updates cost O(log n) instead of O(n).  Children are only materialised
when a later query or partial update needs to descend into them.
"""

from __future__ import annotations

from typing import List, Optional


class RangeAssignmentSegmentTree:
    """Segment tree over a fixed-size array supporting range assignment.

    The tree is built from an initial list of numbers.  It supports:

    * ``assign(left, right, value)`` -- set every index in ``[left, right)`` to
      ``value``.
    * ``query_sum(left, right)`` -- sum of the range.
    * ``query_min(left, right)`` -- minimum of the range.
    * ``query_max(left, right)`` -- maximum of the range.

    All ranges are half-open: ``left`` is inclusive and ``right`` is exclusive.
    """

    __slots__ = ("_n", "_sum", "_min", "_max", "_lazy")

    def __init__(self, values: List[float]) -> None:
        """Build a tree over ``values``.

        The input is copied so that later mutation of the caller's list does not
        silently corrupt the tree.
        """
        n = len(values)
        if n == 0:
            raise ValueError("values must not be empty")

        self._n = n
        size = 4 * n
        self._sum: List[float] = [0.0] * size
        self._min: List[float] = [0.0] * size
        self._max: List[float] = [0.0] * size
        # ``None`` means no pending assignment; a float means every leaf under
        # this node should be that value and the aggregate fields already
        # reflect it.
        self._lazy: List[Optional[float]] = [None] * size

        self._build(1, 0, n - 1, values)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build(self, node: int, lo: int, hi: int, values: List[float]) -> None:
        if lo == hi:
            v = values[lo]
            self._sum[node] = v
            self._min[node] = v
            self._max[node] = v
            return

        mid = (lo + hi) // 2
        self._build(2 * node, lo, mid, values)
        self._build(2 * node + 1, mid + 1, hi, values)
        self._pull(node)

    # ------------------------------------------------------------------
    # Aggregate maintenance
    # ------------------------------------------------------------------

    def _pull(self, node: int) -> None:
        left = 2 * node
        right = left + 1
        self._sum[node] = self._sum[left] + self._sum[right]
        self._min[node] = self._min[left] if self._min[left] <= self._min[right] else self._min[right]
        self._max[node] = self._max[left] if self._max[left] >= self._max[right] else self._max[right]

    def _apply(self, node: int, lo: int, hi: int, value: float) -> None:
        """Record an assignment for the whole segment and update aggregates.

        The aggregate values can be computed directly from the length of the
        segment, so no descent is required here.
        """
        length = hi - lo + 1
        self._sum[node] = value * length
        self._min[node] = value
        self._max[node] = value
        self._lazy[node] = value

    def _push(self, node: int, lo: int, hi: int) -> None:
        """Propagate a pending assignment to both children.

        Called only when a partial update or query needs to descend, which is
        why the cost is amortised over the operations that actually touch the
        children.
        """
        pending = self._lazy[node]
        if pending is None or lo == hi:
            return

        mid = (lo + hi) // 2
        self._apply(2 * node, lo, mid, pending)
        self._apply(2 * node + 1, mid + 1, hi, pending)
        self._lazy[node] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assign(self, left: int, right: int, value: float) -> None:
        """Assign ``value`` to every index in ``[left, right)``."""
        self._check_range(left, right)
        self._assign(1, 0, self._n - 1, left, right - 1, value)

    def query_sum(self, left: int, right: int) -> float:
        """Return the sum of the values in ``[left, right)``."""
        self._check_range(left, right)
        return self._query_sum(1, 0, self._n - 1, left, right - 1)

    def query_min(self, left: int, right: int) -> float:
        """Return the minimum value in ``[left, right)``."""
        self._check_range(left, right)
        return self._query_min(1, 0, self._n - 1, left, right - 1)

    def query_max(self, left: int, right: int) -> float:
        """Return the maximum value in ``[left, right)``."""
        self._check_range(left, right)
        return self._query_max(1, 0, self._n - 1, left, right - 1)

    # ------------------------------------------------------------------
    # Internal recursion
    # ------------------------------------------------------------------

    def _assign(self, node: int, lo: int, hi: int, ql: int, qr: int, value: float) -> None:
        if ql <= lo and hi <= qr:
            self._apply(node, lo, hi, value)
            return

        self._push(node, lo, hi)
        mid = (lo + hi) // 2
        if ql <= mid:
            self._assign(2 * node, lo, mid, ql, qr, value)
        if qr > mid:
            self._assign(2 * node + 1, mid + 1, hi, ql, qr, value)
        self._pull(node)

    def _query_sum(self, node: int, lo: int, hi: int, ql: int, qr: int) -> float:
        if ql <= lo and hi <= qr:
            return self._sum[node]

        self._push(node, lo, hi)
        mid = (lo + hi) // 2
        total = 0.0
        if ql <= mid:
            total += self._query_sum(2 * node, lo, mid, ql, qr)
        if qr > mid:
            total += self._query_sum(2 * node + 1, mid + 1, hi, ql, qr)
        return total

    def _query_min(self, node: int, lo: int, hi: int, ql: int, qr: int) -> float:
        if ql <= lo and hi <= qr:
            return self._min[node]

        self._push(node, lo, hi)
        mid = (lo + hi) // 2
        result: Optional[float] = None
        if ql <= mid:
            result = self._query_min(2 * node, lo, mid, ql, qr)
        if qr > mid:
            candidate = self._query_min(2 * node + 1, mid + 1, hi, ql, qr)
            if result is None or candidate < result:
                result = candidate
        assert result is not None
        return result

    def _query_max(self, node: int, lo: int, hi: int, ql: int, qr: int) -> float:
        if ql <= lo and hi <= qr:
            return self._max[node]

        self._push(node, lo, hi)
        mid = (lo + hi) // 2
        result: Optional[float] = None
        if ql <= mid:
            result = self._query_max(2 * node, lo, mid, ql, qr)
        if qr > mid:
            candidate = self._query_max(2 * node + 1, mid + 1, hi, ql, qr)
            if result is None or candidate > result:
                result = candidate
        assert result is not None
        return result

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _check_range(self, left: int, right: int) -> None:
        if left < 0 or right > self._n or left >= right:
            raise IndexError(
                f"invalid half-open range [{left}, {right}) for size {self._n}"
            )
