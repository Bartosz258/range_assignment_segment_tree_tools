# range_assignment_segment_tree_tools

A lazy segment tree that supports assigning a constant to every value in a
half-open range while maintaining sum, min, and max aggregates.

```python
from range_assignment_segment_tree_tools import RangeAssignmentSegmentTree

tree = RangeAssignmentSegmentTree([3.0, 1.0, 4.0, 1.0, 5.0])
tree.assign(1, 4, 2.0)

assert tree.query_sum(0, 5) == 14.0
assert tree.query_min(0, 5) == 2.0
assert tree.query_max(0, 5) == 5.0
assert tree.query_sum(1, 4) == 6.0
```

The exported name is `RangeAssignmentSegmentTree`. It is constructed from a
non-empty list of floats, and its methods are `assign`, `query_sum`,
`query_min`, and `query_max`. All ranges are half-open `[left, right)` and
out-of-bounds or empty ranges raise `IndexError`. Constructing the tree with an
empty list raises `ValueError`.

## Why this exists

A plain segment tree handles point updates and range queries in O(log n), but
assigning a constant to a whole range would still require touching every leaf.
This tree stores a pending assignment at the highest node that fully covers the
updated range and only pushes that assignment into its children when a later
operation actually needs to descend. The trade-off is memory and bookkeeping:
every node carries an extra lazy slot, and queries must call `_push` before
descending, but range assignments become O(log n) instead of O(n).

## The awkward edge

The tree validates ranges eagerly. A query or assignment with `left >= right`,
`left < 0`, or `right > n` raises `IndexError` immediately rather than
returning an identity value. This keeps the contract unambiguous: there is no
silent empty-range result, and callers must handle invalid arguments at the call
site.

## Performance

The window keeps a bounded buffer, so `push` is constant time and memory does not
grow with the length of the stream. `peak` and `trough` are linear in the window
size, which is the trade that keeps `push` cheap.

