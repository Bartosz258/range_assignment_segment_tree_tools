import unittest

from range_assignment_segment_tree_tools import RangeAssignmentSegmentTree


class RangeAssignmentSegmentTreeTests(unittest.TestCase):
    def test_build_and_single_element_queries(self) -> None:
        tree = RangeAssignmentSegmentTree([3.0, 1.0, 4.0, 1.0, 5.0])
        self.assertEqual(tree.query_sum(0, 1), 3.0)
        self.assertEqual(tree.query_min(0, 1), 3.0)
        self.assertEqual(tree.query_max(0, 1), 3.0)
        self.assertEqual(tree.query_sum(4, 5), 5.0)
        self.assertEqual(tree.query_min(4, 5), 5.0)
        self.assertEqual(tree.query_max(4, 5), 5.0)

    def test_full_range_aggregates(self) -> None:
        tree = RangeAssignmentSegmentTree([2.0, -1.0, 7.0, 0.0])
        self.assertEqual(tree.query_sum(0, 4), 8.0)
        self.assertEqual(tree.query_min(0, 4), -1.0)
        self.assertEqual(tree.query_max(0, 4), 7.0)

    def test_assign_single_index(self) -> None:
        tree = RangeAssignmentSegmentTree([1.0, 2.0, 3.0])
        tree.assign(1, 2, 10.0)
        self.assertEqual(tree.query_sum(0, 3), 14.0)
        self.assertEqual(tree.query_min(0, 3), 1.0)
        self.assertEqual(tree.query_max(0, 3), 10.0)
        self.assertEqual(tree.query_sum(1, 2), 10.0)

    def test_assign_full_range_overwrites_everything(self) -> None:
        tree = RangeAssignmentSegmentTree([5.0, 4.0, 3.0, 2.0, 1.0])
        tree.assign(0, 5, -2.0)
        self.assertEqual(tree.query_sum(0, 5), -10.0)
        self.assertEqual(tree.query_min(0, 5), -2.0)
        self.assertEqual(tree.query_max(0, 5), -2.0)
        self.assertEqual(tree.query_sum(2, 4), -4.0)

    def test_assign_partial_range_leaves_other_values_untouched(self) -> None:
        tree = RangeAssignmentSegmentTree([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        tree.assign(1, 4, 3.0)
        self.assertEqual(tree.query_sum(0, 6), 9.0)
        self.assertEqual(tree.query_sum(0, 1), 0.0)
        self.assertEqual(tree.query_sum(4, 6), 0.0)
        self.assertEqual(tree.query_min(1, 4), 3.0)
        self.assertEqual(tree.query_max(1, 4), 3.0)

    def test_overlapping_assignments_apply_in_order(self) -> None:
        tree = RangeAssignmentSegmentTree([0.0] * 8)
        tree.assign(0, 8, 1.0)
        tree.assign(2, 6, 2.0)
        tree.assign(4, 8, 3.0)
        self.assertEqual(tree.query_sum(0, 2), 2.0)
        self.assertEqual(tree.query_sum(2, 4), 4.0)
        self.assertEqual(tree.query_sum(4, 6), 6.0)
        self.assertEqual(tree.query_sum(6, 8), 6.0)
        self.assertEqual(tree.query_sum(0, 8), 18.0)
        self.assertEqual(tree.query_min(0, 8), 1.0)
        self.assertEqual(tree.query_max(0, 8), 3.0)

    def test_lazy_propagation_is_forced_by_partial_queries(self) -> None:
        tree = RangeAssignmentSegmentTree([9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0])
        tree.assign(0, 8, 4.0)
        # Query a sub-range first; this must push the root's lazy value down.
        self.assertEqual(tree.query_sum(3, 5), 8.0)
        # Then touch a sibling sub-range that was only correct via the parent.
        self.assertEqual(tree.query_min(0, 3), 4.0)
        self.assertEqual(tree.query_max(5, 8), 4.0)
        self.assertEqual(tree.query_sum(0, 8), 32.0)

    def test_mixed_negative_and_positive_values(self) -> None:
        tree = RangeAssignmentSegmentTree([-5.0, 10.0, -2.0, 0.0])
        tree.assign(1, 3, -7.0)
        self.assertEqual(tree.query_sum(0, 4), -19.0)
        self.assertEqual(tree.query_min(0, 4), -7.0)
        self.assertEqual(tree.query_max(0, 4), 0.0)

    def test_invalid_ranges_raise_index_error(self) -> None:
        tree = RangeAssignmentSegmentTree([1.0, 2.0, 3.0])
        with self.assertRaises(IndexError):
            tree.query_sum(0, 0)
        with self.assertRaises(IndexError):
            tree.query_min(2, 1)
        with self.assertRaises(IndexError):
            tree.query_max(-1, 2)
        with self.assertRaises(IndexError):
            tree.assign(0, 4, 1.0)

    def test_empty_initial_values_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RangeAssignmentSegmentTree([])

    def test_single_element_tree(self) -> None:
        tree = RangeAssignmentSegmentTree([42.0])
        self.assertEqual(tree.query_sum(0, 1), 42.0)
        tree.assign(0, 1, -1.0)
        self.assertEqual(tree.query_sum(0, 1), -1.0)
        self.assertEqual(tree.query_min(0, 1), -1.0)
        self.assertEqual(tree.query_max(0, 1), -1.0)

    def test_float_tolerance_for_repeated_assignments(self) -> None:
        tree = RangeAssignmentSegmentTree([0.0] * 10)
        for i in range(10):
            tree.assign(i, i + 1, i + 0.5)
        got = tree.query_sum(0, 10)
        want = sum(i + 0.5 for i in range(10))
        self.assertLess(abs(got - want), 1e-9)

    def test_assign_does_not_mutate_caller_list(self) -> None:
        values = [1.0, 2.0, 3.0]
        tree = RangeAssignmentSegmentTree(values)
        tree.assign(0, 3, 0.0)
        self.assertEqual(values, [1.0, 2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
