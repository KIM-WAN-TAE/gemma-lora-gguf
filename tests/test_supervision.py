import unittest
from supervision import completion_labels, has_target


class SupervisionTests(unittest.TestCase):
    def test_prompt_is_ignored(self):
        ids = [2, 3, 4, 5]
        self.assertEqual(completion_labels(ids, [2, 3]), [-100, -100, 4, 5])
        self.assertEqual(ids, [2, 3, 4, 5])
        self.assertTrue(has_target({"labels": [-100, 0]}))

    def test_truncated_response_is_filtered(self):
        self.assertFalse(has_target({"labels": completion_labels([1, 2], [1, 2])}))

    def test_wrong_template(self):
        with self.assertRaises(ValueError):
            completion_labels([1, 2], [1, 4])
