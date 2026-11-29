"""Small deterministic checks for timing, orientation and temporal augmentation."""

import unittest
from unittest.mock import patch

import numpy as np

from newton_preprocessing.alignment import FORCE, MS, STEPS, bracket, pair_frames
from newton_preprocessing.dataset import train_frames
from newton_preprocessing.geometry import pose9, rotation6d_to_matrix


class WindowContract(unittest.TestCase):
    def test_pairing_is_one_to_one_and_respects_cuts(self):
        self.assertEqual(
            pair_frames(([0, 30 * MS, 60 * MS], [17 * MS, 61 * MS]), []),
            [(0, 17 * MS), (60 * MS, 61 * MS)],
        )
        self.assertEqual(pair_frames(([9 * MS], [11 * MS]), [10 * MS]), [])

    def test_bracket_limits_and_exact_edge(self):
        self.assertTrue(bracket([0, 40 * MS], 20 * MS, 0, 50 * MS))
        self.assertFalse(bracket([0, 40 * MS + 1], 20 * MS, 0, 50 * MS))
        self.assertTrue(bracket([10, 20], 10, 10, 20))
        self.assertFalse(bracket([10, 20], 20, 10, 20))
        self.assertEqual((len(FORCE), FORCE[0], FORCE[-1]), (32, -516666667, 0))
        self.assertEqual((len(STEPS), STEPS[0], STEPS[-1]), (16, 0, 1500000000))

    def test_rotation_columns_preserve_turn_direction(self):
        rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        encoded = pose9(np.zeros(3), rot)[3:]
        np.testing.assert_equal(encoded, [0, 1, 0, -1, 0, 0])
        np.testing.assert_equal(rotation6d_to_matrix(encoded), rot)

    def test_each_wrist_shares_augmentation_across_time(self):
        pixels = np.arange(224 * 224 * 3, dtype=np.uint8).reshape(224, 224, 3)
        frames = np.tile(pixels, (2, 2, 1, 1, 1))
        with (
            patch("newton_preprocessing.dataset.random.randrange", side_effect=[0, 0, 10, 12]),
            patch("newton_preprocessing.dataset.random.uniform", return_value=1.0),
        ):
            augmented = train_frames(frames)
        np.testing.assert_equal(augmented[0], augmented[1])
        self.assertFalse(np.array_equal(augmented[0, 0], augmented[0, 1]))
        np.testing.assert_equal(frames[0, 0], pixels)


if __name__ == "__main__":
    unittest.main()
