import unittest

import numpy as np

from fps_utils import resample_action_chunk


class ResampleActionTests(unittest.TestCase):
    def test_one_source_frame_is_held_at_every_target_timestamp(self):
        source = np.array([[0.25, -0.5, 0.75]], dtype=np.float32)
        result = resample_action_chunk(source, 1, 30)
        self.assertEqual(result.dtype, source.dtype)
        np.testing.assert_array_equal(result, np.repeat(source, 30, axis=0))

    def test_empty_chunk_has_no_endpoint_to_hold(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            resample_action_chunk(np.empty((0, 3)), 10, 30)

    def test_interpolates_and_then_holds_the_last_frame(self):
        source = np.array([[0.0], [1.0]], dtype=np.float32)
        result = resample_action_chunk(source, 2, 4)
        np.testing.assert_array_equal(result[:, 0], [0.0, 0.5, 1.0, 1.0])
