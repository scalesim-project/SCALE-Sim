import unittest
import numpy as np

from scalesim.memory.read_buffer import read_buffer


class RecordingPort:
    def __init__(self):
        self.requests = []

    def get_latency(self):
        return 1

    def service_reads(
        self, incoming_cycles_arr, incoming_requests_arr_np
    ):
        self.requests.append(
            incoming_requests_arr_np.copy()
        )
        return np.asarray(incoming_cycles_arr).reshape(-1) + 1


class PrefetchCursorTests(unittest.TestCase):

    def make_buffer(self, capacity, bandwidth, weights):
        port = RecordingPort()
        buf = read_buffer()

        buf.set_params(
            backing_buf_obj=port,
            total_size_bytes=capacity,
            word_size=1,
            active_buf_frac=0.5,
            backing_buf_bw=bandwidth
        )

        buf.set_fetch_matrix(
            np.arange(weights).reshape(1, -1)
        )

        return buf, port

    def valid(self, requests):
        return requests[requests >= 0].astype(int).tolist()

    def test_sequential_prefetch(self):
        buf, port = self.make_buffer(8, 4, 20)

        buf.prefetch_active_buffer(0)
        buf.new_prefetch()
        buf.new_prefetch()

        self.assertEqual(self.valid(port.requests[0]),
                         [0, 1, 2, 3])
        self.assertEqual(self.valid(port.requests[1]),
                         [4, 5, 6, 7])
        self.assertEqual(self.valid(port.requests[2]),
                         [8, 9, 10, 11])

    def test_partial_rows(self):
        buf, port = self.make_buffer(10, 4, 20)

        buf.prefetch_active_buffer(0)
        buf.new_prefetch()

        self.assertEqual(self.valid(port.requests[0]),
                         [0, 1, 2, 3, 4])
        self.assertEqual(self.valid(port.requests[1]),
                         [5, 6, 7, 8, 9])

    def test_wraparound(self):
        buf, port = self.make_buffer(10, 4, 12)

        buf.prefetch_active_buffer(0)
        buf.new_prefetch()
        buf.new_prefetch()

        self.assertEqual(self.valid(port.requests[2]),
                         [10, 11, 0, 1, 2])

    def test_fetch_matrix_not_modified(self):
        buf, port = self.make_buffer(10, 4, 20)

        original = buf.fetch_matrix.copy()

        buf.prefetch_active_buffer(0)
        buf.new_prefetch()

        np.testing.assert_array_equal(
            buf.fetch_matrix, original
        )



    def test_unequal_buffer_sizes(self):
        port = RecordingPort()
        buf = read_buffer()

        buf.set_params(
            backing_buf_obj=port,
            total_size_bytes=15,
            word_size=1,
            active_buf_frac=0.6,
            backing_buf_bw=4
        )

        buf.set_fetch_matrix(np.arange(24).reshape(1, -1))

        buf.prefetch_active_buffer(0)
        buf.new_prefetch()
        buf.new_prefetch()

        self.assertEqual(self.valid(port.requests[0]),
                         list(range(9)))
        self.assertEqual(self.valid(port.requests[1]),
                         list(range(9, 15)))
        self.assertEqual(self.valid(port.requests[2]),
                         list(range(15, 21)))

    def test_padded_operand_wraparound(self):
        buf, port = self.make_buffer(10, 4, 10)

        original = buf.fetch_matrix.copy()

        buf.prefetch_active_buffer(0)
        buf.new_prefetch()
        buf.new_prefetch()

        self.assertEqual(self.valid(port.requests[0]),
                         [0, 1, 2, 3, 4])
        self.assertEqual(self.valid(port.requests[1]),
                         [5, 6, 7, 8, 9])
        self.assertEqual(self.valid(port.requests[2]),
                         [0, 1, 2, 3, 4])

        np.testing.assert_array_equal(
            buf.fetch_matrix, original
        )

    def test_operand_smaller_than_active_buffer(self):
        buf, port = self.make_buffer(32, 4, 6)

        buf.prefetch_active_buffer(0)

        self.assertEqual(self.valid(port.requests[0]),
                         list(range(6)))

    def test_bank_column_alignment(self):
        port = RecordingPort()
        buf = read_buffer()

        buf.set_params(
            backing_buf_obj=port,
            total_size_bytes=12,      # each half holds one line
            word_size=1,
            active_buf_frac=0.5,
            backing_buf_bw=4,
            sram_bandwidth=6,
            num_bank=2,
            enable_layout_evaluation=True
        )

        buf.set_fetch_matrix(np.arange(20).reshape(1, -1))

        buf.prefetch_active_buffer(0)
        buf.new_prefetch()

        np.testing.assert_array_equal(
            port.requests[1],
            np.array([
                [-1, -1, 6, 7],
                [8, 9, 10, 11]
            ])
        )

if __name__ == "__main__":
    unittest.main()
