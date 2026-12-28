"""
Building blocks to produce the operand, demand and prefetch matrices of a layer a few rows at a
time, so that these matrices never have to be in memory as a whole (issue #69).

A demand matrix has one row per cycle and one column per array row or column. For a large layer it
is tens of gigabytes. The memory simulation only looks at one cycle at a time, so the matrix never
has to exist as a whole:

- 'address_matrix' is an operand matrix that computes its addresses when they are read.
- 'demand_fold' describes the demand of one operand in one fold and builds any window of its rows.
- 'fold_list' is a list of folds that takes little memory.
- 'demand_stream' puts the folds of the three operands together and hands out windows of cycles.
- 'prefetch_order' is the list of the addresses of an operand in the order in which they are
  prefetched, and computes any part of it.
- 'repeated_stream' and 'group_order' are the same for a depth-wise convolution, which runs one
  channel after the other.
"""

import math
from array import array
from bisect import bisect_right
from collections import OrderedDict
from itertools import chain

import numpy as np

# Number of matrix entries that one window holds (at 8 bytes each)
WINDOW_ELEMS = 2 ** 20


class address_matrix:
    """
    A read only matrix of addresses that are computed when they are used. It supports what the
    compute simulation needs of a numpy array: shape, transpose, slices, and np.asarray().
    """
    #
    def __init__(self, address_of, rows, cols, transposed=False, has_nulls=False):
        """
        address_of(i, j) returns the addresses at row indices i and column indices j, which are
        integer arrays that broadcast against each other. rows and cols are ranges. 'has_nulls'
        tells that some of the addresses can be null requests (-1).
        """
        self._address_of = address_of
        self._rows = rows
        self._cols = cols
        self._transposed = transposed
        self.has_nulls = has_nulls

    #
    @property
    def shape(self):
        """
        Number of rows and columns.
        """
        dims = (len(self._rows), len(self._cols))
        return dims[::-1] if self._transposed else dims

    #
    def to_numbers(self):
        """
        Method to get the function that computes the addresses, and all the rest of the matrix as a
        few numbers. address_matrix.from_numbers() makes the same matrix of them.
        """
        rows, cols = self._rows, self._cols
        assert rows.step == 1 and cols.step == 1, 'Only consecutive rows and columns are supported'
        return self._address_of, (rows.start, rows.stop, cols.start, cols.stop, self._transposed)

    #
    @classmethod
    def from_numbers(cls, address_of, numbers):
        """
        Method to make a matrix of the results of to_numbers().
        """
        return cls(address_of, range(*numbers[0:2]), range(*numbers[2:4]), bool(numbers[4]))

    #
    def transpose(self, *_):
        """
        Method to get the transposed matrix. np.transpose() calls it as well.
        """
        return address_matrix(self._address_of, self._rows, self._cols, not self._transposed,
                              self.has_nulls)

    #
    def __getitem__(self, key):
        """
        Method to get a part of the matrix, given a slice for the rows and one for the columns.
        """
        first, second = key
        assert isinstance(first, slice) and isinstance(second, slice), \
               'Only slices are supported. Use np.asarray() to get a numpy array'
        if self._transposed:
            first, second = second, first
        return address_matrix(self._address_of, self._rows[first], self._cols[second],
                              self._transposed, self.has_nulls)

    #
    def __array__(self, dtype=None, copy=None):
        """
        Method to compute all the addresses of the matrix.
        """
        row_ids = np.arange(self._rows.start, self._rows.stop, self._rows.step)[:, np.newaxis]
        col_ids = np.arange(self._cols.start, self._cols.stop, self._cols.step)[np.newaxis, :]
        addresses = self._address_of(row_ids, col_ids)
        if self._transposed:
            addresses = addresses.T
        return addresses if dtype is None else addresses.astype(dtype)


def _skew(straight, lead):
    """
    Function to delay column c of a matrix by c rows. The first 'lead' (number of columns - 1) rows
    are only there to be moved down. In the result, row r has in column c the entry of row r - c.
    That is a view of the matrix in which one step along the columns is also one step up.
    """
    row_step, col_step = straight.strides
    return np.lib.stride_tricks.as_strided(straight[lead:, :], writeable=False,
                                           shape=(straight.shape[0] - lead, straight.shape[1]),
                                           strides=(row_step, col_step - row_step))


class demand_fold:
    """
    The demand of one operand in one fold. From top to bottom it has 'prefix' cycles without
    requests, the rows of 'block' (a part of an operand matrix) and 'suffix' cycles without
    requests. Every column c is delayed by c cycles if 'skew' is set, to reflect the systolic
    pipeline fill. Array rows or columns past the width of the block stay idle.
    """
    #
    def __init__(self, block, width, prefix=0, suffix=0, skew=False, flip=False):
        """
        'flip' requests the rows of the block in the reverse order.
        """
        assert block.shape[1] <= width, 'The block is wider than the array'
        self.block = block
        self.width = width
        self.prefix = prefix
        self.suffix = suffix
        self.skew = skew
        self.flip = flip
        self.num_rows = prefix + block.shape[0] + suffix + (width - 1 if skew else 0)

    #
    def _straight_rows(self, start, stop):
        """
        Method to get rows start to stop - 1 as they are without the skew. Rows outside of the
        block, also those before row 0, have no requests.
        """
        block_rows = self.block.shape[0]
        out = np.full((stop - start, self.width), -1, dtype=np.int64)
        first = min(max(start - self.prefix, 0), block_rows)
        last = min(max(stop - self.prefix, 0), block_rows)
        if last > first:
            if self.flip:
                part = np.asarray(self.block[block_rows - last:block_rows - first, :])[::-1]
            else:
                part = np.asarray(self.block[first:last, :])
            offset = first + self.prefix - start
            out[offset:offset + last - first, :part.shape[1]] = part
        return out

    #
    def rows(self, start, stop):
        """
        Method to build rows start to stop - 1 of the demand.
        """
        if not self.skew:
            return self._straight_rows(start, stop)

        lead = self.width - 1
        return np.ascontiguousarray(_skew(self._straight_rows(start - lead, stop), lead))


class fold_list:
    """
    The folds of one operand, in the order in which they run. A layer can have many thousands of
    folds, so each one is kept as a few numbers, and made again whenever it is used.
    """
    _NUMBERS_PER_FOLD = 10

    #
    def __init__(self):
        """
        __init__ method.
        """
        self._address_of = None
        self._numbers = array('q')
        self._stored_folds = {}     # Folds with a numpy array have to be kept as they are

    #
    def append(self, fold):
        """
        Method to add a fold.
        """
        address_of, block = None, None
        if isinstance(fold.block, address_matrix):
            address_of, block = fold.block.to_numbers()
            if self._address_of is None:
                self._address_of = address_of
        if block is None or address_of is not self._address_of:
            self._stored_folds[len(self)] = fold
            self._numbers.extend([0] * self._NUMBERS_PER_FOLD)
            return

        self._numbers.extend(block)
        self._numbers.extend((fold.width, fold.prefix, fold.suffix, fold.skew, fold.flip))

    #
    def __len__(self):
        """
        Number of folds.
        """
        return len(self._numbers) // self._NUMBERS_PER_FOLD

    #
    def __getitem__(self, index):
        """
        Method to get one fold.
        """
        if not 0 <= index < len(self):
            raise IndexError('There is no such fold')
        if index in self._stored_folds:
            return self._stored_folds[index]
        first = index * self._NUMBERS_PER_FOLD
        numbers = self._numbers[first:first + self._NUMBERS_PER_FOLD]
        width, prefix, suffix, skew, flip = numbers[5:]
        return demand_fold(address_matrix.from_numbers(self._address_of, numbers[:5]), width,
                           prefix=prefix, suffix=suffix, skew=bool(skew), flip=bool(flip))


def count_requests(block):
    """
    Function to count the addresses in a part of an operand matrix. Null requests (-1) are not
    accesses: with a stride that does not fit the IFMAP evenly, the last convolution windows reach
    past its edge.
    """
    if isinstance(block, address_matrix) and not block.has_nulls:
        return block.shape[0] * block.shape[1]
    step = window_rows(block.shape[1])
    return sum(int(np.count_nonzero(np.asarray(block[start:start + step, :]) != -1))
               for start in range(0, block.shape[0], step))


def window_rows(width, window_elems=None):
    """
    Number of rows of the given width that fit in a window.
    """
    return max(1, (window_elems or WINDOW_ELEMS) // max(width, 1))


def concatenate_folds(folds):
    """
    Function to build a whole demand matrix from its folds.
    """
    assert folds, 'The operand matrices of this layer have been released'
    return np.concatenate([fold.rows(0, fold.num_rows) for fold in folds], axis=0)


class demand_stream:
    """
    The IFMAP, filter and OFMAP demand of a layer, one row per cycle.
    """
    #
    def __init__(self, ifmap_folds, filter_folds, ofmap_folds):
        """
        Each argument is the list of 'demand_fold' of one operand, in the order in which they run.
        """
        assert len(ifmap_folds) == len(filter_folds) == len(ofmap_folds), \
               'The operands have different numbers of folds'
        for ifmap, filt, ofmap in zip(ifmap_folds, filter_folds, ofmap_folds):
            assert ifmap.num_rows == filt.num_rows, 'IFMAP and Filter demands out of sync'
            assert ofmap.num_rows == filt.num_rows, 'OFMAP and Filter demands out of sync'
        self.ifmap_folds = ifmap_folds
        self.filter_folds = filter_folds
        self.ofmap_folds = ofmap_folds
        self.num_rows = sum(fold.num_rows for fold in ofmap_folds)
        self.rows_per_group = self.num_rows     # One group (see repeated_stream)

    #
    @classmethod
    def from_matrices(cls, ifmap_demand_mat, filter_demand_mat, ofmap_demand_mat):
        """
        Method to stream demand matrices that exist already.
        """
        return cls(*([demand_fold(mat, width=mat.shape[1])]
                     for mat in (ifmap_demand_mat, filter_demand_mat, ofmap_demand_mat)))

    #
    def windows(self):
        """
        Method to go through the layer in windows of consecutive cycles. Each step gives the rows
        of the IFMAP, filter and OFMAP demand matrices for the same cycles.
        """
        for folds in zip(self.ifmap_folds, self.filter_folds, self.ofmap_folds):
            num_rows = folds[0].num_rows
            step = window_rows(max(fold.width for fold in folds))
            for start in range(0, num_rows, step):
                stop = min(start + step, num_rows)
                yield tuple(fold.rows(start, stop) for fold in folds)

    #
    def ofmap_writes_per_cycle(self):
        """
        Method to get the number of OFMAP writes in each cycle of the layer, as 'cycle_counts'.
        """
        known = {}      # Most folds of a layer have the same numbers: store them once
        counts = []
        for fold in self.ofmap_folds:
            step = window_rows(fold.width)
            parts = [np.count_nonzero(fold.rows(start, min(start + step, fold.num_rows)) != -1,
                                      axis=1).astype(np.int32).tobytes()
                     for start in range(0, fold.num_rows, step)]
            fold_counts = b''.join(parts)
            counts.append(known.setdefault(fold_counts, fold_counts))
        return cycle_counts(counts)


class cycle_counts:
    """
    One number for each cycle of a layer. Folds with the same numbers share them.
    """
    #
    def __init__(self, fold_counts):
        """
        fold_counts: for each fold, the bytes of a numpy array of 32 bit integers.
        """
        self.fold_counts = fold_counts

    #
    def __iter__(self):
        """
        Method to go through the cycles from the first one. This can be done more than once.
        """
        return chain.from_iterable(self._parts())

    #
    def _parts(self):
        """
        Method to get the numbers as lists that are not longer than a window.
        """
        for fold_counts in self.fold_counts:
            fold_counts = np.frombuffer(fold_counts, dtype=np.int32)
            for start in range(0, fold_counts.shape[0], WINDOW_ELEMS):
                yield fold_counts[start:start + WINDOW_ELEMS].tolist()


class prefetch_order:
    """
    The addresses of an operand in the order in which they are prefetched. This is the order in
    which the folds use them (see demand_fold): one fold after the other, and in each fold

    - row by row, from the last row to the first one if 'flip' is set, or
    - along the diagonals if 'diagonal' is set: for each diagonal from the bottom left entry to the
      top right one. This is the order of a demand with a skew (issues #15 and #16).

    In each fold, null requests (-1) fill the rows up to 'width'.
    """
    # Number of parts of the list that are kept, because they are read more than once
    MAX_CACHED_PARTS = 4

    #
    def __init__(self, blocks, width, diagonal, flip=False, repeats=1):
        """
        'blocks' are the parts of the operand matrix that belong to each fold. 'repeats' is the
        number of times that each of them is used in a row, if it is more than one (see
        for_buffer).
        """
        self.width = width
        self.diagonal = diagonal
        self.repeats = repeats
        self.folds = fold_list()
        self.fold_starts = array('q')       # index of the first address of each fold in the list
        self.fold_offsets = array('q')      # and its index in the fold
        self.size = 0                       # number of addresses in the list
        for block in blocks:
            self.append(demand_fold(block, width, skew=diagonal, flip=flip))
        self._part_size = WINDOW_ELEMS
        self._cache = OrderedDict()

    #
    def append(self, fold, start=0, stop=None):
        """
        Method to add a fold at the end of the list, or only its addresses at indices start to
        stop - 1.
        """
        self.folds.append(fold)
        self.fold_starts.append(self.size)
        self.fold_offsets.append(start)
        self.size += (fold.block.shape[0] * self.width if stop is None else stop) - start

    #
    def for_buffer(self, active_words, prefetch_words):
        """
        Method to get the prefetch order for a buffer that holds 'active_words' addresses and
        replaces 'prefetch_words' of them at a time. If a fold is used several times in a row, only
        the addresses that are not in the buffer any more are fetched again.
        """
        if self.repeats == 1:
            return self

        order = prefetch_order((), self.width, self.diagonal)
        num_words, active_start = 0, 0      # Null requests do not take any space in the buffer
        for fold in self.folds:
            rows, cols = fold.block.shape
            parts = []      # (first word, last word + 1, place in the buffer) of this fold
            for _ in range(self.repeats):
                word, first_place = 0, num_words
                while word < rows * cols:
                    # The words of each part that are still in the buffer
                    held = [(max(first, first + active_start - place), last)
                            for first, last, place in parts]
                    end = max((last for first, last in held if first <= word < last), default=word)
                    if end > word:
                        word = end
                        continue
                    if num_words == active_start + active_words:
                        active_start += prefetch_words
                        continue
                    end = min((first for first, last in held if word < first < last),
                              default=rows * cols)
                    end = min(end, word + active_start + active_words - num_words)
                    order.append(fold, self._entry_of_word(word, rows, cols),
                                 self._entry_of_word(end, rows, cols))
                    parts.append((word, end, num_words))
                    num_words += end - word
                    word = end
                if num_words == first_place:
                    break           # The buffer holds the whole fold
                parts = [part for part in parts if part[2] + part[1] - part[0] > active_start]
        return order

    #
    def _entry_of_word(self, word, rows, cols):
        """
        Method to get the index of a word in a fold with this many rows and columns, if the null
        requests that fill the rows count as well.
        """
        if word == rows * cols:
            return rows * self.width
        if not self.diagonal:
            return word // cols * self.width + word % cols
        diag = self._diagonal_of(word, rows, cols)
        return word + self._entries_before_diagonal(diag, rows, self.width) \
                    - self._entries_before_diagonal(diag, rows, cols)

    #
    @staticmethod
    def _entries_before_diagonal(diag, rows, cols):
        """
        Method to get the number of entries on the diagonals of a matrix before this one.
        """
        short, long = sorted((rows, cols))
        if diag <= short:
            return diag * (diag + 1) // 2
        if diag <= long:
            return short * (short + 1) // 2 + (diag - short) * short
        left = rows + cols - 1 - diag
        return rows * cols - left * (left + 1) // 2

    #
    def _diagonal_of(self, idx, rows, cols):
        """
        Method to get the diagonal that has entry idx of a matrix of this size.
        """
        low, high = 0, rows + cols - 1
        while high - low > 1:
            middle = (low + high) // 2
            if self._entries_before_diagonal(middle, rows, cols) <= idx:
                low = middle
            else:
                high = middle
        return low

    #
    def _fold_addresses(self, fold, start, stop):
        """
        Method to compute the addresses at indices start to stop - 1 of one fold.
        """
        if not self.diagonal:
            first = start // self.width
            rows = fold.rows(first, (stop - 1) // self.width + 1)
            return rows.reshape(-1)[start - first * self.width:stop - first * self.width]

        # A diagonal of the block is a row of its demand, read from left to right
        num_rows = fold.block.shape[0]
        first, last = (self._diagonal_of(idx, num_rows, self.width) for idx in (start, stop - 1))
        row_ids = np.arange(first, last + 1)[:, np.newaxis] - np.arange(self.width)
        addresses = fold.rows(first, last + 1)[(row_ids >= 0) & (row_ids < num_rows)]
        offset = self._entries_before_diagonal(first, num_rows, self.width)
        return addresses[start - offset:stop - offset]

    #
    def _compute(self, start, stop):
        """
        Method to compute the addresses at indices start to stop - 1.
        """
        parts = []
        fold_id = bisect_right(self.fold_starts, start) - 1
        while start < stop:
            fold = self.folds[fold_id]
            offset = self.fold_offsets[fold_id] - self.fold_starts[fold_id]
            end = min(stop, self.fold_starts[fold_id + 1]
                      if fold_id + 1 < len(self.fold_starts) else self.size)
            if end > start:
                parts.append(self._fold_addresses(fold, start + offset, end + offset))
            start = end
            fold_id += 1
        return np.concatenate(parts)

    #
    def read(self, start, stop):
        """
        Method to get the addresses at indices start to stop - 1.
        """
        parts = [np.zeros(0, dtype=np.int64)]
        while start < stop:
            part_id = start // self._part_size
            part_start = part_id * self._part_size
            if part_id in self._cache:
                self._cache.move_to_end(part_id)
            else:
                part_stop = min(part_start + self._part_size, self.size)
                self._cache[part_id] = self._compute(part_start, part_stop)
                if len(self._cache) > self.MAX_CACHED_PARTS:
                    self._cache.popitem(last=False)
            end = min(stop, part_start + self._part_size)
            parts.append(self._cache[part_id][start - part_start:end - part_start])
            start = end
        return np.concatenate(parts)

    #
    def matrix(self):
        """
        Method to get all the addresses as a prefetch matrix.
        """
        return self.read(0, self.size).reshape((1, -1) if self.diagonal else (-1, self.width))


class array_order:
    """
    A prefetch matrix that exists already, with the methods of 'prefetch_order'.
    """
    #
    def __init__(self, matrix):
        """
        The matrix is read row by row.
        """
        self._elems = np.asarray(matrix).reshape(-1)
        self.size = self._elems.size

    #
    def for_buffer(self, active_words, prefetch_words):  # pylint: disable=unused-argument
        """
        Method to get the prefetch order for a buffer of this size: always the given one.
        """
        return self

    #
    def read(self, start, stop):
        """
        Method to get the addresses at indices start to stop - 1.
        """
        return self._elems[start:stop]

    #
    def matrix(self):
        """
        Method to get all the addresses as a prefetch matrix.
        """
        return self.read(0, self.size).reshape((1, -1))


class shared_use_order(array_order):
    """
    The prefetch order of an operand of which every address is used in several consecutive cycles,
    like the IFMAP with row-wise sparsity.
    """
    #
    def __init__(self, matrix, cycles, num_uses, passes):
        """
        'cycles' has the cycle in which each address in 'matrix' is used first, in increasing
        order. It is used in 'num_uses' cycles. The layer goes through the whole operand 'passes'
        times.
        """
        super().__init__(matrix)
        self._cycles = np.asarray(cycles).reshape(-1)
        self._num_uses = num_uses
        self._passes = passes

    #
    def for_buffer(self, active_words, prefetch_words):  # pylint: disable=unused-argument
        """
        Method to get the prefetch order for a buffer that holds 'active_words' addresses. When the
        buffer moves on, the addresses that are still in use are fetched again.
        """
        used = self._elems != -1        # Null requests do not take any space in the buffer
        addresses, cycles = self._elems[used], self._cycles[used]
        if addresses.size <= active_words:
            return self

        # Positions count the addresses of all passes, one pass after the other
        end = addresses.size * self._passes
        cycles_per_pass = int(cycles[-1]) + self._num_uses
        starts = [0]
        while starts[-1] + active_words < end:
            pass_id, idx = divmod(starts[-1] + active_words, addresses.size)
            # The addresses with a first use in this cycle or later are still in use when the
            # buffer moves on
            cycle = pass_id * cycles_per_pass + int(cycles[idx]) - self._num_uses + 1
            pass_id, cycle = divmod(max(0, cycle), cycles_per_pass)
            in_use = pass_id * addresses.size + int(np.searchsorted(cycles, cycle))
            starts.append(in_use if in_use > starts[-1] else starts[-1] + active_words)
        return overlapping_order(addresses, starts, active_words, end)


class overlapping_order(array_order):
    """
    The prefetch order of an operand that is used in several passes, in parts of the same size that
    can overlap.
    """
    #
    def __init__(self, matrix, starts, part_size, end):
        """
        'matrix' has the addresses of one pass. 'starts' are the positions where the parts start,
        and 'end' is the position where the last pass ends. Positions count the addresses of all
        passes, one pass after the other.
        """
        super().__init__(matrix)
        self._starts = np.asarray(starts, dtype=np.int64)
        self._part_size = part_size
        self.size = (len(starts) - 1) * part_size + end - starts[-1]

    #
    def read(self, start, stop):
        """
        Method to get the addresses at indices start to stop - 1.
        """
        indices = np.arange(start, min(stop, self.size))
        positions = self._starts[indices // self._part_size] + indices % self._part_size
        return self._elems[positions % self._elems.size]


class line_order(overlapping_order):
    """
    The prefetch order of an operand that is fetched in lines of a custom layout. The index of an
    address in its line is its column in the on-chip memory.
    """
    #
    def __init__(self, lines, order):
        """
        'lines' has one line of the layout in each row, and 'order' has the rows in the order in
        which they are fetched. Places without data have the address -1.
        """
        self.layout_lines = order
        self.line_starts = np.arange(len(order), dtype=np.int64) * lines.shape[1]
        self.num_words = int(np.count_nonzero(lines != -1, axis=1)[order].sum())
        starts = order * lines.shape[1]
        super().__init__(lines, starts, lines.shape[1], int(starts[-1]) + lines.shape[1])


class layout_order(array_order):
    """
    The prefetch order of an operand with a custom layout. The SRAM holds lines of the layout, so
    the buffer fetches whole lines.
    """
    #
    def __init__(self, lines, line_size, demand, operand):
        """
        'lines' has one line of the layout in each row, with -1 in the places without data. Each of
        them takes one line of the SRAM, with room for 'line_size' words. 'demand' is the
        demand_stream of the layer, and 'operand' the place of this operand in its windows: 0 for
        the IFMAP and 1 for the filter.
        """
        super().__init__(lines)
        self._lines = np.asarray(lines)
        self._line_size = line_size
        self._demand = demand
        self._operand = operand

    #
    def for_buffer(self, active_words, prefetch_words):
        """
        Method to get the prefetch order for a buffer that holds 'active_words' addresses and
        replaces 'prefetch_words' of them at a time. If the operand does not fit, the lines are
        fetched in the order in which the array needs them. A line is fetched again if the array
        needs it after the buffer has moved on.
        """
        num_lines, line_words = self._lines.shape
        active_start, active_lines = 0, active_words // self._line_size
        if num_lines <= active_lines:
            return line_order(self._lines, np.arange(num_lines))

        places = np.flatnonzero(self._elems != -1)
        addresses = self._elems[places]
        first_address = int(addresses.min())
        line_of = np.zeros(int(addresses.max()) - first_address + 1, dtype=np.int64)
        line_of[addresses - first_address] = places // line_words

        order = array('q')
        places = [-1] * num_lines   # where each line is in the order (the last time)
        for window in self._demand.windows():
            used = window[self._operand]
            used = line_of[used[used != -1] - first_address]
            is_new = np.ones(used.size, dtype=bool)     # not the same line as the use before
            is_new[1:] = used[1:] != used[:-1]
            for line in used[is_new].tolist():
                if places[line] >= active_start:
                    continue        # The line is still in the buffer
                if len(order) == active_start + active_lines:
                    active_start += prefetch_words // self._line_size
                places[line] = len(order)
                order.append(line)
        return line_order(self._lines, np.asarray(order))


def _shift(addresses, distance):
    """
    Function to add a distance to addresses, but not to null requests (-1).
    """
    return np.where(addresses == -1, -1, addresses + distance) if distance else addresses


class repeated_stream:
    """
    The demand of a layer whose groups run one after the other, such as the channels of a
    depth-wise convolution. All groups have the demand of the first one, at other addresses.
    """
    #
    def __init__(self, stream, num_groups, address_steps, first_group=0):
        """
        'stream' is the demand_stream of the first group of the layer. 'address_steps' has the
        distance between the addresses of two consecutive groups for the IFMAP, the filter and the
        OFMAP. In the multi-core simulator, a core runs 'num_groups' groups from 'first_group' on.
        """
        self.stream = stream
        self.num_groups = num_groups
        self.address_steps = address_steps
        self.first_group = first_group
        self.num_rows = num_groups * stream.num_rows
        self.rows_per_group = stream.num_rows

    #
    def windows(self):
        """
        Method to go through the layer in windows, as with a demand_stream.
        """
        for group in range(self.first_group, self.first_group + self.num_groups):
            for window in self.stream.windows():
                yield tuple(_shift(rows, group * step)
                            for rows, step in zip(window, self.address_steps))

    #
    def ofmap_writes_per_cycle(self):
        """
        Method to get the number of OFMAP writes in each cycle of the layer, as 'cycle_counts'.
        """
        return cycle_counts(self.stream.ofmap_writes_per_cycle().fold_counts * self.num_groups)


class group_order:
    """
    The prefetch order of one operand for one group of such a layer, with the methods of
    'prefetch_order'. It is the order of the first group, at other addresses.
    """
    #
    def __init__(self, order, address_step, first_group=0, group=0):
        """
        'order' is the prefetch order of the first group of the layer, and 'address_step' the
        distance between the addresses of two consecutive groups. 'group' is counted from
        'first_group' on, as in 'repeated_stream'.
        """
        self.order = order
        self.address_step = address_step
        self.first_group = first_group
        self.group = group
        self.size = order.size

    #
    def of_group(self, group):
        """
        Method to get the prefetch order of another group.
        """
        return group_order(self.order, self.address_step, self.first_group, group)

    #
    def for_buffer(self, active_words, prefetch_words):
        """
        Method to get the prefetch order for a buffer of this size (see 'prefetch_order').
        """
        return group_order(self.order.for_buffer(active_words, prefetch_words),
                           self.address_step, self.first_group, self.group)

    #
    def read(self, start, stop):
        """
        Method to get the addresses at indices start to stop - 1.
        """
        return _shift(self.order.read(start, stop),
                      (self.first_group + self.group) * self.address_step)


def order_windows(order):
    """
    Function to go through a prefetch order in windows. It yields the index of the first address and
    the addresses of each window.
    """
    for start in range(0, order.size, WINDOW_ELEMS):
        yield start, order.read(start, min(start + WINDOW_ELEMS, order.size))
