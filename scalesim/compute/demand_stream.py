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
    The addresses of an operand in the order in which they are prefetched. The folds of the operand
    are stacked on top of each other, with rows filled up to 'width' by null requests (-1). This
    matrix is read either row by row, or along its diagonals: for each diagonal from the bottom
    left entry to the top right one. The diagonals account for temporal locality when there is a
    skew in demand (issues #15 and #16).
    """
    # Number of parts of the list that are kept, because they are read more than once
    MAX_CACHED_PARTS = 4

    #
    def __init__(self, blocks, width, diagonal):
        """
        'blocks' are the parts of the operand matrix that belong to each fold.
        """
        self.width = width
        self.diagonal = diagonal
        self.folds = fold_list()
        self.fold_starts = array('q')       # first row of each fold in the stacked matrix
        self.num_rows = 0
        for block in blocks:
            fold = demand_fold(block, width)
            self.folds.append(fold)
            self.fold_starts.append(self.num_rows)
            self.num_rows += fold.num_rows
        self.size = self.num_rows * width
        self._part_size = WINDOW_ELEMS
        self._cache = OrderedDict()

    #
    def _stacked_rows(self, start, stop):
        """
        Method to get rows start to stop - 1 of the stacked folds. Rows outside of it are filled
        with -1.
        """
        out = np.full((stop - start, self.width), -1, dtype=np.int64)
        row = max(start, 0)
        while row < min(stop, self.num_rows):
            fold_id = bisect_right(self.fold_starts, row) - 1
            fold, fold_start = self.folds[fold_id], self.fold_starts[fold_id]
            end = min(stop, fold_start + fold.num_rows)
            out[row - start:end - start] = fold.rows(row - fold_start, end - fold_start)
            row = end
        return out

    #
    def _entries_before_diagonal(self, diag):
        """
        Method to get the number of matrix entries on the diagonals before this one.
        """
        short, long = sorted((self.num_rows, self.width))
        if diag <= short:
            return diag * (diag + 1) // 2
        if diag <= long:
            return short * (short + 1) // 2 + (diag - short) * short
        left = self.num_rows + self.width - 1 - diag
        return self.size - left * (left + 1) // 2

    #
    def _diagonal_of(self, idx):
        """
        Method to get the diagonal that has the entry at index idx of the list.
        """
        low, high = 0, self.num_rows + self.width - 1
        while high - low > 1:
            middle = (low + high) // 2
            if self._entries_before_diagonal(middle) <= idx:
                low = middle
            else:
                high = middle
        return low

    #
    def _compute(self, start, stop):
        """
        Method to compute the addresses at indices start to stop - 1.
        """
        if not self.diagonal:
            first = start // self.width
            rows = self._stacked_rows(first, (stop - 1) // self.width + 1)
            return rows.reshape(-1)[start - first * self.width:stop - first * self.width]

        # A diagonal of the stacked matrix is a row of the skewed one, read from left to right
        first, last = self._diagonal_of(start), self._diagonal_of(stop - 1)
        lead = self.width - 1
        skewed = _skew(self._stacked_rows(first - lead, last + 1), lead)
        row_ids = np.arange(first, last + 1)[:, np.newaxis] - np.arange(self.width)
        addresses = skewed[(row_ids >= 0) & (row_ids < self.num_rows)]
        offset = self._entries_before_diagonal(first)
        return addresses[start - offset:stop - offset]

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
    def read(self, start, stop):
        """
        Method to get the addresses at indices start to stop - 1.
        """
        return self._elems[start:stop]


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
