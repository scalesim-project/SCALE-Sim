"""
The 'trace_store' class collects one SRAM or DRAM trace while the memory simulation runs.

A trace has one row per cycle with requests to the memory: the cycle, then the addresses. For a
large layer a trace is many gigabytes, so it must not pile up in memory until the layer is done
(issues #53 and #69). The memory simulation hands over the rows as it goes, and the store

- writes them to the trace file right away, if it has been given one (set_file),
- drops them, if no trace is wanted (set_discard), or
- keeps them in memory otherwise, for callers that ask for the trace matrix afterwards.

What the reports need of a trace is tracked along the way in all three cases.
"""

import os
import shutil

import numpy as np

# Rows read back from a file or formatted at a time hold about this many entries
BLOCK_ELEMS = 2 ** 20


class trace_store:
    """
    Class which stores the rows of one trace.
    """
    #
    def __init__(self, as_int=False, pad_value=-1, min_width=0):
        """
        as_int: write cycles and addresses as integers (SRAM traces) instead of floating point
                numbers (DRAM traces).
        pad_value: all rows of a trace have as many addresses as the widest one. This value fills
                   up the others.
        min_width: number of addresses that a row has at least.
        """
        self.as_int = as_int
        self.pad_value = pad_value
        self.min_width = min_width
        self._keep = True
        self._filename = None
        self._file = None
        self._remove_rows()

    #
    def _remove_rows(self):
        """
        Method to start with an empty trace.
        """
        self.width = self.min_width
        self.num_rows = 0
        self.first_cycle = 0
        self.last_cycle = 0
        self.min_cycle = 0
        self.max_cycle = 0

        self._blocks = []           # (cycles, addresses), only if the trace stays in memory
        self._segments = []         # [number of rows, width] of consecutive rows in the file

    #
    def clear(self):
        """
        Method to remove all rows. New rows go to the same place as before.
        """
        self.finish()
        self._remove_rows()

    #
    def set_file(self, filename):
        """
        Method to write the trace to a file while it is generated.
        """
        assert self.num_rows == 0, 'The trace has been started already'
        self._filename = filename
        self._keep = False

    #
    def set_discard(self):
        """
        Method to not store the trace at all.
        """
        assert self.num_rows == 0, 'The trace has been started already'
        self._filename = None
        self._keep = False

    #
    def append(self, cycles, addresses):
        """
        Method to add rows to the trace: a list of cycles and a matrix with the addresses.
        """
        cycles = np.asarray(cycles, dtype=float).reshape(-1)
        assert cycles.shape[0] == addresses.shape[0], 'Cycles and requests do not match'
        if cycles.shape[0] == 0:
            return

        low, high = float(cycles.min()), float(cycles.max())
        if self.num_rows == 0:
            self.first_cycle = float(cycles[0])
            self.min_cycle, self.max_cycle = low, high
        self.last_cycle = float(cycles[-1])
        self.min_cycle = min(self.min_cycle, low)
        self.max_cycle = max(self.max_cycle, high)
        self.num_rows += cycles.shape[0]
        self.width = max(self.width, addresses.shape[1])

        if self._keep:
            self._blocks.append((cycles, addresses))
        elif self._filename is not None:
            if self._file is None:
                # Rows that come after finish() are added to the file
                self._file = open(self._filename, 'a' if self._segments else 'w', encoding='ascii')
            if self._segments and self._segments[-1][1] == self.width:
                self._segments[-1][0] += cycles.shape[0]
            else:
                self._segments.append([cycles.shape[0], self.width])
            self._write(self._file, cycles, addresses, self.width)

    #
    def _padding(self, count):
        """
        Method to get the text that adds 'count' columns to a row.
        """
        value = self.pad_value if self.as_int else float(self.pad_value)
        return (',' + str(value)) * count

    #
    def _write(self, file, cycles, addresses, width):
        """
        Method to write rows to an open file.
        """
        dtype = np.int64 if self.as_int else float
        end = self._padding(width - addresses.shape[1]) + '\n'
        step = max(1, BLOCK_ELEMS // (width + 1))      # The columns that are added count as well
        for start in range(0, cycles.shape[0], step):
            rows = np.column_stack((cycles[start:start + step],
                                    addresses[start:start + step])).astype(dtype)
            # A row prints as '[1, 2, 3]'. This is much faster than one value at a time.
            file.write(''.join([str(row)[1:-1].replace(' ', '') + end for row in rows.tolist()]))

    #
    def finish(self):
        """
        Method to complete the trace file when all rows have been added.
        """
        if self._file is None:
            return
        self._file.close()
        self._file = None

        # Rows written before a wider one came lack columns
        if all(width == self.width for _, width in self._segments):
            return
        temp_name = self._filename + '.tmp'
        with open(self._filename, encoding='ascii') as source, \
             open(temp_name, 'w', encoding='ascii') as target:
            for num_rows, width in self._segments:
                end = self._padding(self.width - width) + '\n'
                for _ in range(num_rows):
                    target.write(source.readline()[:-1] + end)
        os.replace(temp_name, self._filename)
        self._segments = [[self.num_rows, self.width]]

    #
    def _check_available(self):
        """
        Method to check that the rows of the trace can be read.
        """
        if self.num_rows > 0 and not self._keep and self._filename is None:
            raise RuntimeError('The trace was not stored, because the run was started without '
                               'saving traces. Run with traces saved to use it.')

    #
    def blocks(self):
        """
        Method to go through the trace in blocks of consecutive rows. A block is a matrix with the
        cycles in the first column.
        """
        self._check_available()
        if self._keep:
            for cycles, addresses in self._blocks:
                step = max(1, BLOCK_ELEMS // (self.width + 1))
                for start in range(0, cycles.shape[0], step):
                    part = addresses[start:start + step]
                    block = np.full((part.shape[0], self.width + 1), self.pad_value, dtype=float)
                    block[:, 0] = cycles[start:start + step]
                    block[:, 1:1 + part.shape[1]] = part
                    yield block
            return

        self.finish()
        if self.num_rows == 0:
            return
        step = max(1, BLOCK_ELEMS // (self.width + 1))
        with open(self._filename, encoding='ascii') as file:
            for start in range(0, self.num_rows, step):
                yield np.loadtxt(file, delimiter=',', ndmin=2,
                                 max_rows=min(step, self.num_rows - start))

    #
    def matrix(self):
        """
        Method to get the whole trace as a matrix with the cycles in the first column. This needs
        a lot of memory for a large trace.
        """
        return np.concatenate([np.zeros((0, self.width + 1))] + list(self.blocks()), axis=0)

    #
    def save(self, filename):
        """
        Method to get the trace into a file. There is nothing left to do if the trace has been
        written to this file while it was generated.
        """
        self._check_available()
        if self._keep:
            with open(filename, 'w', encoding='ascii') as file:
                for cycles, addresses in self._blocks:
                    self._write(file, cycles, addresses, self.width)
            return

        self.finish()
        if self.num_rows == 0:
            open(filename, 'w', encoding='ascii').close()
        elif os.path.abspath(filename) != os.path.abspath(self._filename):
            shutil.copyfile(self._filename, filename)
