"""
Time of each layer on TPU hardware.

The multi-core simulator counts cycles. This module turns them into time (microseconds)
with the TPU latency models that ship with scalesim (scalesim/latency_model), which were
calibrated on real TPUs:

- A conv or GEMM layer runs on matmul cores. A core's cycle count becomes time through the
  TPU linear model, for the part of the layer that the core works on.
- An activation layer runs on vector cores. A core's time comes from the TPU operator
  latency model of the operation, for the shape of the part that the core works on.

The cores of a layer work in parallel, so a layer takes as long as its slowest core.

The models describe a TPU: a 128x128 matmul unit and the TPU's own vector unit. With other
array sizes the time is an extrapolation, and the time of an activation layer does not
change with 'SIMD Length'.
"""

from scalesim.latency_model.linear_model.tpu import tpuv4_linear_model, tpuv6e_linear_model
from scalesim.latency_model.op_model import generation_model_dir, load_models


class TimeModel:
    # config value (lower case) -> (name, linear model for matmul cores)
    GENERATIONS = {
        'tpuv4': ('TPUv4', tpuv4_linear_model),
        'tpuv6e': ('TPUv6e', tpuv6e_linear_model),
    }
    DEFAULT_GENERATION = 'TPUv4'

    # Activation -> the TPU operators it is made of. Each is timed by its operator model
    # at the shape of the activation's input, and the times are added.
    #   relu       max(x, 0)
    #   softmax    exp(x - max(x)) / sum(exp(x - max(x))), per row: there is no single
    #              softmax operator on the TPU, so it is the sum of its five steps
    ACTIVATION_OPERATORS = {
        'relu': ('maximum',),
        'tanh': ('tanh',),
        'batch_norm': ('batch_norm_training',),
        'softmax': ('reduce', 'subtract', 'exponential', 'reduce', 'divide'),
    }

    def __init__(self, generation=DEFAULT_GENERATION):
        key = str(generation).strip().lower()
        if key not in self.GENERATIONS:
            raise ValueError("Invalid time model '" + str(generation) + "'. Supported: "
                             + ', '.join(name for name, _ in self.GENERATIONS.values()))
        self.name, self.linear_model = self.GENERATIONS[key]
        self.operator_models = None     # read when the first activation layer needs them

    #
    def matmul_model_name(self):
        return self.name + ' linear model'

    #
    def get_activation_operators(self, activations):
        """TPU operators of an activation layer. `activations` is one function name or the
        list of functions of the layer, which are applied one after the other."""
        if isinstance(activations, str):
            activations = [activations]
        assert len(activations) > 0, 'An activation layer needs at least one function'

        operators = []
        for activation in activations:
            if activation not in self.ACTIVATION_OPERATORS:
                raise ValueError("No time model for activation '" + str(activation) + "'. Supported: "
                                 + ', '.join(self.ACTIVATION_OPERATORS))
            operators += self.ACTIVATION_OPERATORS[activation]
        return operators

    #
    def activation_model_name(self, activations):
        return self.name + ' operator models: ' + ' + '.join(self.get_activation_operators(activations))

    #
    def get_matmul_core_time(self, cycles, input_rows, filter_cols, window_size):
        """Time of a matmul core that takes `cycles` cycles to multiply an
        (input_rows x window_size) operand part with a (window_size x filter_cols) one."""
        assert cycles > 0 and input_rows > 0 and filter_cols > 0 and window_size > 0
        return float(self.linear_model(cycles, 1, 1, 1, input_rows, filter_cols, window_size))

    #
    def get_vector_core_time(self, activations, shape):
        """Time of a vector core that applies the layer's activation function(s) to a
        tensor of `shape`."""
        operators = self.get_activation_operators(activations)
        if self.operator_models is None:
            self.operator_models = load_models(generation_model_dir(self.name))

        time_us = 0.0
        for operator in operators:
            if operator not in self.operator_models:
                raise RuntimeError("The " + self.name + " operator latency model '" + operator
                                   + "' is missing from " + str(generation_model_dir(self.name)))
            time_us += self.operator_models[operator].predict_shape(shape)
        return time_us

    #
    @staticmethod
    def get_layer_time(core_times):
        """The cores work in parallel: the layer is done when its slowest core is."""
        assert len(core_times) > 0
        return max(core_times)
