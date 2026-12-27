"""
Create a SCALE-Sim topology file from a PyTorch model.

To simulate a model in one step, give it to the simulator, which uses this module:

    python3 -m scalesim.scale --pytorch resnet18 -c configs/scale.cfg

To write the topology file only:

    python3 -m scalesim.torch_to_topo resnet18 -p topologies/custom -f resnet18.csv

or, from Python, for any torch.nn.Module:

    from scalesim.torch_to_topo import write_topology
    write_topology(model, "my_model.csv", input_size=(3, 224, 224))

The model is run once on an input of batch size 1. Every 1-D or 2-D convolution, every
fully connected layer and every matrix multiplication that runs becomes a row of the
topology file, in the order in which they run. The operations are recorded where PyTorch
computes them, so it does not matter how the model calls them: as torch.nn layers
(Conv1d, Conv2d, Linear, MultiheadAttention, ...), as functions
(torch.nn.functional.conv2d, torch.nn.functional.linear, torch.matmul, torch.bmm, ...) or
with the @ operator.

- The IFMAP size of a row is the size the layer reads to produce its output, which
  includes padding: SCALE-Sim's convolution has no padding, so a 3x3 convolution with
  padding 1 on a 56x56 input is written with a 58x58 IFMAP. The output size and the
  number of multiply-accumulate operations of each row are those of the PyTorch layer.
- A fully connected layer is a 1x1 convolution: channels = in_features, filters =
  out_features. Applied to a sequence, each position is one row of the IFMAP.
- A matrix multiplication A (M x K) times B (K x N) is a 1x1 convolution too: M IFMAP
  rows, K channels, N filters. A batched multiplication is one row per matrix pair, so
  attention is one pair of rows per head.
- A depthwise convolution uses SCALE-Sim's "DP" naming: SCALE-Sim simulates its channels
  one after the other, as one layer. Other grouped convolutions are written as one row per group.
- A row is named after the torch.nn module it runs in. An operation that a module calls
  as a function gets the module's name followed by the operation, e.g. "block.matmul".

Layers that do no convolution or matrix multiplication (activations, pooling,
normalization) are not part of a SCALE-Sim topology. Operations that SCALE-Sim's topology
format cannot express (transposed and 3-D convolutions, recurrent layers, einsum) are
listed when the file is written, not left out silently.

PyTorch is needed only for this conversion (pip install -r requirements-torch.txt).
"""

import argparse
import contextlib
import importlib
import os
import sys

HEADER = ("Layer name, IFMAP Height, IFMAP Width, Filter Height, Filter Width, Channels, "
          "Num Filter, Strides,")

# Marker in a layer name that makes SCALE-Sim treat the row as a depthwise convolution
# (scalesim/topology_utils.py)
DEPTHWISE_MARK = "DP"

INSTALL_HINT = "PyTorch is needed for this: pip install -r requirements-torch.txt"

# Operations that multiply but that the topology format cannot express
UNSUPPORTED_FUNCTIONS = ("conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
                         "bilinear", "einsum", "tensordot")
MATMUL_FUNCTIONS = ("matmul", "mm", "bmm", "mv", "addmm", "baddbmm")


class ConversionError(ValueError):
    """The model has a layer that cannot be written as a SCALE-Sim topology row."""


def _torch():
    try:
        import torch  # pylint: disable=import-outside-toplevel
    except ImportError as error:
        raise ImportError(f"{INSTALL_HINT} ({error})") from error
    return torch


def _product(values):
    result = 1
    for value in values:
        result *= int(value)
    return result


class _Recorder:
    """Collects the topology rows of the operations that run during one forward pass."""

    def __init__(self, torch, model, include_linear):
        self.torch = torch
        self.include_linear = include_linear
        self.module_names = {module: name for name, module in model.named_modules()}
        self.root_name = type(model).__name__
        self.running = []            # the modules whose forward is running, innermost last
        self.rows = []
        self.taken = set()
        self.not_converted = {}

    # ---- names ----
    def _name(self, operation, depthwise=False):
        """A unique row name: the module the operation runs in, and the operation itself
        when the module is not a layer of that kind."""
        nn = self.torch.nn
        module = self.running[-1] if self.running else None
        module_name = self.module_names.get(module, "")
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            name = module_name or self.root_name
        else:
            name = f"{module_name}.{operation}" if module_name else operation

        name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name) or "layer"
        # Only a depthwise row may carry the depthwise marker
        name = name.replace(DEPTHWISE_MARK, DEPTHWISE_MARK.capitalize())
        if depthwise:
            name = DEPTHWISE_MARK + "_" + name
        unique, count = name, 1
        while unique in self.taken:
            count += 1
            unique = f"{name}_{count}"
        self.taken.add(unique)
        return unique

    # ---- operations ----
    def convolution(self, operation, weight_shape, stride, groups, output_shape):
        """One call of a 1-D or 2-D convolution with a weight of shape
        (filters, channels per group, kernel...)."""
        dims = len(weight_shape) - 2
        kernel = [int(size) for size in weight_shape[2:]]
        stride = [int(stride)] * dims if isinstance(stride, int) else [int(s) for s in stride]
        if len(stride) == 1 and dims == 2:
            stride = stride * 2
        out_size = [int(size) for size in output_shape[-dims:]]
        if dims == 1:                        # a column of height L
            kernel, stride, out_size = kernel + [1], stride + [stride[0]], out_size + [1]

        # SCALE-Sim has one stride for both directions. A direction with a single output
        # position takes no stride at all, so it can use the other direction's value.
        given_stride = tuple(stride[:dims])
        if out_size[0] == 1:
            stride[0] = stride[1]
        if out_size[1] == 1:
            stride[1] = stride[0]
        if stride[0] != stride[1]:
            name = self._name(operation)
            raise ConversionError(
                f"Layer '{name}' has stride {given_stride}. A SCALE-Sim topology has one "
                "stride for both directions.")

        # The size the layer reads to produce its output (the input plus padding):
        # SCALE-Sim computes ceil((ifmap - filter + stride) / stride) output positions.
        ifmap = [(out_size[i] - 1) * stride[i] + kernel[i] for i in (0, 1)]

        groups = int(groups)
        channels = int(weight_shape[1])
        filters = int(weight_shape[0]) // groups
        if groups == 1:
            self.rows.append([self._name(operation), *ifmap, *kernel, channels, filters,
                              stride[0]])
        elif channels == 1:
            # Depthwise: SCALE-Sim runs the channels of this row one after the other, each with
            # its own 'filters' filters.
            self.rows.append([self._name(operation, depthwise=True), *ifmap, *kernel, groups,
                              filters, stride[0]])
        else:
            base = self._name(operation)
            self.taken.discard(base)
            for group in range(groups):
                name = f"{base}_group{group}"
                self.taken.add(name)
                self.rows.append([name, *ifmap, *kernel, channels, filters, stride[0]])

    def linear(self, input_shape, weight_shape):
        """One call of a fully connected layer: a 1x1 convolution."""
        if not self.include_linear:
            return
        # Every dimension before the last is a position, e.g. the tokens of a sequence.
        # (The model runs on one input, so there is no batch to leave out. Inside
        # attention the tokens come first and the batch of one second.)
        positions = _product(list(input_shape)[:-1])
        self.rows.append([self._name("linear"), positions, 1, 1, 1, int(weight_shape[1]),
                          int(weight_shape[0]), 1])

    def matmul(self, left_shape, right_shape, operation="matmul"):
        """One matrix multiplication (..., M, K) x (..., K, N): a 1x1 convolution over M
        positions with K channels and N filters, once for every matrix pair."""
        if not self.include_linear:
            return
        left, right = list(left_shape), list(right_shape)
        if len(left) == 1:
            left = [1] + left                # a vector on the left is one row
        if len(right) == 1:
            right = right + [1]              # a vector on the right is one column
        pairs = _product(self.torch.broadcast_shapes(tuple(left[:-2]), tuple(right[:-2])))
        for _ in range(pairs):
            self.rows.append([self._name(operation), int(left[-2]), 1, 1, 1, int(left[-1]),
                              int(right[-1]), 1])

    def attention(self, query_shape, key_shape, value_shape, grouped_query=False):
        """scaled_dot_product_attention: query x key^T, then the weights x value. With
        grouped-query attention, several query heads share a key head and a value head."""
        query, key, value = list(query_shape), list(key_shape), list(value_shape)
        if grouped_query:
            key[-3] = value[-3] = query[-3]     # one matrix pair for every query head
        self.matmul(query, key[:-2] + [key[-1], key[-2]])
        self.matmul(query[:-1] + [key[-2]], value)

    def unsupported(self, label):
        self.not_converted[label] = self.not_converted.get(label, 0) + 1


def _argument(args, kwargs, position, keyword, default=None):
    if keyword in kwargs:
        return kwargs[keyword]
    return args[position] if len(args) > position else default


@contextlib.contextmanager
def _recording(recorder):
    """While this is active, PyTorch's convolution, linear and matrix multiplication
    functions report their calls to `recorder`. Everything is put back at the end."""
    torch = recorder.torch
    functional = torch.nn.functional
    missing = object()
    replaced = []

    def replace(owner, attribute, make_wrapper):
        original = getattr(owner, attribute, None)
        if original is None:
            return
        replaced.append((owner, attribute, owner.__dict__.get(attribute, missing)))
        setattr(owner, attribute, make_wrapper(original))

    def conv_wrapper(operation):
        def make(original):
            def wrapper(*args, **kwargs):
                output = original(*args, **kwargs)
                recorder.convolution(operation, _argument(args, kwargs, 1, "weight").shape,
                                     _argument(args, kwargs, 3, "stride", 1),
                                     _argument(args, kwargs, 6, "groups", 1), output.shape)
                return output
            return wrapper
        return make

    def linear_wrapper(original):
        def wrapper(*args, **kwargs):
            recorder.linear(_argument(args, kwargs, 0, "input").shape,
                            _argument(args, kwargs, 1, "weight").shape)
            return original(*args, **kwargs)
        return wrapper

    def matmul_wrapper(operation):
        def make(original):
            def wrapper(*args, **kwargs):
                tensors = [value for value in list(args) + list(kwargs.values())
                           if isinstance(value, torch.Tensor)]
                # addmm and baddbmm add a tensor first: the product is the last two
                left, right = tensors[-2:] if operation.endswith("addmm") or \
                    operation == "baddbmm" else tensors[:2]
                recorder.matmul(left.shape, right.shape)
                return original(*args, **kwargs)
            return wrapper
        return make

    def attention_wrapper(original):
        def wrapper(*args, **kwargs):
            recorder.attention(_argument(args, kwargs, 0, "query").shape,
                               _argument(args, kwargs, 1, "key").shape,
                               _argument(args, kwargs, 2, "value").shape,
                               grouped_query=kwargs.get("enable_gqa", False))
            return original(*args, **kwargs)
        return wrapper

    def unsupported_wrapper(label):
        def make(original):
            def wrapper(*args, **kwargs):
                recorder.unsupported(label)
                return original(*args, **kwargs)
            return wrapper
        return make

    def module_started(module, _inputs):
        recorder.running.append(module)

    def module_finished(_module, _inputs, _output):
        recorder.running.pop()

    hooks = [torch.nn.modules.module.register_module_forward_pre_hook(module_started),
             torch.nn.modules.module.register_module_forward_hook(module_finished,
                                                                  always_call=True)]
    # The compiled fast path of attention layers would hide their multiplications
    attention_backend = getattr(torch.backends, "mha", None)
    fast_path = attention_backend.get_fastpath_enabled() if attention_backend else None
    try:
        if attention_backend:
            attention_backend.set_fastpath_enabled(False)
        for owner in (functional, torch):
            replace(owner, "conv1d", conv_wrapper("conv1d"))
            replace(owner, "conv2d", conv_wrapper("conv2d"))
            for name in UNSUPPORTED_FUNCTIONS:
                replace(owner, name, unsupported_wrapper(name))
        replace(functional, "linear", linear_wrapper)
        replace(functional, "scaled_dot_product_attention", attention_wrapper)
        for name in MATMUL_FUNCTIONS:
            replace(torch, name, matmul_wrapper(name))
            replace(torch.Tensor, name, matmul_wrapper(name))
        # The @ operator. (Tensor.__rmatmul__ calls torch.matmul itself.)
        replace(torch.Tensor, "__matmul__", matmul_wrapper("matmul"))
        yield
    finally:
        for owner, attribute, original in reversed(replaced):
            if original is missing:
                delattr(owner, attribute)
            else:
                setattr(owner, attribute, original)
        if attention_backend:
            attention_backend.set_fastpath_enabled(fast_path)
        for hook in hooks:
            hook.remove()


def model_to_rows(model, input_size=(3, 224, 224), include_linear=True, example_input=None):
    """
    Run `model` once and return its layers as topology rows.

    Args:
        model: a torch.nn.Module.
        input_size: shape of one input without the batch dimension, e.g. (3, 224, 224).
        include_linear: also write fully connected layers and matrix multiplications (as
                        1x1 convolutions). Without it, only convolutions are written.
        example_input: a tensor, or a tuple of tensors, to call the model with in place
                       of a zero tensor of `input_size`. Use it for models that take
                       several inputs or integer inputs.

    Returns:
        (rows, not_converted): rows are lists [name, IFMAP height, IFMAP width, filter
        height, filter width, channels, filters, stride]; not_converted maps the name of
        an operation that could not be written to how many times the model uses it.

    Raises:
        ConversionError: a layer cannot be expressed in the topology format.
    """
    torch = _torch()
    recorder = _Recorder(torch, model, include_linear)

    # Recurrent layers run inside PyTorch's compiled code, where nothing can be recorded
    for module in model.modules():
        if isinstance(module, torch.nn.RNNBase):
            recorder.unsupported(type(module).__name__)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), _recording(recorder):
            if example_input is None:
                model(torch.zeros(1, *input_size))
            elif isinstance(example_input, (tuple, list)):
                model(*example_input)
            else:
                model(example_input)
    finally:
        model.train(was_training)

    return recorder.rows, recorder.not_converted


def write_topology(model, filename, input_size=(3, 224, 224), include_linear=True,
                   example_input=None):
    """
    Write the SCALE-Sim topology file of `model` to `filename`.

    Returns (number of rows written, not_converted); see model_to_rows.
    """
    rows, not_converted = model_to_rows(model, input_size=input_size,
                                        include_linear=include_linear,
                                        example_input=example_input)
    if not rows:
        raise ConversionError("The model ran no convolution, fully connected layer or matrix "
                              "multiplication, so there is nothing to write.")
    folder = os.path.dirname(os.path.abspath(filename))
    os.makedirs(folder, exist_ok=True)
    with open(filename, "w", encoding="utf-8") as handle:
        handle.write(HEADER + "\n")
        for row in rows:
            handle.write(", ".join(str(value) for value in row) + ",\n")
    return len(rows), not_converted


def create_conv_topo(model, path="./topologies/custom", filename="",
                     input_dim=(1, 3, 224, 224), include_lin=False):
    """
    Write the topology file of `model` to <path>/<filename>; returns the file's path.

    `input_dim` includes the batch dimension, which is not used: the topology describes
    one input. Without a file name, the file is named after the model's class.
    """
    if not filename:
        filename = type(model).__name__ + "_custom.csv"
    target = os.path.join(path, filename)
    write_topology(model, target, input_size=tuple(input_dim)[1:], include_linear=include_lin)
    return target


def load_model(spec):
    """
    The model named by `spec`: a torchvision model name such as "resnet18" (created
    without downloading weights), or "package.module:name" for your own model, where
    name is a torch.nn.Module, or a class or function that returns one when called
    without arguments.
    """
    torch = _torch()
    if ":" in spec:
        module_name, attribute = spec.split(":", 1)
        sys.path.insert(0, os.getcwd())
        try:
            target = getattr(importlib.import_module(module_name), attribute)
        finally:
            sys.path.pop(0)
        model = target if isinstance(target, torch.nn.Module) else target()
    else:
        try:
            from torchvision import models  # pylint: disable=import-outside-toplevel
        except ImportError as error:
            raise ImportError("torchvision is needed to create a model by name "
                              f"(pip install -r requirements-torch.txt): {error}") from error
        try:
            model = models.get_model(spec, weights=None)
        except (KeyError, ValueError) as error:
            raise ValueError(f"'{spec}' is not a torchvision model. Give a torchvision model "
                             "name (for example resnet18) or package.module:name for your "
                             "own model.") from error
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"'{spec}' gave a {type(model).__name__}, not a torch.nn.Module")
    return model


def main(argv=None):
    """Command line: write the topology file of a model."""
    parser = argparse.ArgumentParser(
        description="Create a SCALE-Sim topology file from a PyTorch model.",
        epilog="Example: python3 -m scalesim.torch_to_topo resnet18 -p topologies/custom")
    parser.add_argument('model', type=str,
                        help="A torchvision model name (for example resnet18), or "
                             "package.module:name for your own torch.nn.Module")
    parser.add_argument('-p', metavar='directory', type=str, default='./topologies/custom',
                        help="Directory to write the topology file to "
                             "(default: ./topologies/custom)")
    parser.add_argument('-f', metavar='file name', type=str, default='',
                        help="Name of the topology file (default: <model>.csv)")
    parser.add_argument('-s', '--input-size', metavar='C,H,W', type=str, default='3,224,224',
                        help="Shape of one input without the batch dimension "
                             "(default: 3,224,224)")
    parser.add_argument('--conv-only', action='store_true',
                        help="Write the convolutions only: leave out the fully connected "
                             "layers and the matrix multiplications")
    args = parser.parse_args(argv)

    try:
        input_size = tuple(int(dim) for dim in args.input_size.split(','))
    except ValueError:
        parser.error(f"--input-size takes whole numbers separated by commas, not "
                     f"'{args.input_size}'")
    file_name = args.f or args.model.replace(':', '_').replace('.', '_') + '.csv'
    target = os.path.join(args.p, file_name)

    try:
        model = load_model(args.model)
        count, not_converted = write_topology(model, target, input_size=input_size,
                                              include_linear=not args.conv_only)
    except (ImportError, ValueError, TypeError, AttributeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(f"Wrote {count} layers to {target}")
    for kind, number in sorted(not_converted.items()):
        print(f"Not converted: {number} x {kind} (the topology format cannot express it)")
    print(f"Run it with: python3 -m scalesim.scale -t {target} -c <config file>")
    return 0


if __name__ == '__main__':
    sys.exit(main())
