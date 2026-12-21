"""
Create a SCALE-Sim topology file from a PyTorch model.

    python3 -m scalesim.torch_to_topo -m resnet18 -p topologies/custom -f resnet18.csv
    python3 -m scalesim.scale -t topologies/custom/resnet18.csv -c configs/scale.cfg

or, from Python, for any torch.nn.Module:

    from scalesim.torch_to_topo import write_topology
    write_topology(model, "my_model.csv", input_size=(3, 224, 224))

The model is run once on an input of batch size 1. Every convolution (Conv1d, Conv2d) and
fully connected layer (Linear) that runs becomes one row of the topology file, in the
order in which the layers run:

- The IFMAP size of a row is the size the layer reads to produce its output, which
  includes padding: SCALE-Sim's convolution has no padding, so a 3x3 convolution with
  padding 1 on a 56x56 input is written with a 58x58 IFMAP. The output size and the
  number of multiply-accumulate operations of each row are those of the PyTorch layer.
- A Linear layer is a 1x1 convolution: channels = in_features, filters = out_features.
  Applied to a sequence, each position is one row of the IFMAP.
- A depthwise convolution uses SCALE-Sim's "DP" naming: SCALE-Sim simulates it as one
  layer per channel. Other grouped convolutions are written as one row per group.

Layers that do no convolution or matrix multiplication (activations, pooling,
normalization) are not part of a SCALE-Sim topology. Layers that SCALE-Sim's topology
format cannot express are listed when the file is written, not left out silently.

PyTorch is needed only for this conversion (pip install -r requirements-torch.txt).
"""

import argparse
import importlib
import os
import sys

HEADER = ("Layer name, IFMAP Height, IFMAP Width, Filter Height, Filter Width, Channels, "
          "Num Filter, Strides,")

# Marker in a layer name that makes SCALE-Sim treat the row as a depthwise convolution
# (scalesim/topology_utils.py)
DEPTHWISE_MARK = "DP"

INSTALL_HINT = "PyTorch is needed for this: pip install -r requirements-torch.txt"


class ConversionError(ValueError):
    """The model has a layer that cannot be written as a SCALE-Sim topology row."""


def _torch():
    try:
        import torch  # pylint: disable=import-outside-toplevel
    except ImportError as error:
        raise ImportError(f"{INSTALL_HINT} ({error})") from error
    return torch


def _row_name(name, taken, depthwise=False):
    """A unique layer name without characters that the topology file cannot hold."""
    name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name) or "layer"
    # Only a depthwise row may carry the depthwise marker
    name = name.replace(DEPTHWISE_MARK, DEPTHWISE_MARK.capitalize())
    if depthwise:
        name = DEPTHWISE_MARK + "_" + name
    unique, count = name, 1
    while unique in taken:
        count += 1
        unique = f"{name}_{count}"
    taken.add(unique)
    return unique


def _conv_rows(name, module, output_shape, taken):
    """Topology rows of one call of a Conv1d or Conv2d layer."""
    kernel = list(module.kernel_size)
    stride = list(module.stride)
    out_size = list(output_shape[2:])
    if len(kernel) == 1:                     # Conv1d: a column of height L
        kernel, stride, out_size = kernel + [1], stride + [stride[0]], out_size + [1]

    # SCALE-Sim has one stride for both directions. A direction with a single output
    # position takes no stride at all, so it can use the other direction's value.
    if out_size[0] == 1:
        stride[0] = stride[1]
    if out_size[1] == 1:
        stride[1] = stride[0]
    if stride[0] != stride[1]:
        raise ConversionError(
            f"Layer '{name}' has stride {tuple(module.stride)}. A SCALE-Sim topology has one "
            "stride for both directions.")

    # The size the layer reads to produce its output (the input plus padding):
    # SCALE-Sim computes ceil((ifmap - filter + stride) / stride) output positions.
    ifmap = [(out_size[i] - 1) * stride[i] + kernel[i] for i in (0, 1)]

    groups = module.groups
    channels = module.in_channels // groups
    filters = module.out_channels // groups
    if groups == 1:
        return [[_row_name(name, taken), *ifmap, *kernel, channels, filters, stride[0]]]
    if channels == 1:
        # Depthwise: SCALE-Sim expands this row into one layer per channel, each with
        # one channel and 'filters' filters.
        return [[_row_name(name, taken, depthwise=True), *ifmap, *kernel, groups, filters,
                 stride[0]]]
    return [[_row_name(f"{name}_group{group}", taken), *ifmap, *kernel, channels, filters,
             stride[0]] for group in range(groups)]


def _linear_row(name, module, input_shape, taken):
    """Topology row of one call of a Linear layer: a 1x1 convolution."""
    positions = 1
    for dim in list(input_shape)[1:-1]:      # e.g. the tokens of a sequence
        positions *= int(dim)
    return [_row_name(name, taken), positions, 1, 1, 1, module.in_features,
            module.out_features, 1]


def model_to_rows(model, input_size=(3, 224, 224), include_linear=True, example_input=None):
    """
    Run `model` once and return its layers as topology rows.

    Args:
        model: a torch.nn.Module.
        input_size: shape of one input without the batch dimension, e.g. (3, 224, 224).
        include_linear: also write Linear layers (as 1x1 convolutions).
        example_input: a tensor, or a tuple of tensors, to call the model with in place
                       of a zero tensor of `input_size`. Use it for models that take
                       several inputs or integer inputs.

    Returns:
        (rows, not_converted): rows are lists [name, IFMAP height, IFMAP width, filter
        height, filter width, channels, filters, stride]; not_converted maps the class
        name of layers that could not be written to how many the model has.

    Raises:
        ConversionError: a layer cannot be expressed in the topology format.
    """
    torch = _torch()
    nn = torch.nn

    names = {module: name for name, module in model.named_modules()}
    rows, taken, handles = [], set(), []

    def on_conv(module, _inputs, output):
        rows.extend(_conv_rows(names.get(module) or type(module).__name__, module,
                               output.shape, taken))

    def on_linear(module, inputs, _output):
        rows.append(_linear_row(names.get(module) or type(module).__name__, module,
                                inputs[0].shape, taken))

    # Layers with weights that multiply but that the topology format cannot express
    unsupported = (nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d,
                   nn.RNNBase, nn.MultiheadAttention, nn.Bilinear)
    not_converted = {}
    for module in model.modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d)) and not isinstance(module, unsupported):
            handles.append(module.register_forward_hook(on_conv))
        elif isinstance(module, nn.Linear):
            if include_linear:
                handles.append(module.register_forward_hook(on_linear))
        elif isinstance(module, unsupported):
            kind = type(module).__name__
            not_converted[kind] = not_converted.get(kind, 0) + 1

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            if example_input is None:
                model(torch.zeros(1, *input_size))
            elif isinstance(example_input, (tuple, list)):
                model(*example_input)
            else:
                model(example_input)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    return rows, not_converted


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
        raise ConversionError("The model ran no Conv1d, Conv2d or Linear layer, so there is "
                              "nothing to write.")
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
    if filename == "":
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
        epilog="Example: python3 -m scalesim.torch_to_topo -m resnet18 -p topologies/custom")
    parser.add_argument('-m', metavar='model', type=str, required=True,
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
                        help="Leave out the fully connected (Linear) layers")
    args = parser.parse_args(argv)

    try:
        input_size = tuple(int(dim) for dim in args.input_size.split(','))
    except ValueError:
        parser.error(f"--input-size takes whole numbers separated by commas, not "
                     f"'{args.input_size}'")
    file_name = args.f or args.m.replace(':', '_').replace('.', '_') + '.csv'
    target = os.path.join(args.p, file_name)

    try:
        model = load_model(args.m)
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
