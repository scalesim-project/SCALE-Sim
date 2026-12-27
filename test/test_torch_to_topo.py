"""
PyTorch model to SCALE-Sim topology file (scalesim/torch_to_topo.py).

Issue #64, asked by farabimahmud: "How to generate ScaleSim topology file from PyTorch
nn.module?". The converter started as pull request #131 by Suyash20012000.

These tests need PyTorch (requirements-torch.txt). Without it they are skipped, except
where SCALESIM_REQUIRED_FEATURES lists "torch" (the CI job). The tests that create a model
by name also need torchvision.
"""

import importlib.util
import os
import subprocess
import sys

import pytest

import sim_harness as harness
from scalesim import torch_to_topo
from scalesim.topology_utils import topologies


def need(*packages):
    missing = [name for name in packages if importlib.util.find_spec(name) is None]
    harness.require_feature("torch", not missing, "pip install -r requirements-torch.txt "
                            f"(missing: {', '.join(missing)})")


def small_net():
    """Convolutions with padding and stride, a depthwise and a grouped convolution, and
    two fully connected layers, on a 3 x 16 x 16 input."""
    from torch import nn

    class SmallNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 8, 3, padding=1)                 # 16x16 -> 16x16
            self.conv2 = nn.Conv2d(8, 16, 5, stride=2, padding=2)      # 16x16 -> 8x8
            self.depthwise = nn.Conv2d(16, 16, 3, padding=1, groups=16)
            self.grouped = nn.Conv2d(16, 32, 3, padding=1, groups=4)
            self.norm = nn.BatchNorm2d(32)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc1 = nn.Linear(32, 10)
            self.fc2 = nn.Linear(10, 4)

        def forward(self, x):
            x = nn.functional.relu(self.conv1(x))
            x = self.grouped(self.depthwise(self.conv2(x)))
            x = self.pool(self.norm(x)).flatten(1)
            return self.fc2(self.fc1(x))

    return SmallNet()


SMALL_NET_ROWS = [
    ["conv1", 18, 18, 3, 3, 3, 8, 1],          # 16 + 2 x 1 padding
    ["conv2", 19, 19, 5, 5, 8, 16, 2],         # reads 19 of the 20 padded rows and columns
    ["DP_depthwise", 10, 10, 3, 3, 16, 1, 1],
    ["grouped_group0", 10, 10, 3, 3, 4, 8, 1],
    ["grouped_group1", 10, 10, 3, 3, 4, 8, 1],
    ["grouped_group2", 10, 10, 3, 3, 4, 8, 1],
    ["grouped_group3", 10, 10, 3, 3, 4, 8, 1],
    ["fc1", 1, 1, 1, 1, 32, 10, 1],
    ["fc2", 1, 1, 1, 1, 10, 4, 1],
]


def pytorch_macs(model, example):
    """Multiply-accumulate operations of the model's convolutions and fully connected
    layers, counted from the PyTorch modules themselves."""
    import torch
    from torch import nn
    total, handles = [0], []

    def count(module, inputs, output):
        if isinstance(module, nn.Linear):
            positions = inputs[0].numel() // (inputs[0].shape[0] * module.in_features)
            total[0] += positions * module.in_features * module.out_features
        else:
            positions = output.numel() // (output.shape[0] * module.out_channels)
            window = module.in_channels // module.groups
            for size in module.kernel_size:
                window *= size
            total[0] += positions * window * module.out_channels

    for module in model.modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            handles.append(module.register_forward_hook(count))
    model.eval()
    with torch.no_grad():
        model(example)
    for handle in handles:
        handle.remove()
    return total[0]


def scalesim_layers(path):
    """[(name, ofmap height, ofmap width, MACs)] as SCALE-Sim computes them for the file."""
    topo = topologies()
    topo.load_arrays(topofile=str(path))
    topo.topo_calc_hyperparams()
    return [(row[0], calc[0], calc[1], calc[2])
            for row, calc in zip(topo.topo_arrays, topo.layers_calculated_hyperparams)]


# ---- Rows ------------------------------------------------------------------------------------

def test_each_layer_becomes_a_row():
    """Convolutions and fully connected layers become rows, in the order they run.

    The IFMAP size includes the padding the layer reads. Activations, normalization and
    pooling are not rows.
    """
    need("torch")
    rows, not_converted = torch_to_topo.model_to_rows(small_net(), input_size=(3, 16, 16))
    assert rows == SMALL_NET_ROWS
    assert not_converted == {}


def test_scalesim_computes_the_pytorch_output_sizes_and_macs(tmp_path):
    """SCALE-Sim derives the PyTorch output size and MAC count from every written row."""
    need("torch")
    import torch
    model = small_net()
    count, _ = torch_to_topo.write_topology(model, tmp_path / "small.csv", input_size=(3, 16, 16))
    assert count == len(SMALL_NET_ROWS)

    layers = scalesim_layers(tmp_path / "small.csv")
    sizes = [(name, height, width) for name, height, width, _ in layers]
    assert sizes[:2] == [("conv1", 16, 16), ("conv2", 8, 8)]
    assert sizes[2] == ("DP_depthwise", 8, 8)
    assert sizes[3:7] == [(f"grouped_group{group}", 8, 8) for group in range(4)]
    assert sizes[7:] == [("fc1", 1, 1), ("fc2", 1, 1)]
    assert sum(macs for *_, macs in layers) == pytorch_macs(model, torch.zeros(1, 3, 16, 16))


def test_generated_topology_runs_in_scalesim(tmp_path):
    """The written file simulates, and every layer does exactly its MACs."""
    need("torch")
    torch_to_topo.write_topology(small_net(), tmp_path / "small.csv", input_size=(3, 16, 16))
    case = harness.SimCase(name="torch-small", config="test/data/base.cfg",
                           topology=str(tmp_path / "small.csv"))
    result = harness.run_case(case, tmp_path / "run", save_traces=False)
    compute = result.records("COMPUTE_REPORT.csv")
    layers = harness.topology_layers(case)
    assert len(compute) == len(layers) == len(SMALL_NET_ROWS)
    pes = 8 * 4  # the array of test/data/base.cfg
    for row, layer in zip(compute, layers):
        done = row["Overall Util %"] / 100 * row["Total Cycles"] * pes
        assert done == pytest.approx(layer.macs, rel=1e-9), f"{layer.name}: {row}"


def test_linear_on_a_sequence_and_conv1d():
    """A Linear layer applied to a sequence has one IFMAP row per position; a Conv1d is a
    convolution over a column."""
    need("torch")
    import torch
    from torch import nn

    class Sequence(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(4, 6, 3, stride=2, padding=1)   # length 20 -> 10
            self.proj = nn.Linear(6, 12)

        def forward(self, x):
            return self.proj(self.conv(x).transpose(1, 2))        # 10 positions x 6 features

    model = Sequence()
    rows, _ = torch_to_topo.model_to_rows(model, example_input=torch.zeros(1, 4, 20))
    assert rows == [["conv", 21, 1, 3, 1, 4, 6, 2], ["proj", 10, 1, 1, 1, 6, 12, 1]]


def test_a_layer_that_runs_twice_is_written_twice():
    need("torch")
    from torch import nn

    class Twice(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(4, 4, 3, padding=1)

        def forward(self, x):
            return self.conv(self.conv(x))

    rows, _ = torch_to_topo.model_to_rows(Twice(), input_size=(4, 8, 8))
    assert [row[0] for row in rows] == ["conv", "conv_2"]


def test_only_depthwise_rows_carry_the_depthwise_marker(tmp_path):
    """SCALE-Sim treats any layer whose name contains "DP" as depthwise, so an ordinary
    layer that happens to be named that way is renamed."""
    need("torch")
    from torch import nn

    class Named(nn.Module):
        def __init__(self):
            super().__init__()
            self.DPhead = nn.Conv2d(4, 8, 3)

        def forward(self, x):
            return self.DPhead(x)

    torch_to_topo.write_topology(Named(), tmp_path / "named.csv", input_size=(4, 8, 8))
    assert scalesim_layers(tmp_path / "named.csv") == [("Dphead", 6, 6, 6 * 6 * 3 * 3 * 4 * 8)]


# ---- Operations called as functions ----------------------------------------------------------

def test_functions_and_operators_are_written_like_layers():
    """Convolutions, fully connected layers and matrix multiplications are rows however the
    model calls them: as torch.nn layers, as functions or with the @ operator.

    A row is named after the module the call is made in, followed by the operation.
    """
    need("torch")
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(8, 3, 3, 3))
            self.depthwise = nn.Parameter(torch.zeros(8, 1, 3, 3))
            self.project = nn.Parameter(torch.zeros(5, 8))

        def forward(self, x):
            x = F.conv2d(x, self.weight, padding=1)                       # 6x6 -> 6x6
            x = F.conv2d(x, self.depthwise, stride=2, padding=1, groups=8)  # 6x6 -> 3x3
            tokens = x.flatten(2).transpose(1, 2)                         # 9 positions x 8
            scores = tokens @ tokens.transpose(1, 2)                      # (9x8) x (8x9)
            mixed = torch.matmul(scores, tokens)                          # (9x9) x (9x8)
            mixed = torch.bmm(mixed, mixed.transpose(1, 2)).matmul(tokens)  # two more
            return F.linear(mixed, self.project)                          # 9 positions, 8 -> 5

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = Block()

        def forward(self, x):
            return self.block(x)

    rows, not_converted = torch_to_topo.model_to_rows(Net(), input_size=(3, 6, 6))
    assert rows == [
        ["block.conv2d", 8, 8, 3, 3, 3, 8, 1],
        ["DP_block.conv2d", 7, 7, 3, 3, 8, 1, 2],     # depthwise
        ["block.matmul", 9, 1, 1, 1, 8, 9, 1],
        ["block.matmul_2", 9, 1, 1, 1, 9, 8, 1],
        ["block.matmul_3", 9, 1, 1, 1, 8, 9, 1],
        ["block.matmul_4", 9, 1, 1, 1, 9, 8, 1],
        ["block.linear", 9, 1, 1, 1, 8, 5, 1],
    ]
    assert not_converted == {}

    conv_only, _ = torch_to_topo.model_to_rows(Net(), input_size=(3, 6, 6), include_linear=False)
    assert [row[0] for row in conv_only] == ["block.conv2d", "DP_block.conv2d"]


def test_pytorch_is_left_as_it_was_after_a_conversion():
    """Recording changes nothing for code that runs after the conversion."""
    need("torch")
    import torch
    before = (torch.matmul, torch.nn.functional.conv2d, torch.nn.functional.linear,
              torch.Tensor.matmul, torch.Tensor.__matmul__,
              torch.backends.mha.get_fastpath_enabled())
    torch_to_topo.model_to_rows(small_net(), input_size=(3, 16, 16))
    with pytest.raises(torch_to_topo.ConversionError):
        torch_to_topo.model_to_rows(torch.nn.Conv2d(3, 4, 3, stride=(2, 1)), input_size=(3, 16, 16))
    after = (torch.matmul, torch.nn.functional.conv2d, torch.nn.functional.linear,
             torch.Tensor.matmul, torch.Tensor.__matmul__,
             torch.backends.mha.get_fastpath_enabled())
    assert after == before
    assert "__matmul__" not in torch.Tensor.__dict__


@pytest.mark.parametrize("need_weights", [False, True])
def test_attention_is_written_as_its_multiplications(need_weights):
    """nn.MultiheadAttention: the input projection, two multiplications per head (query x
    key, then weights x value) and the output projection.

    Both ways PyTorch computes attention, with and without returning the weights, give the
    same rows. 5 positions, 16 features, 4 heads of 4 features.
    """
    need("torch")
    import torch
    from torch import nn

    class Attend(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.MultiheadAttention(16, 4, batch_first=True)

        def forward(self, x):
            return self.attn(x, x, x, need_weights=need_weights)[0]

    rows, not_converted = torch_to_topo.model_to_rows(Attend(), example_input=torch.zeros(1, 5, 16))
    assert not_converted == {}
    assert [row[1:] for row in rows] == (
        [[5, 1, 1, 1, 16, 48, 1]]                   # one projection to query, key and value
        + [[5, 1, 1, 1, 4, 5, 1]] * 4               # per head: (5 x 4) x (4 x 5)
        + [[5, 1, 1, 1, 5, 4, 1]] * 4               # per head: (5 x 5) x (5 x 4)
        + [[5, 1, 1, 1, 16, 16, 1]])                # output projection
    assert all(row[0].startswith("attn.") for row in rows)


def test_grouped_query_attention():
    """Llama 3 and other models let several query heads share a key head and a value head.

    With enable_gqa=True PyTorch repeats the shared heads itself, so the converter sees fewer key
    heads than query heads. The rows are the same as with repeated heads: two multiplications per
    query head. 5 positions, 4 query heads and 2 key heads of 8 features.
    """
    need("torch")
    import torch
    from torch import nn

    class Attend(nn.Module):
        def __init__(self, repeat):
            super().__init__()
            self.repeat = repeat

        def forward(self, x):
            shared = x[:, :2]
            if self.repeat:
                shared = shared.repeat_interleave(2, dim=1)
                return nn.functional.scaled_dot_product_attention(x, shared, shared)
            return nn.functional.scaled_dot_product_attention(x, shared, shared, enable_gqa=True)

    heads = torch.zeros(1, 4, 5, 8)
    grouped, not_converted = torch_to_topo.model_to_rows(Attend(False), example_input=heads)
    repeated, _ = torch_to_topo.model_to_rows(Attend(True), example_input=heads)
    assert not_converted == {}
    assert [row[1:] for row in grouped] == ([[5, 1, 1, 1, 8, 5, 1]] * 4     # query x key^T
                                            + [[5, 1, 1, 1, 5, 8, 1]] * 4)  # weights x value
    assert grouped == repeated


def test_vision_transformer_by_name(tmp_path):
    """ViT-B/16: the patch convolution, 12 blocks of attention and MLP, and the classifier.

    197 tokens of 768 features, 12 heads of 64. The MAC count is worked out by hand here.
    """
    need("torch", "torchvision")
    completed = run_cli(["vit_b_16", "-p", str(tmp_path)], tmp_path)
    assert completed.returncode == 0, completed.stderr
    rows_per_block = 1 + 2 * 12 + 1 + 2             # projection, attention, projection, MLP
    assert f"Wrote {1 + 12 * rows_per_block + 1} layers to" in completed.stdout
    assert "Not converted" not in completed.stdout

    tokens, width, heads, mlp = 197, 768, 12, 3072
    block = (tokens * width * 3 * width                      # input projection
             + 2 * heads * tokens * (width // heads) * tokens   # two multiplications per head
             + tokens * width * width                        # output projection
             + 2 * tokens * width * mlp)                     # MLP up and down
    expected = 14 * 14 * (16 * 16 * 3) * width + 12 * block + width * 1000
    layers = scalesim_layers(tmp_path / "vit_b_16.csv")
    assert sum(macs for *_, macs in layers) == expected


# ---- What cannot be converted ----------------------------------------------------------------

def test_unequal_strides_are_rejected_by_name():
    need("torch")
    from torch import nn
    model = nn.Sequential(nn.Conv2d(3, 4, 3, stride=(2, 1)))
    with pytest.raises(torch_to_topo.ConversionError) as failure:
        torch_to_topo.model_to_rows(model, input_size=(3, 16, 16))
    assert "Layer '0' has stride (2, 1)" in str(failure.value)


def test_layers_the_format_cannot_express_are_reported(tmp_path):
    """A transposed convolution is not written, and the caller is told so. So are recurrent
    layers and einsum."""
    need("torch")
    from torch import nn
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.ConvTranspose2d(4, 4, 2, stride=2))
    count, not_converted = torch_to_topo.write_topology(model, tmp_path / "t.csv",
                                                        input_size=(3, 8, 8))
    assert (count, not_converted) == (1, {"conv_transpose2d": 1})

    import torch

    class Other(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(8, 4, batch_first=True)

        def forward(self, x):
            return torch.einsum("bij,bkj->bik", x, x) + self.rnn(x)[0].sum()

    rows, not_converted = torch_to_topo.model_to_rows(Other(), example_input=torch.zeros(1, 5, 8))
    assert (rows, not_converted) == ([], {"LSTM": 1, "einsum": 1})

    with pytest.raises(torch_to_topo.ConversionError, match="nothing to write"):
        torch_to_topo.write_topology(nn.Sequential(nn.ReLU()), tmp_path / "empty.csv",
                                     input_size=(3, 8, 8))


# ---- The function of pull request #131 -------------------------------------------------------

def test_create_conv_topo_writes_the_convolutions(tmp_path):
    """create_conv_topo(model, path, filename, input_dim, include_lin) keeps working."""
    need("torch")
    written = torch_to_topo.create_conv_topo(small_net(), path=str(tmp_path / "custom"),
                                             input_dim=(1, 3, 16, 16))
    assert written == os.path.join(str(tmp_path / "custom"), "SmallNet_custom.csv")
    names = [name for name, *_ in scalesim_layers(written)]
    assert "fc1" not in names and names[:2] == ["conv1", "conv2"]

    with_linear = torch_to_topo.create_conv_topo(small_net(), path=str(tmp_path / "custom"),
                                                 filename="all.csv", input_dim=(1, 3, 16, 16),
                                                 include_lin=True)
    assert [name for name, *_ in scalesim_layers(with_linear)][-2:] == ["fc1", "fc2"]


# ---- Command line ----------------------------------------------------------------------------

def run_cli(arguments, cwd):
    return subprocess.run([sys.executable, "-m", "scalesim.torch_to_topo", *arguments], cwd=cwd,
                          capture_output=True, text=True, timeout=600, check=False,
                          env={**os.environ, "PYTHONPATH": str(harness.REPO_ROOT)})


def test_command_line_with_your_own_model(tmp_path):
    """package.module:name converts a model defined in your own file."""
    need("torch")
    (tmp_path / "my_models.py").write_text(
        "from torch import nn\n\n\n"
        "class Tiny(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.conv = nn.Conv2d(3, 4, 3, padding=1)\n"
        "        self.fc = nn.Linear(4 * 8 * 8, 5)\n\n"
        "    def forward(self, x):\n"
        "        return self.fc(self.conv(x).flatten(1))\n")
    completed = run_cli(["my_models:Tiny", "-p", "out", "-f", "tiny.csv", "-s", "3,8,8"],
                        tmp_path)
    assert completed.returncode == 0, completed.stderr
    assert "Wrote 2 layers to" in completed.stdout
    assert scalesim_layers(tmp_path / "out" / "tiny.csv") == [
        ("conv", 8, 8, 8 * 8 * 3 * 3 * 3 * 4), ("fc", 1, 1, 256 * 5)]

    conv_only = run_cli(["my_models:Tiny", "-p", "out", "-f", "conv.csv", "-s", "3,8,8",
                         "--conv-only"], tmp_path)
    assert conv_only.returncode == 0 and "Wrote 1 layers to" in conv_only.stdout


@pytest.mark.parametrize("name, rows", [("alexnet", 8), ("resnet18", 21), ("mobilenet_v2", 53)])
def test_torchvision_models_by_name(tmp_path, name, rows):
    """A torchvision model, named on the command line, converts without downloading weights
    and has the MAC count of the PyTorch model."""
    need("torch", "torchvision")
    import torch
    completed = run_cli([name, "-p", str(tmp_path)], tmp_path)
    assert completed.returncode == 0, completed.stderr
    assert f"Wrote {rows} layers to" in completed.stdout

    layers = scalesim_layers(tmp_path / f"{name}.csv")
    model = torch_to_topo.load_model(name)
    assert sum(macs for *_, macs in layers) == pytorch_macs(model, torch.zeros(1, 3, 224, 224))


def test_unknown_model_name_is_an_error(tmp_path):
    need("torch", "torchvision")
    completed = run_cli(["not_a_model", "-p", str(tmp_path)], tmp_path)
    assert completed.returncode == 1
    assert "'not_a_model' is not a torchvision model" in completed.stderr


# ---- One command: scalesim.scale --pytorch <model> --------------------------------------------------

def run_simulator(arguments, cwd):
    return subprocess.run([sys.executable, "-m", "scalesim.scale", *arguments], cwd=cwd,
                          capture_output=True, text=True, timeout=900, check=False,
                          env={**os.environ, "PYTHONPATH": str(harness.REPO_ROOT),
                               "TQDM_DISABLE": "1"})


def test_simulator_runs_your_own_model_in_one_command(tmp_path):
    """python3 -m scalesim.scale --pytorch package.module:name converts and simulates the model.

    The topology file is written to the log dir, next to the run's reports.
    """
    need("torch")
    (tmp_path / "my_models.py").write_text(
        "from torch import nn\n\n\n"
        "class Tiny(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.conv = nn.Conv2d(3, 4, 3, padding=1)\n"
        "        self.fc = nn.Linear(4 * 8 * 8, 5)\n\n"
        "    def forward(self, x):\n"
        "        return self.fc(self.conv(x).flatten(1))\n")
    config = tmp_path / "run.cfg"
    config.write_text((harness.REPO_ROOT / "test/data/base.cfg").read_text()
                      .replace("run_name = base", "run_name = one_command"))
    completed = run_simulator(["--pytorch", "my_models:Tiny", "--input-size", "3,8,8",
                               "-c", str(config), "-p", "out"], tmp_path)
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert "PyTorch model 'my_models:Tiny': wrote 2 layers to" in completed.stdout
    assert scalesim_layers(tmp_path / "out" / "my_models_Tiny_topology.csv") == [
        ("conv", 8, 8, 8 * 8 * 3 * 3 * 3 * 4), ("fc", 1, 1, 256 * 5)]
    compute = harness.read_report(tmp_path / "out" / "one_command" / "COMPUTE_REPORT.csv")
    assert len(compute.rows) == 2


def test_simulator_runs_a_torchvision_model_by_name(tmp_path):
    """python3 -m scalesim.scale --pytorch resnet18 simulates all 21 layers (in bypass mode,
    which is quick)."""
    need("torch", "torchvision")
    completed = run_simulator(["--pytorch", "resnet18", "-b", "-p", str(tmp_path / "out"),
                               "-c", str(harness.REPO_ROOT / "configs/scale.cfg")], tmp_path)
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert "PyTorch model 'resnet18': wrote 21 layers to" in completed.stdout
    reports = list((tmp_path / "out").glob("*/COMPUTE_REPORT.csv"))
    assert len(reports) == 1 and len(harness.read_report(reports[0]).rows) == 21


def test_a_model_and_a_topology_file_together_are_rejected(tmp_path):
    completed = run_simulator(["--pytorch", "resnet18", "-t", "some.csv"], tmp_path)
    assert completed.returncode == 2
    assert "give a topology file (-t) or a PyTorch model (--pytorch), not both" in completed.stderr


def test_simulator_without_pytorch_gives_install_instructions(monkeypatch, capsys, tmp_path):
    """--pytorch without PyTorch says what to install. (Runs without PyTorch as well.)"""
    from scalesim import scale
    monkeypatch.setitem(sys.modules, "torch", None)   # makes "import torch" fail
    with pytest.raises(SystemExit) as stopped:
        scale.main(["--pytorch", "resnet18", "-p", str(tmp_path)])
    assert stopped.value.code == 1
    assert "pip install -r requirements-torch.txt" in capsys.readouterr().err


def test_missing_pytorch_gives_install_instructions(monkeypatch, capsys):
    """Without PyTorch the tool says what to install. (Runs without PyTorch as well.)"""
    monkeypatch.setitem(sys.modules, "torch", None)   # makes "import torch" fail
    assert torch_to_topo.main(["resnet18"]) == 1
    assert "pip install -r requirements-torch.txt" in capsys.readouterr().err
