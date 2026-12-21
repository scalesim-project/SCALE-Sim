"""
Operator latency models stored as plain NumPy arrays.

The per-operator latency models (one per StableHLO operator and TPU generation, under
``ml_model/<generation>/``) are gradient-boosted regression trees fitted with
scikit-learn. They are stored as ``.npz`` files that hold only NumPy arrays and are
evaluated here with NumPy. Using the models therefore needs no scikit-learn at all, and
a model file keeps working whatever scikit-learn version is installed.

scikit-learn is needed only to fit new models (``ml_model/op_calibration.py``), which
writes them in this format with :meth:`OpLatencyModel.from_sklearn`.
"""

import json
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
MODEL_SUFFIX = ".npz"
MODEL_ROOT = Path(__file__).parent / "ml_model"

# Features the shipped models take, all derived from the shape of the operator's first
# input (see shape_features).
SHAPE_FEATURES = ("d0", "d1", "d2", "size", "log2_size")

# One entry per tree node, all trees of a model stored back to back.
_NODE_ARRAYS = ("feature", "threshold", "missing_go_to_left", "left", "right",
                "is_leaf", "value")


def shape_to_3d(shape):
    """
    Turn a tensor shape of any rank into the (d0, d1, d2) the models take: shorter shapes
    are padded with 1s, dimensions beyond the third are multiplied into d2.
    """
    dims = [int(d) for d in shape]
    if len(dims) > 3:
        dims = dims[:2] + [int(np.prod(dims[2:]))]
    dims += [1] * (3 - len(dims))
    return tuple(dims)


def shape_features(shape):
    """The model features of a tensor shape, as a dict keyed by SHAPE_FEATURES."""
    d0, d1, d2 = shape_to_3d(shape)
    size = d0 * d1 * d2
    return {"d0": d0, "d1": d1, "d2": d2, "size": size,
            # float32 on purpose: the models were fitted on this feature in float32
            "log2_size": np.float32(np.log2(max(size, 1)))}


class OpLatencyModel:
    """
    Latency model of one operator: ``baseline + sum of regression trees``.

    A model with no trees predicts the constant ``baseline`` (used for operators whose
    latency does not depend on the shape, such as reshape).

    Attributes:
        op_name:  operator the model is for, e.g. ``"add"``.
        features: names of the input features, in the column order ``predict`` expects.
        metadata: free-form training information (validation error, rows, ...).
    """

    def __init__(self, op_name, features, baseline, tree_start=None, nodes=None,
                 metadata=None):
        self.op_name = str(op_name)
        self.features = [str(name) for name in features]
        self.baseline = float(baseline)
        self.metadata = dict(metadata or {})

        if tree_start is None:
            tree_start = np.zeros(1, dtype=np.int64)
            nodes = {
                "feature": np.zeros(0, dtype=np.int64),
                "threshold": np.zeros(0, dtype=np.float64),
                "missing_go_to_left": np.zeros(0, dtype=bool),
                "left": np.zeros(0, dtype=np.int64),
                "right": np.zeros(0, dtype=np.int64),
                "is_leaf": np.zeros(0, dtype=bool),
                "value": np.zeros(0, dtype=np.float64),
            }

        # tree_start[i] is the index of tree i's root; the last entry is the node count.
        self.tree_start = np.asarray(tree_start, dtype=np.int64)
        self.feature = np.asarray(nodes["feature"], dtype=np.int64)
        self.threshold = np.asarray(nodes["threshold"], dtype=np.float64)
        self.missing_go_to_left = np.asarray(nodes["missing_go_to_left"], dtype=bool)
        self.left = np.asarray(nodes["left"], dtype=np.int64)
        self.right = np.asarray(nodes["right"], dtype=np.int64)
        self.is_leaf = np.asarray(nodes["is_leaf"], dtype=bool)
        self.value = np.asarray(nodes["value"], dtype=np.float64)
        self._check()

    @property
    def num_trees(self):
        """Number of regression trees in the model."""
        return len(self.tree_start) - 1

    @property
    def num_nodes(self):
        """Number of tree nodes over all trees."""
        return len(self.value)

    def _check(self):
        """Reject a model whose arrays do not describe valid trees."""
        count = self.num_nodes
        if len(self.tree_start) < 1 or self.tree_start[-1] != count:
            raise ValueError(f"{self.op_name}: tree_start does not match the node count")
        for name in _NODE_ARRAYS:
            if len(getattr(self, name)) != count:
                raise ValueError(f"{self.op_name}: node array '{name}' has the wrong length")
        if count == 0:
            return
        if np.any(np.diff(self.tree_start) <= 0):
            raise ValueError(f"{self.op_name}: a tree has no nodes")
        split = ~self.is_leaf
        for name in ("left", "right"):
            child = getattr(self, name)[split]
            if child.size and (child.min() < 0 or child.max() >= count):
                raise ValueError(f"{self.op_name}: '{name}' points outside the model")
        feature = self.feature[split]
        if feature.size and (feature.min() < 0 or feature.max() >= len(self.features)):
            raise ValueError(f"{self.op_name}: a node tests a feature the model does not have")

    def predict(self, features):
        """
        Predict the latency (in microseconds) for one or more feature rows.

        Args:
            features: array of shape (rows, len(self.features)), or one row, with the
                      columns in the order of ``self.features``.

        Returns:
            NumPy array with one prediction per row.
        """
        rows = np.asarray(features, dtype=np.float64)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        if rows.ndim != 2 or rows.shape[1] != len(self.features):
            raise ValueError(
                f"{self.op_name}: expected {len(self.features)} features per row "
                f"({', '.join(self.features)}), got an array of shape {rows.shape}")

        num_rows = rows.shape[0]
        if self.num_trees == 0:
            return np.full(num_rows, self.baseline)

        # Walk every tree for every row at once: node[r, t] is where row r is in tree t.
        node = np.tile(self.tree_start[:-1], (num_rows, 1))
        row_index = np.arange(num_rows).reshape(-1, 1)
        walking = ~self.is_leaf[node]
        while walking.any():
            x = rows[row_index, self.feature[node]]
            go_left = np.where(np.isnan(x), self.missing_go_to_left[node],
                               x <= self.threshold[node])
            step = np.where(go_left, self.left[node], self.right[node])
            node = np.where(walking, step, node)
            walking = ~self.is_leaf[node]

        # Add the trees one after another, starting from the baseline. This is the order
        # the boosted model is defined in, so the result is the same as scikit-learn's
        # to the last bit.
        terms = np.concatenate(
            [np.full((num_rows, 1), self.baseline), self.value[node]], axis=1)
        return np.cumsum(terms, axis=1)[:, -1]

    def predict_shape(self, shape):
        """Predict the latency (in microseconds) for a first-input tensor of ``shape``."""
        values = shape_features(shape)
        unknown = [name for name in self.features if name not in values]
        if unknown:
            raise ValueError(f"{self.op_name}: the model needs features that a shape does "
                             f"not give: {', '.join(unknown)}")
        return float(self.predict([float(values[name]) for name in self.features])[0])

    def save(self, path):
        """Write the model to ``path`` (.npz with NumPy arrays only)."""
        info = {
            "format_version": FORMAT_VERSION,
            "op_name": self.op_name,
            "features": self.features,
            "metadata": self.metadata,
        }
        np.savez_compressed(
            path,
            info=np.array(json.dumps(info, sort_keys=True)),
            baseline=np.float64(self.baseline),
            tree_start=self.tree_start.astype(np.int32),
            feature=self.feature.astype(np.int16),
            threshold=self.threshold,
            missing_go_to_left=self.missing_go_to_left,
            left=self.left.astype(np.int32),
            right=self.right.astype(np.int32),
            is_leaf=self.is_leaf,
            value=self.value,
        )

    @classmethod
    def load(cls, path):
        """Read a model written by :meth:`save`."""
        # allow_pickle=False: a model file can hold only numbers and text, never code.
        with np.load(Path(path), allow_pickle=False) as data:
            info = json.loads(str(data["info"]))
            if info.get("format_version") != FORMAT_VERSION:
                raise ValueError(
                    f"{path}: model format version {info.get('format_version')} is not "
                    f"supported (this SCALE-Sim reads version {FORMAT_VERSION})")
            return cls(
                op_name=info["op_name"],
                features=info["features"],
                baseline=float(data["baseline"]),
                tree_start=data["tree_start"],
                nodes={name: data[name] for name in _NODE_ARRAYS},
                metadata=info.get("metadata"),
            )

    @classmethod
    def from_sklearn(cls, model, features, op_name, metadata=None):
        """
        Convert a fitted scikit-learn regressor.

        Supported: ``HistGradientBoostingRegressor`` with an identity link (losses
        ``absolute_error``, ``squared_error``, ``quantile``) and numeric features, and
        ``DummyRegressor`` (a constant). This is the only place that touches
        scikit-learn, and it is used only when models are fitted or converted.
        """
        kind = type(model).__name__
        metadata = dict(metadata or {})

        if kind == "DummyRegressor":
            constant = float(np.ravel(model.constant_)[0])
            return cls(op_name, features, constant, metadata=metadata)

        if kind != "HistGradientBoostingRegressor":
            raise TypeError(f"{op_name}: cannot convert a {kind}; expected a "
                            "HistGradientBoostingRegressor or a DummyRegressor")
        if model.loss not in ("absolute_error", "squared_error", "quantile"):
            raise ValueError(f"{op_name}: loss '{model.loss}' is not supported "
                             "(its predictions are not a plain sum of the trees)")
        if getattr(model, "is_categorical_", None) is not None:
            raise ValueError(f"{op_name}: categorical features are not supported")
        if int(getattr(model, "n_features_in_", len(features))) != len(features):
            raise ValueError(f"{op_name}: the model has {model.n_features_in_} features, "
                             f"but {len(features)} feature names were given")

        baseline = float(np.ravel(model._baseline_prediction)[0])  # pylint: disable=protected-access
        nodes = {name: [] for name in _NODE_ARRAYS}
        tree_start = [0]
        for iteration in model._predictors:  # pylint: disable=protected-access
            if len(iteration) != 1:
                raise ValueError(f"{op_name}: expected one tree per boosting iteration")
            tree = iteration[0].nodes
            if "is_categorical" in tree.dtype.names and tree["is_categorical"].any():
                raise ValueError(f"{op_name}: categorical splits are not supported")
            offset = tree_start[-1]
            leaf = tree["is_leaf"].astype(bool)
            own_index = np.arange(len(tree)) + offset
            nodes["is_leaf"].append(leaf)
            nodes["value"].append(tree["value"].astype(np.float64))
            # Leaves test nothing; give their unused fields harmless values.
            nodes["feature"].append(np.where(leaf, 0, tree["feature_idx"]))
            nodes["threshold"].append(np.where(leaf, 0.0, tree["num_threshold"]))
            nodes["missing_go_to_left"].append(
                np.where(leaf, False, tree["missing_go_to_left"].astype(bool)))
            nodes["left"].append(np.where(leaf, own_index, tree["left"] + offset))
            nodes["right"].append(np.where(leaf, own_index, tree["right"] + offset))
            tree_start.append(offset + len(tree))

        return cls(op_name, features, baseline, tree_start=tree_start,
                   nodes={name: np.concatenate(parts) for name, parts in nodes.items()},
                   metadata=metadata)


def load_models(model_dir):
    """
    Load every operator model in ``model_dir``.

    Returns:
        dict mapping the file stem (the operator name, e.g. ``"add"``) to its
        :class:`OpLatencyModel`, in file-name order.

    Raises:
        RuntimeError: if a model file cannot be read, or if the folder holds only
        scikit-learn pickles from an older SCALE-Sim. A model that is skipped quietly
        would make the predicted total too low.
    """
    model_dir = Path(model_dir)
    models = {}
    failed = []
    for path in sorted(model_dir.glob("*" + MODEL_SUFFIX)):
        try:
            models[path.stem] = OpLatencyModel.load(path)
        except Exception as error:  # pylint: disable=broad-exception-caught
            failed.append(f"{path.name}: {type(error).__name__}: {error}")
    if failed:
        raise RuntimeError(
            f"{len(failed)} of {len(failed) + len(models)} operator latency models in "
            f"{model_dir} could not be read (for example {failed[0]})")

    pickles = sorted(p.name for p in model_dir.glob("*.pkl")
                     if p.stem not in models)
    if pickles:
        raise RuntimeError(
            f"{model_dir} holds {len(pickles)} operator latency model(s) saved as "
            f"scikit-learn pickles (for example {pickles[0]}). SCALE-Sim now reads "
            f"models as {MODEL_SUFFIX} files, which do not depend on the scikit-learn "
            "version. Convert them once with: python "
            "scalesim/latency_model/ml_model/op_calibration.py export "
            f"--model-dir {model_dir}")
    return models


def generation_model_dir(generation):
    """Folder of the shipped operator models of a TPU generation ('TPUv4', 'TPUv6e')."""
    return MODEL_ROOT / str(generation).lower()
