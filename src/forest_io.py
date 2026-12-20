"""Lossless storage of fitted binary Gini forests from this study, sklearn 1.8.
As for joblib, open only trusted files. No model is refitted or quantized.
"""

import io
import joblib
import numpy as np
from sklearn.tree._tree import Tree, NODE_DTYPE


def restore(path):
    with np.load(path, allow_pickle=False) as z:
        model = joblib.load(io.BytesIO(z["metadata"].tobytes()))
        counts = z["count"]
        depth = z["depth"]
        feature = z["feature"]
        internal = feature >= 0
        n = np.zeros(len(feature), dtype=NODE_DTYPE)
        n["feature"] = feature
        n["missing_go_to_left"] = z["missing"]
        n["n_node_samples"] = z["samples"]
        n["threshold"] = -2.0
        n["threshold"][internal] = z["threshold"]
        n["left_child"] = n["right_child"] = -1
        idx = np.arange(len(n)) - np.repeat(np.cumsum(counts) - counts, counts)
        n["left_child"][internal] = idx[internal] + 1
        n["right_child"][internal] = idx[internal] + z["delta"]
        c = np.stack([z["c0"], z["c1"]], axis=1).astype(float)
        w = c.sum(axis=1)
        n["weighted_n_node_samples"] = w
        n["impurity"] = 1.0 - (c * c).sum(axis=1) / (w * w)
        vals = np.ascontiguousarray((c / w[:, None])[:, None, :])
        start = 0
        for tree, size, d in zip(model.estimators_, counts, depth, strict=True):
            end = start + int(size)
            obj = Tree(24, np.array([2], dtype=np.intp), 1)
            obj.__setstate__(
                dict(
                    max_depth=int(d),
                    node_count=int(size),
                    nodes=n[start:end],
                    values=vals[start:end],
                )
            )
            tree.tree_ = obj
            start = end
        return model


def pack(src, dst):
    """Store integer class counts and original float64 thresholds for this project's fits."""
    m = joblib.load(src)
    trees = [t.tree_.__getstate__() for t in m.estimators_]
    n = np.concatenate([t["nodes"] for t in trees])
    v = np.concatenate([t["values"] for t in trees])[:, 0, :]
    w = n["weighted_n_node_samples"]
    c = np.rint(v * w[:, None]).astype(np.uint32)
    internal = n["feature"] >= 0
    delta = (n["right_child"] - n["left_child"] + 1)[internal]
    for est in m.estimators_:
        del est.tree_
    stream = io.BytesIO()
    joblib.dump(m, stream)
    np.savez_compressed(
        dst,
        metadata=np.frombuffer(stream.getvalue(), dtype=np.uint8),
        count=np.array([x["node_count"] for x in trees], np.int32),
        depth=np.array([x["max_depth"] for x in trees], np.uint8),
        feature=n["feature"].astype(np.int8),
        threshold=n["threshold"][internal],
        delta=delta.astype(np.uint32),
        samples=n["n_node_samples"].astype(np.uint32),
        c0=c[:, 0],
        c1=c[:, 1],
        missing=n["missing_go_to_left"],
    )
    restored = restore(dst)
    for old, est in zip(trees, restored.estimators_, strict=True):
        new = est.tree_.__getstate__()
        for key in old:
            assert np.array_equal(old[key], new[key]), (str(src), key)
