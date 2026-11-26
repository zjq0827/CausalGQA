"""Datasets, splits, and defect injection.

Full protocol: Cora, CiteSeer, PubMed (public splits), Amazon Computers (fixed
20 train / 30 validation labels per class) and WikiCS (public split 0), ordered
by feature density 0.009 ... 1.000. ogbn-arxiv is a scale-only, screening-mode
dataset. Features are used raw (no row normalization).
"""

import os
import pickle
import random

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

AMAZON_SPLIT_SEED = 10000


PLANETOID_DATASETS = ("Cora", "CiteSeer", "PubMed")

def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def inject_feature_noise(
    data,
    noise_ratio: float = 0.15,
    noise_std: float = 1.0,
    feature_fraction: float = 0.5,
    seed: int = 42,
) -> Tuple:
    """Inject Gaussian feature noise into a fraction of nodes.

    Args:
        data: PyG Data object.
        noise_ratio: Fraction of nodes with noisy features.
        noise_std: Standard deviation of Gaussian noise.
        feature_fraction: Fraction of feature dimensions corrupted per noisy node.
        seed: Random seed.

    Returns:
        Tuple of (noisy_data, defect_mask_dict).
    """
    rng = np.random.RandomState(seed)
    N, d = data.x.shape
    noisy_nodes = rng.choice(N, size=int(N * noise_ratio), replace=False)

    noisy_x = data.x.clone()
    defect_mask = torch.zeros(N, d, dtype=torch.bool)
    noise_values = torch.zeros(N, d)

    for i in noisy_nodes:
        noisy_dims = rng.choice(d, size=int(d * feature_fraction), replace=False)
        noise = torch.randn(len(noisy_dims)) * noise_std
        noisy_x[i, noisy_dims] += noise
        defect_mask[i, noisy_dims] = True
        noise_values[i, noisy_dims] = noise

    noisy_data = data.clone()
    noisy_data.x = noisy_x
    noisy_data.noisy_nodes = torch.from_numpy(noisy_nodes)

    defect_info = {
        "feat_mask": defect_mask,
        "feat_noisy_nodes": torch.from_numpy(noisy_nodes),
        "feat_noise_ratio": noise_ratio,
        "feat_noise_std": noise_std,
        "feat_noise_values": noise_values,
    }
    return noisy_data, defect_info


def inject_label_noise(
    data,
    noise_ratio: float = 0.15,
    noise_type: str = "symmetric",
    num_classes: int = 7,
    seed: int = 42,
) -> Tuple:
    """Inject label noise into training nodes.

    Args:
        data: PyG Data object.
        noise_ratio: Fraction of training labels to corrupt.
        noise_type: "symmetric" or "asymmetric".
        num_classes: Number of classes.
        seed: Random seed.

    Returns:
        Tuple of (noisy_data, defect_info).
    """
    rng = np.random.RandomState(seed)
    train_mask = data.train_mask.clone()
    train_indices = torch.where(train_mask)[0].numpy()

    n_noisy = int(len(train_indices) * noise_ratio)
    noisy_indices = rng.choice(train_indices, size=n_noisy, replace=False)

    noisy_y = data.y.clone()
    clean_y = data.y.clone()
    label_defect_mask = torch.zeros(data.num_nodes, dtype=torch.bool)

    for idx in noisy_indices:
        clean_label = clean_y[idx].item()
        if noise_type == "symmetric":
            # Uniform random flip to any other class
            possible_labels = [c for c in range(num_classes) if c != clean_label]
            noisy_y[idx] = rng.choice(possible_labels)
        elif noise_type == "asymmetric":
            # Flip to next class (class-conditional)
            noisy_y[idx] = (clean_label + 1) % num_classes
        label_defect_mask[idx] = True

    noisy_data = data.clone()
    noisy_data.y = noisy_y

    defect_info = {
        "label_noisy_indices": torch.from_numpy(noisy_indices),
        "label_defect_mask": label_defect_mask,
        "label_clean_y": clean_y,
        "label_noise_ratio": noise_ratio,
        "label_noise_type": noise_type,
    }
    return noisy_data, defect_info


def load_planetoid(name, cache_dir):
    base = os.path.join(cache_dir, name)
    ln = name.lower()

    def parse_index_file(fname):
        with open(fname) as f:
            return [int(line.strip()) for line in f]

    def p(fn):
        return pickle.load(open(os.path.join(base, fn), "rb"), encoding="latin1")

    x, y = p("ind.{}.x".format(ln)), p("ind.{}.y".format(ln))
    tx, ty = p("ind.{}.tx".format(ln)), p("ind.{}.ty".format(ln))
    allx, ally = p("ind.{}.allx".format(ln)), p("ind.{}.ally".format(ln))
    graph = p("ind.{}.graph".format(ln))
    if hasattr(x, "toarray"):
        x, tx, allx = x.toarray(), tx.toarray(), allx.toarray()
    edges = []
    for src, neighbors in graph.items():
        for dst in neighbors:
            edges.append([src, dst])
    edge_index = torch.tensor(edges).T
    edge_index = to_undirected(edge_index)
    test_idx = parse_index_file(os.path.join(base, "ind.{}.test.index".format(ln)))

    # Planetoid test data placement: the tx/ty rows follow the FILE order of
    # test.index, which is permuted (and CiteSeer has index gaps beyond
    # allx+tx). Place each test row directly at its own index; gap rows get
    # zeros (canonical tx_extended behavior).
    n_from_graph = max(graph.keys()) + 1
    n_from_edges = max(max(v) for v in graph.values()) + 1
    n_total = max(max(test_idx) + 1, allx.shape[0], n_from_graph, n_from_edges)
    features = np.zeros((n_total, allx.shape[1]))
    features[:allx.shape[0]] = allx
    features[test_idx] = tx
    labels = np.zeros(n_total, dtype=np.int64)
    labels[:len(ally)] = np.argmax(ally, axis=1)
    labels[test_idx] = np.argmax(ty, axis=1)
    n_train = len(ally)
    masks = {}
    for m_name, idx in [
        ("train", list(range(n_train))),
        ("val", list(range(n_train, min(n_train + 500, n_total)))),
        ("test", test_idx),
    ]:
        mask = torch.zeros(n_total, dtype=torch.bool)
        valid = [i for i in idx if i < n_total]
        if valid:
            mask[torch.tensor(valid)] = True
        masks[m_name] = mask
    data = Data(
        x=torch.tensor(features, dtype=torch.float),
        edge_index=edge_index,
        y=torch.tensor(labels, dtype=torch.long),
        train_mask=masks["train"],
        val_mask=masks["val"],
        test_mask=masks["test"],
    )
    return data, len(set(labels)), features.shape[1]


def load_dense(name, root, seed=None):
    """Dense-feature benchmark datasets: Amazon Computers/Photo (dense count
    BoW, ~35% nonzero), WikiCS (dense continuous embeddings, 100% nonzero).

    Raw features (no row normalization), matching the Planetoid protocol in
    load_planetoid. Splits are fixed across seeds, like the Planetoid public
    splits: WikiCS uses its public split 0; Amazon ships no split, so the
    standard 20-labels-per-class train / 30-per-class validation split is
    drawn once (AMAZON_SPLIT_SEED) and reused for every seed. `seed` is kept
    for signature symmetry with load_planetoid callers and is not used: an
    earlier protocol redrew the split per seed, which mixed split variance
    into the seed std (feature HR@5 52.7 +- 22.7 on Amazon Computers).
    """
    root = os.path.expanduser(root)
    if root.endswith("Planetoid"):
        # --cache_dir defaults to ~/.pyg/datasets/Planetoid; the dense
        # datasets live as siblings of that folder, not inside it.
        root = os.path.dirname(root)
    if name == "WikiCS":
        from torch_geometric.datasets import WikiCS as _WikiCS
        ds = _WikiCS(root, is_undirected=True)
    elif name in ("AmazonComputers", "AmazonPhoto"):
        from torch_geometric.datasets import Amazon as _Amazon
        ds = _Amazon(root, name=name.replace("Amazon", ""))
    else:
        raise ValueError(f"Unknown dense dataset: {name}")
    data = ds[0]
    y = data.y
    nc = int(y.max().item()) + 1
    nf = int(ds.num_features)

    if name == "WikiCS":
        data.train_mask = data.train_mask[:, 0].contiguous()
        data.val_mask = data.val_mask[:, 0].contiguous()
        data.test_mask = data.test_mask.clone()
        return data, nc, nf

    rng = np.random.RandomState(AMAZON_SPLIT_SEED)
    n = data.num_nodes
    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    for c in range(nc):
        idx = torch.where(y == c)[0].numpy()
        pick = rng.choice(idx, size=min(20, len(idx)), replace=False)
        train_mask[torch.from_numpy(pick)] = True
        rest = np.setdiff1d(idx, pick, assume_unique=False)
        pick_v = rng.choice(rest, size=min(30, len(rest)), replace=False)
        val_mask[torch.from_numpy(pick_v)] = True
    test_mask = ~train_mask & ~val_mask
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    return data, nc, nf


def load_ogbn_arxiv(root):
    """ogbn-arxiv (169,343 nodes, 128-dim embeddings, 40 classes), official split.

    Too large for the full protocol: run it with --device cpu and --no-label-refine
    (screening mode), as in the paper's scale experiment."""
    root = os.path.expanduser(root)
    if root.endswith("Planetoid"):
        root = os.path.dirname(root)
    # torch>=2.6 defaults to weights_only=True, which rejects OGB's release files
    _orig_load = torch.load

    def _load_compat(*a, **k):
        k.setdefault("weights_only", False)
        return _orig_load(*a, **k)

    torch.load = _load_compat
    try:
        from ogb.nodeproppred import NodePropPredDataset
        ds = NodePropPredDataset(name="ogbn-arxiv", root=root)
        g, y = ds[0]
    finally:
        torch.load = _orig_load
    x = torch.tensor(g["node_feat"], dtype=torch.float)
    ei = torch.tensor(g["edge_index"], dtype=torch.long)
    y = torch.tensor(y, dtype=torch.long).squeeze(-1)
    data = Data(x=x, edge_index=to_undirected(ei), y=y)
    split = ds.get_idx_split()
    n = data.num_nodes
    data.train_mask = torch.zeros(n, dtype=torch.bool)
    data.val_mask = torch.zeros(n, dtype=torch.bool)
    data.test_mask = torch.zeros(n, dtype=torch.bool)
    data.train_mask[torch.tensor(split["train"])] = True
    data.val_mask[torch.tensor(split["valid"])] = True
    data.test_mask[torch.tensor(split["test"])] = True
    return data, int(y.max()) + 1, x.shape[1]


def load_any(ds, cache, seed=None):
    """(data, num_classes, num_features) for a dataset name."""
    if ds in PLANETOID_DATASETS:
        return load_planetoid(ds, cache)
    if ds == "ogbn-arxiv":
        return load_ogbn_arxiv(cache)
    return load_dense(ds, cache, seed)


def vgae_device_for(ds):
    """Dense graphs train the VGAE on CPU: per-epoch negative sampling inside
    recon_loss hits pathological MPS syncs (the ogbn-arxiv runs do the same).
    """
    return None if ds in PLANETOID_DATASETS else torch.device("cpu")


def inject_edge_noise_fixed(data, fn_ratio=0.15, fp_ratio=0.075, seed=42):
    """Edge noise with correct FN removal via mask (same as run_v3)."""
    rng = np.random.RandomState(seed)
    edge_index = data.edge_index.clone()
    N = data.num_nodes
    E = edge_index.shape[1]

    n_fn = int(E * fn_ratio)
    fn_indices = rng.choice(E, size=n_fn, replace=False)
    keep_mask = torch.ones(E, dtype=torch.bool)
    keep_mask[fn_indices] = False
    fn_edges_removed = edge_index[:, fn_indices]
    noisy_ei = edge_index[:, keep_mask]

    n_fp = int(E * fp_ratio)
    existing = set()
    for k in range(E):
        u_val, v_val = int(edge_index[0, k]), int(edge_index[1, k])
        existing.add((u_val, v_val))
        existing.add((v_val, u_val))
    fp_list = []
    attempts = 0
    while len(fp_list) < n_fp and attempts < n_fp * 50:
        u = int(rng.randint(0, N - 1))
        v = int(rng.randint(0, N - 1))
        if u != v and (u, v) not in existing:
            fp_list.append([u, v])
            existing.add((u, v))
            existing.add((v, u))
        attempts += 1
    fp_added = len(fp_list)
    fp_tensor = torch.tensor(fp_list).T if fp_added > 0 else torch.empty(2, 0, dtype=torch.long)
    if fp_added > 0:
        noisy_ei = torch.cat([noisy_ei, fp_tensor], dim=1)

    noisy_data = data.clone()
    noisy_data.edge_index = noisy_ei
    defect_info = {
        "edge_fn_edges": fn_edges_removed,
        "edge_fp_edges": fp_tensor,
        "edge_fn_ratio": fn_ratio,
        "edge_fp_ratio": fp_ratio,
        "edge_n_fn": n_fn,
        "edge_n_fp": fp_added,
    }
    return noisy_data, defect_info


def inject_all(data, nc, noise=0.15, seed=42):
    """Uniform protocol: inject all three families at the given strength.

    Feature noise on `noise` of the nodes, removal of `noise` of the true edges
    plus `noise / 2` random spurious edges, symmetric label flips on `noise` of
    the training nodes. The three injections use seeds seed, seed+1, seed+2.

    Returns (noisy_data, defect_info) with the ground truth needed by the metrics:
    feat_mask, feat_noise_values, edge_fp_edges, edge_fn_edges, label_defect_mask.
    """
    data_f, feat_info = inject_feature_noise(data, noise_ratio=noise, seed=seed)
    data_fe, edge_info = inject_edge_noise_fixed(data_f, fn_ratio=noise, fp_ratio=noise / 2, seed=seed + 1)
    noisy_data, label_info = inject_label_noise(data_fe, noise_ratio=noise, num_classes=nc, seed=seed + 2)
    return noisy_data, {**feat_info, **edge_info, **label_info}
