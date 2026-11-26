"""Localization metrics.

HR@k and MRR over ranked defect units, plus the edge hit rate restricted to the
candidate scope (edges incident to the error node or its one-hop neighbors).
"""

import torch

def compute_hit_rate_at_k(
    attributions: List[Dict],
    ground_truth: Dict,
    k_values: List[int] = [1, 3, 5, 10, 20],
) -> Dict[str, Dict[int, float]]:
    """Compute Hit Rate@k for each defect type.

    Returns:
        Dict[str, Dict[int, float]]: {defect_type: {k: hit_rate}}.
    """
    results = {}
    n_errors = len(attributions)
    if n_errors == 0:
        return {"feature": {}, "edge": {}, "label": {}}

    feat_mask = ground_truth.get("feat_mask")
    fp_edges = ground_truth.get("edge_fp_edges")
    fn_edges = ground_truth.get("edge_fn_edges")
    label_mask = ground_truth.get("label_defect_mask")

    # Build ground truth sets
    fp_set = set()
    fn_set = set()
    if fp_edges is not None and fp_edges.numel() > 0:
        for i in range(fp_edges.shape[1]):
            fp_set.add((fp_edges[0, i].item(), fp_edges[1, i].item()))
    if fn_edges is not None and fn_edges.numel() > 0:
        for i in range(fn_edges.shape[1]):
            fn_set.add((fn_edges[0, i].item(), fn_edges[1, i].item()))

    for defect_type in ["feature", "edge", "label"]:
        hr = {}
        for k in k_values:
            hits = 0
            for attr in attributions:
                got_hit = False
                top_k_attr = attr.get(f"{defect_type}_attribution", [])[:k]

                if defect_type == "feature":
                    for (node_idx, dim_idx), _ in top_k_attr:
                        if feat_mask is not None and node_idx < feat_mask.shape[0]:
                            if feat_mask[node_idx, dim_idx]:
                                got_hit = True
                                break
                elif defect_type == "edge":
                    for (u, w, etype), _ in top_k_attr:
                        if etype == "FP" and ((u, w) in fp_set or (w, u) in fp_set):
                            got_hit = True
                            break
                        if etype == "FN" and ((u, w) in fn_set or (w, u) in fn_set):
                            got_hit = True
                            break
                elif defect_type == "label":
                    for node_idx, _ in top_k_attr:
                        if label_mask is not None and node_idx < label_mask.shape[0]:
                            if label_mask[node_idx]:
                                got_hit = True
                                break

                if got_hit:
                    hits += 1
            hr[k] = hits / n_errors
        results[defect_type] = hr

    return results


def compute_mean_reciprocal_rank(
    attributions: List[Dict],
    ground_truth: Dict,
) -> Dict[str, float]:
    """Compute Mean Reciprocal Rank for each defect type.

    Returns:
        Dict[str, float]: {defect_type: MRR}.
    """
    results = {}
    n_errors = len(attributions)
    if n_errors == 0:
        return {"feature": 0.0, "edge": 0.0, "label": 0.0}

    feat_mask = ground_truth.get("feat_mask")
    fp_edges = ground_truth.get("edge_fp_edges")
    fn_edges = ground_truth.get("edge_fn_edges")
    label_mask = ground_truth.get("label_defect_mask")

    fp_set = set()
    fn_set = set()
    if fp_edges is not None and fp_edges.numel() > 0:
        for i in range(fp_edges.shape[1]):
            fp_set.add((fp_edges[0, i].item(), fp_edges[1, i].item()))
    if fn_edges is not None and fn_edges.numel() > 0:
        for i in range(fn_edges.shape[1]):
            fn_set.add((fn_edges[0, i].item(), fn_edges[1, i].item()))

    for defect_type in ["feature", "edge", "label"]:
        rr_sum = 0.0
        for attr in attributions:
            ranked = attr.get(f"{defect_type}_attribution", [])
            found_rank = 0
            for rank, item in enumerate(ranked, 1):
                if defect_type == "feature":
                    (node_idx, dim_idx), _ = item
                    if feat_mask is not None and node_idx < feat_mask.shape[0] and feat_mask[node_idx, dim_idx]:
                        found_rank = rank
                        break
                elif defect_type == "edge":
                    (u, w, etype), _ = item
                    if etype == "FP" and ((u, w) in fp_set or (w, u) in fp_set):
                        found_rank = rank
                        break
                    if etype == "FN" and ((u, w) in fn_set or (w, u) in fn_set):
                        found_rank = rank
                        break
                elif defect_type == "label":
                    node_idx, _ = item
                    if label_mask is not None and node_idx < label_mask.shape[0] and label_mask[node_idx]:
                        found_rank = rank
                        break
            if found_rank > 0:
                rr_sum += 1.0 / found_rank
        results[defect_type] = rr_sum / n_errors

    return results


def edge_hr_rf_split(attrs, defect_info, khop_fn, error_nodes, ei_cpu=None):
    edge_cache_edge_index = ei_cpu if ei_cpu is not None else torch.zeros(2, 0, dtype=torch.long)
    fp_set, fn_set = set(), set()
    fp_e, fn_e = defect_info.get("edge_fp_edges"), defect_info.get("edge_fn_edges")
    if fp_e is not None and fp_e.numel() > 0:
        fp_e = fp_e.cpu()
        fp_set = {(int(fp_e[0, i]), int(fp_e[1, i])) for i in range(fp_e.shape[1])}
    if fn_e is not None and fn_e.numel() > 0:
        fn_e = fn_e.cpu()
        fn_set = {(int(fn_e[0, i]), int(fn_e[1, i])) for i in range(fn_e.shape[1])}

    out = {("FP", k): 0 for k in (1, 3, 5, 10)}
    out.update({("FN", k): 0 for k in (1, 3, 5, 10)})
    n_total = len(attrs)
    if n_total == 0:
        return {f"{t}_HR@{k}": 0.0 for (t, k) in out}

    for attr_idx, attr in enumerate(attrs):
        v = int(error_nodes[attr_idx])
        rf = set(khop_fn(v))
        # GT restricted to the candidate scope: edges incident to v's 1-hop core
        ei_cpu = None
        rows = (edge_cache_edge_index[0] == v).nonzero(as_tuple=False).squeeze(-1).tolist()
        core = {v} | {int(edge_cache_edge_index[1, r]) for r in rows}
        gt_fp = {(min(u, w), max(u, w)) for u, w in fp_set if u in core or w in core}
        gt_fn = {(min(u, w), max(u, w)) for u, w in fn_set if u in core or w in core}
        edge_attrs = attr.get("edge_attribution", [])
        for k in (1, 3, 5, 10):
            top_k = edge_attrs[:k]
            for item in top_k:
                unit = item[0]
                if len(unit) < 3:
                    continue
                u_edge, w_edge, etype = int(unit[0]), int(unit[1]), unit[2]
                key = (min(u_edge, w_edge), max(u_edge, w_edge))
                if etype == "FP" and key in gt_fp:
                    out[("FP", k)] += 1
                    break
            for item in top_k:
                unit = item[0]
                if len(unit) < 3:
                    continue
                u_edge, w_edge, etype = int(unit[0]), int(unit[1]), unit[2]
                key = (min(u_edge, w_edge), max(u_edge, w_edge))
                if etype == "FN" and key in gt_fn:
                    out[("FN", k)] += 1
                    break
    return {f"{t}_HR@{k}": out[(t, k)] / max(1, n_total) for (t, k) in out}


def method_metrics(attrs, defect_info):
    # CPU copies: evaluation reads masks element-wise, which would force an
    # MPS sync per element otherwise.
    cpu_info = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in defect_info.items()}
    hr = compute_hit_rate_at_k(attrs, cpu_info)
    mrr = compute_mean_reciprocal_rank(attrs, cpu_info)
    out = {}
    for dtype in ("feature", "label"):
        for k in (1, 3, 5, 10):
            out[f"HR@{k}.{dtype}"] = hr[dtype].get(k, 0.0)
        out[f"MRR.{dtype}"] = mrr[dtype]
    return out
