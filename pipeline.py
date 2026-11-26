"""End-to-end pipelines behind the paper's experiments (our method only).

  run_attribution_suite    localization metrics for one (dataset, seed) configuration
  run_cleaning             targeted cleaning with deterministic retraining (+ optional decomposition)
  run_bottleneck           DIS bottleneck discovery
  run_calibration          exact causal impact of single injected edges (protocol property)
"""

import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import (set_seed, load_any, vgae_device_for, inject_all, inject_feature_noise,
                   inject_edge_noise_fixed, inject_label_noise)
from .models import build_model, train_gnn, get_predictions
from .metrics import method_metrics, edge_hr_rf_split
from .attribution import CausaGQA, train_feature_vgae, compute_dis, dis_reference_stats

BUDGETS = (0.01, 0.03, 0.05, 0.10, 0.15)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def prepare_noisy_graph(ds, cache, seed, noise=0.15, device=None, epochs=150):
    """Inject the uniform protocol, train the backbone GCN on the noisy graph, and
    return (clean_data, noisy_data, defect_info, model, history, num_classes, num_features)."""
    set_seed(seed)
    data, nc, nf = load_any(ds, cache, seed)
    noisy_data, defect_info = inject_all(data, nc, noise=noise, seed=seed)
    noisy_data = noisy_data.to(device)
    for k in list(defect_info.keys()):
        if isinstance(defect_info[k], torch.Tensor):
            defect_info[k] = defect_info[k].to(device)
    model = build_model("GCN", nf, 256, nc).to(device)
    history = train_gnn(model, noisy_data, epochs=epochs)
    return data, noisy_data, defect_info, model, history, nc, nf


def run_attribution_suite(ds, cache, seed, noise, backbone="GCN", L=2, noise_mode="vgae",
                          ig_steps=None, device=None, max_errors=60, epochs=150, refine_label=True):
    """Shared pipeline returning metrics dict for ablation settings."""
    set_seed(seed)
    data, nc, nf = load_any(ds, cache, seed)
    noisy_data, defect_info = inject_all(data, nc, noise=noise, seed=seed)
    noisy_data = noisy_data.to(device)
    for k in list(defect_info.keys()):
        if isinstance(defect_info[k], torch.Tensor):
            defect_info[k] = defect_info[k].to(device)
    model = build_model(backbone, nf, 256, nc).to(device)
    hist = train_gnn(model, noisy_data, epochs=epochs)

    pred, _, error_indices, _ = get_predictions(model, noisy_data)
    rng = np.random.RandomState(seed + 3)
    n_sample = min(max_errors, len(error_indices))
    error_sample = rng.choice(error_indices.cpu().numpy(), size=n_sample, replace=False)

    vgae, decoder = train_feature_vgae(noisy_data, nf, seed=seed, train_device=vgae_device_for(ds))
    cqa = CausaGQA(model, noisy_data, device, L=L, vgae=vgae, feat_decoder=decoder)
    noise_est = cqa.infer_noise(
        noise_mode,
        feat_noise_values=defect_info.get("feat_noise_values") if noise_mode == "oracle" else None)

    is_gcn = backbone == "GCN"
    attrs, t0 = [], time.time()
    for v in error_sample.tolist():
        a = cqa.attribute(v, noise_est, ig_steps=ig_steps, refine_label=refine_label,
                          compute_edges=is_gcn, top_k_feat=30, top_k_edge=20, top_k_label=10)
        attrs.append(a)
    t_per = (time.time() - t0) / n_sample

    m = method_metrics(attrs, defect_info)
    m["time_per_node"] = t_per
    m["test_acc"] = hist["test_acc"]
    m["n_rf_nodes_mean"] = float(np.mean([a["n_rf_nodes"] for a in attrs])) if attrs else 0.0
    if is_gcn:
        ehr = edge_hr_rf_split(attrs, defect_info, cqa.khop_nodes, error_sample, ei_cpu=noisy_data.edge_index.cpu())
        m.update(ehr)
    return m


def apply_corrections(data, corrections, noise_est, pred_labels, true_labels=None):
    """Apply a list of (type, unit) corrections. Returns corrected Data copy.
    Edge structure is rebuilt from the ORIGINAL (two-directional) edge index:
    FP units delete both directions of the pair, FN units add both directions."""
    x = data.x.clone()
    y = data.y.clone()
    ei = data.edge_index.cpu()
    keep_mask = torch.ones(ei.shape[1], dtype=torch.bool)
    removed_pairs = set()
    added_pairs = set()
    for ctype, unit in corrections:
        if ctype == "feature":
            i, kk = unit
            x[i, kk] = x[i, kk] - noise_est[i, kk]
        elif ctype == "edge_FP":
            i, j = unit
            removed_pairs.add((min(i, j), max(i, j)))
        elif ctype == "edge_FN":
            i, j = unit
            added_pairs.add((min(i, j), max(i, j)))
        elif ctype == "label":
            j = unit
            y[j] = int(true_labels[j]) if true_labels is not None else int(pred_labels[j])
    for k in range(ei.shape[1]):
        i, j = int(ei[0, k]), int(ei[1, k])
        if (min(i, j), max(i, j)) in removed_pairs:
            keep_mask[k] = False
    add_list = []
    for i, j in (added_pairs - removed_pairs):
        add_list.append([i, j])
        add_list.append([j, i])
    new_ei = ei[:, keep_mask]
    if add_list:
        new_ei = torch.cat([new_ei, torch.tensor(add_list).T], dim=1)
    new_data = data.clone()
    new_data.x = x
    new_data.y = y
    new_data.edge_index = new_ei.to(data.edge_index.device)
    return new_data


def retrain_eval(clean_shape_data, corrected_data, nc, device, epochs=150, retrain_seed=1234):
    """Deterministic retraining: identical init/seed per call so accuracy
    differences across cleaning strategies reflect the data changes only."""
    from .data import set_seed
    set_seed(retrain_seed)
    model = build_model("GCN", clean_shape_data.x.shape[1], 256, nc).to(device)
    hist = train_gnn(model, corrected_data, epochs=epochs)
    return hist["test_acc"]


def cqa_scope(data, v, hops=1):
    """v plus its 1-hop neighbors (CPU adjacency walk)."""
    ei = data.edge_index.cpu()
    out = {int(v)}
    rows = (ei[0] == v).nonzero(as_tuple=False).squeeze(-1).tolist()
    out.update(int(ei[1, r]) for r in rows)
    return sorted(out)


def save_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=float)
    print("saved:", path, flush=True)


def sample_error_nodes(model, data, seed, max_errors):
    """The error nodes attributed for a run: mispredicted test nodes sampled with RandomState(seed + 3)."""
    _, _, error_indices, _ = get_predictions(model, data)
    rng = np.random.RandomState(seed + 3)
    return rng.choice(error_indices.cpu().numpy(), size=min(max_errors, len(error_indices)), replace=False)


def build_pools(attrs):
    """Candidate corrections pooled over the attributed error nodes and ranked by IQDE.

    Returns (full, feature_only); each is a list of (type, unit) with type in
    feature / edge_FP / edge_FN / label."""
    pool = []
    for attr in attrs:
        for (i, kk), s in attr["feature_attribution"]:
            pool.append((s, "feature", (int(i), int(kk))))
        for (u, w, et), s in attr["edge_attribution"]:
            pool.append((s, "edge_" + et, (int(u), int(w))))
        for j, s in attr["label_attribution"]:
            pool.append((s, "label", int(j)))
    pool.sort(key=lambda t: t[0], reverse=True)
    full = [(t, u) for _, t, u in pool]
    return full, [c for c in full if c[0] == "feature"]


def oracle_pool(defect_info, seed):
    """Every injected defect, in random order: used only by the cleaning decomposition."""
    oracle = []
    for i, kk in defect_info["feat_mask"].cpu().nonzero(as_tuple=False).tolist():
        oracle.append(("feature", (i, kk)))
    for key, kind in (("edge_fp_edges", "edge_FP"), ("edge_fn_edges", "edge_FN")):
        e = defect_info[key].cpu()
        for k in range(e.shape[1]):
            oracle.append((kind, (int(e[0, k]), int(e[1, k]))))
    for j in defect_info["label_defect_mask"].cpu().nonzero(as_tuple=False).squeeze(-1).tolist():
        oracle.append(("label", int(j)))
    np.random.RandomState(seed + 6).shuffle(oracle)
    return oracle


def run_cleaning(ds, cache, seed, noise=0.15, device=None, budgets=BUDGETS, max_errors=100, decompose=False, out_dir="results"):
    """RQ3. Correct the top-b ranked units (all families, or features only) with the
    estimated values, retrain from scratch with a fixed seed, and report the relative
    recovery (acc - acc_identity) / (acc_clean - acc_identity).

    With decompose=True, one extra budget (0.15) splits the corrections by value
    source and by action type (paper: "Correction values are not the obstacle")."""
    device = device or pick_device()
    cache = os.path.expanduser(cache)
    clean_data, noisy_data, defect_info, model, history, nc, nf = prepare_noisy_graph(ds, cache, seed, noise, device)
    acc_noisy = retrain_eval(noisy_data, noisy_data, nc, device, retrain_seed=1000 + seed)
    acc_clean = retrain_eval(noisy_data, clean_data.to(device), nc, device, retrain_seed=1000 + seed)

    error_sample = sample_error_nodes(model, noisy_data, seed, max_errors)
    vgae, decoder = train_feature_vgae(noisy_data, nf, seed=seed, train_device=vgae_device_for(ds))
    cqa = CausaGQA(model, noisy_data, device, L=2, vgae=vgae, feat_decoder=decoder)
    noise_est = cqa.infer_noise("vgae")
    with torch.no_grad():
        pred_labels = model(noisy_data.x, noisy_data.edge_index).argmax(dim=1).cpu()
    attrs = [cqa.attribute(int(v), noise_est, refine_label=True) for v in error_sample.tolist()]
    pool, pool_feat = build_pools(attrs)

    res = {"dataset": ds, "seed": seed, "acc_noisy": acc_noisy, "acc_clean": acc_clean,
           "budgets": list(budgets), "n_errors_attributed": int(len(error_sample))}
    est_noise = noise_est.cpu()

    def recovery(corr, nz, ty):
        corrected = apply_corrections(noisy_data, corr, nz, pred_labels, true_labels=ty)
        acc = retrain_eval(noisy_data, corrected, nc, device, retrain_seed=1000 + seed)
        return {"n_corrected": len(corr), "acc": acc,
                "rel_recovery": (acc - acc_noisy) / max(1e-9, acc_clean - acc_noisy)}

    for name, p in (("causagqa", pool), ("causagqa_feat", pool_feat)):
        res[name] = {b: recovery(p[: max(1, int(len(p) * b))], est_noise, None) for b in budgets}
        print("  {} ".format(name) + "  ".join("b={} {:+.3f}".format(b, res[name][b]["rel_recovery"]) for b in budgets), flush=True)

    if decompose:
        b = 0.15
        n = max(1, int(len(pool) * b))
        top = pool[:n]
        true_noise = defect_info["feat_noise_values"].cpu()
        true_y = clean_data.y.cpu()
        oracle = oracle_pool(defect_info, seed)
        cells = {
            "IQDE-sel + est. values": (top, est_noise, None),
            "IQDE-sel + true values": (top, true_noise, true_y),
            "true-sel + est. values": (oracle[:n], est_noise, None),
            "true-sel + true values": (oracle[:n], true_noise, true_y),
            "top-b slice: feature only": ([c for c in top if c[0] == "feature"], est_noise, None),
            "top-b slice: edge/label only": ([c for c in top if c[0] != "feature"], est_noise, None),
        }
        res["decomposition"] = {"budget": b, "n_corrected": n,
                                "n_feature_in_slice": sum(c[0] == "feature" for c in top),
                                "cells": {k: recovery(*v) for k, v in cells.items()}}
    save_json(os.path.join(out_dir, "cleaning_{}_{}.json".format(ds, seed)), res)
    return res


def run_bottleneck(ds, cache, seed, device=None, max_errors=60, out_dir="results"):
    """RQ4. For variants with one family injected at 30% and the others at 5%, rank the
    families by DIS, standardized against a balanced (15%) reference run."""
    device = device or pick_device()
    cache = os.path.expanduser(cache)
    variants = {"dom_feat": dict(feat=0.30, fn=0.05, fp=0.025, label=0.05),
                "dom_edge": dict(feat=0.05, fn=0.30, fp=0.15, label=0.05),
                "dom_label": dict(feat=0.05, fn=0.05, fp=0.025, label=0.30)}
    dominant = {"dom_feat": "feature", "dom_edge": "edge", "dom_label": "label"}
    set_seed(seed)
    data, nc, nf = load_any(ds, cache, seed)
    ref_noisy, _ = inject_all(data, nc, seed=seed)
    ref_noisy = ref_noisy.to(device)
    ref_model = build_model("GCN", nf, 256, nc).to(device)
    train_gnn(ref_model, ref_noisy, epochs=150)
    _, _, ref_err, _ = get_predictions(ref_model, ref_noisy)
    ref_vs = np.random.RandomState(seed + 3).choice(ref_err.cpu().numpy(), size=min(max_errors, len(ref_err)), replace=False)
    ref_vgae, ref_dec = train_feature_vgae(ref_noisy, nf, seed=seed, train_device=vgae_device_for(ds))
    ref_cqa = CausaGQA(ref_model, ref_noisy, device, L=2, vgae=ref_vgae, feat_decoder=ref_dec)
    ref_noise = ref_cqa.infer_noise("vgae")
    ref_stats = dis_reference_stats([ref_cqa.attribute(int(v), ref_noise, refine_label=True) for v in ref_vs.tolist()])

    res = {"dataset": ds, "seed": seed}
    for vname, vp in variants.items():
        set_seed(seed)
        data, nc, nf = load_any(ds, cache, seed)
        data_f, feat_info = inject_feature_noise(data, noise_ratio=vp["feat"], seed=seed)
        data_fe, edge_info = inject_edge_noise_fixed(data_f, fn_ratio=vp["fn"], fp_ratio=vp["fp"], seed=seed + 1)
        noisy_data, label_info = inject_label_noise(data_fe, noise_ratio=vp["label"], num_classes=nc, seed=seed + 2)
        noisy_data = noisy_data.to(device)
        model = build_model("GCN", nf, 256, nc).to(device)
        hist = train_gnn(model, noisy_data, epochs=150)
        error_sample = sample_error_nodes(model, noisy_data, seed, max_errors)
        vgae, decoder = train_feature_vgae(noisy_data, nf, seed=seed, train_device=vgae_device_for(ds))
        cqa = CausaGQA(model, noisy_data, device, L=2, vgae=vgae, feat_decoder=decoder)
        noise_est = cqa.infer_noise("vgae")
        attrs = [cqa.attribute(int(v), noise_est, refine_label=True) for v in error_sample.tolist()]
        dis = compute_dis(attrs, ref=ref_stats)
        predicted = max(dis, key=dis.get)
        res[vname] = {"DIS": dis, "dominant": dominant[vname], "predicted": predicted,
                      "correct": predicted == dominant[vname], "test_acc": hist["test_acc"]}
        print("  {} DIS={} -> {} ({})".format(vname, {t: round(s, 3) for t, s in dis.items()}, predicted,
                                              "OK" if res[vname]["correct"] else "MISS"), flush=True)
    save_json(os.path.join(out_dir, "bottleneck_{}_{}.json".format(ds, seed)), res)
    return res


def run_calibration(ds, cache, seed, noise=0.15, device=None, max_errors=50, out_dir="results"):
    """RQ2. Protocol property, no attribution involved: for each mispredicted node, revert
    every injected edge defect in its causal scope individually and measure the exact
    change of the correct-class loss at that node."""
    device = device or pick_device()
    cache = os.path.expanduser(cache)
    _, noisy_data, defect_info, model, history, nc, nf = prepare_noisy_graph(ds, cache, seed, noise, device)
    _, _, error_indices, _ = get_predictions(model, noisy_data)
    error_sample = np.random.RandomState(seed + 3).choice(
        error_indices.cpu().numpy(), size=min(50, max_errors, len(error_indices)), replace=False)

    fp_e = defect_info["edge_fp_edges"].cpu()
    fn_e = defect_info["edge_fn_edges"].cpu()
    ei = noisy_data.edge_index
    stats = {"fp_absdL": [], "fn_absdL": [], "fp_flip": 0, "fn_flip": 0, "fp_total": 0, "fn_total": 0}
    model.eval()
    for v in error_sample.tolist():
        scope = set(cqa_scope(noisy_data, v))
        with torch.no_grad():
            base_logits = model(noisy_data.x, ei)
        base_loss = F.cross_entropy(base_logits[v:v + 1], noisy_data.y[v:v + 1]).item()
        base_pred = int(base_logits[v].argmax())

        def delta(new_ei):
            with torch.no_grad():
                nl = model(noisy_data.x, new_ei)
            l = F.cross_entropy(nl[v:v + 1], noisy_data.y[v:v + 1]).item()
            return base_loss - l, int(nl[v].argmax()) != base_pred

        for k in range(fp_e.shape[1]):
            a, b = int(fp_e[0, k]), int(fp_e[1, k])
            if a in scope or b in scope:
                keep = ~((ei[0] == a) & (ei[1] == b))
                dL, flip = delta(ei[:, keep])
                stats["fp_absdL"].append(abs(dL))
                stats["fp_flip"] += int(flip)
                stats["fp_total"] += 1
        for k in range(fn_e.shape[1]):
            a, b = int(fn_e[0, k]), int(fn_e[1, k])
            if a in scope or b in scope:
                add = torch.tensor([[a], [b]], device=ei.device)
                dL, flip = delta(torch.cat([ei, add], dim=1))
                stats["fn_absdL"].append(abs(dL))
                stats["fn_flip"] += int(flip)
                stats["fn_total"] += 1

    def frac_gt(x, tau=0.01):
        return float(np.mean([1.0 if absv > tau else 0.0 for absv in x])) if x else 0.0

    res = {"dataset": ds, "seed": seed, "test_acc": history["test_acc"],
           "fp_n": stats["fp_total"], "fn_n": stats["fn_total"],
           "fp_absdL_mean": float(np.mean(stats["fp_absdL"])) if stats["fp_absdL"] else 0.0,
           "fn_absdL_mean": float(np.mean(stats["fn_absdL"])) if stats["fn_absdL"] else 0.0,
           "fp_frac_dL>0.01": frac_gt(stats["fp_absdL"]), "fn_frac_dL>0.01": frac_gt(stats["fn_absdL"]),
           "fp_flip_frac": stats["fp_flip"] / max(1, stats["fp_total"]),
           "fn_flip_frac": stats["fn_flip"] / max(1, stats["fn_total"])}
    save_json(os.path.join(out_dir, "calibration_{}_{}.json".format(ds, seed)), res)
    return res
