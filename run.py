#!/usr/bin/env python3
"""Command-line entry point for the CausaGQA experiments (our method only).

  python run.py localization --dataset Cora --seeds 42,43,44        # RQ1 (+ per-node time)
  python run.py cleaning     --dataset Cora --seeds 42,43,44        # RQ3  (--decompose adds the value/action split)
  python run.py bottleneck   --dataset PubMed --seeds 42,43,44      # RQ4
  python run.py calibration  --dataset Cora --seeds 42,43,44        # RQ2  (protocol property)
  python run.py case         --dataset Cora --seed 42               # one attribution map, in detail
  python run.py summarize    --dir results                         # mean +- std over seeds

Datasets: Cora, CiteSeer, PubMed, AmazonComputers, WikiCS (full protocol);
ogbn-arxiv (screening mode only: --device cpu --no-label-refine --max-errors 50).
Each command writes one JSON file per (dataset, seed) into --out-dir.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from causagqa.data import vgae_device_for
from causagqa.attribution import CausaGQA, train_feature_vgae
from causagqa.pipeline import (pick_device, prepare_noisy_graph, run_attribution_suite, run_cleaning,
                              run_bottleneck, run_calibration, sample_error_nodes, save_json)

DATASETS = ("Cora", "CiteSeer", "PubMed", "AmazonComputers", "WikiCS", "ogbn-arxiv")


def resolve_device(name):
    if name == "auto":
        return pick_device()
    return torch.device(name)


def cmd_localization(a):
    device = resolve_device(a.device)
    for seed in a.seeds:
        m = run_attribution_suite(a.dataset, a.cache_dir, seed, a.noise, backbone=a.backbone, L=a.L,
                                  noise_mode=a.noise_mode, ig_steps=a.ig_steps, device=device,
                                  max_errors=a.max_errors, refine_label=not a.no_label_refine)
        m.update({"dataset": a.dataset, "seed": seed, "refine_label": not a.no_label_refine,
                  "noise_mode": a.noise_mode, "backbone": a.backbone, "L": a.L, "ig_steps": a.ig_steps})
        save_json(os.path.join(a.out_dir, "localization_{}_{}_{}.json".format(a.dataset, seed, a.tag)), m)
        print("  feature HR@5 {:.1f}  label MRR {:.3f}  FP-edge HR@5 {:.1f}  {:.3f} s/node".format(
            100 * m["HR@5.feature"], m["MRR.label"], 100 * m.get("FP_HR@5", 0.0), m["time_per_node"]), flush=True)


def cmd_cleaning(a):
    device = resolve_device(a.device)
    for seed in a.seeds:
        run_cleaning(a.dataset, a.cache_dir, seed, a.noise, device, max_errors=a.max_errors,
                     decompose=a.decompose, out_dir=a.out_dir)


def cmd_bottleneck(a):
    device = resolve_device(a.device)
    for seed in a.seeds:
        run_bottleneck(a.dataset, a.cache_dir, seed, device, max_errors=a.max_errors, out_dir=a.out_dir)


def cmd_calibration(a):
    device = resolve_device(a.device)
    for seed in a.seeds:
        r = run_calibration(a.dataset, a.cache_dir, seed, a.noise, device, max_errors=a.max_errors, out_dir=a.out_dir)
        print("  {:.1f}% / {:.1f}% of spurious/missing edges change the loss by more than 0.01; "
              "{:.1f}% / {:.1f}% of single-edge reversions flip the prediction".format(
                  100 * r["fp_frac_dL>0.01"], 100 * r["fn_frac_dL>0.01"], 100 * r["fp_flip_frac"], 100 * r["fn_flip_frac"]), flush=True)


def cmd_case(a):
    """Scan the run's error nodes in sample order and print the first one whose top-5 feature
    units are all true defects and whose top label candidate is a true mislabel."""
    device = resolve_device(a.device)
    cache = os.path.expanduser(a.cache_dir)
    _, noisy, di, model, _, nc, nf = prepare_noisy_graph(a.dataset, cache, a.seed, a.noise, device)
    vs = sample_error_nodes(model, noisy, a.seed, a.max_errors)
    vgae, dec = train_feature_vgae(noisy, nf, seed=a.seed, train_device=vgae_device_for(a.dataset))
    cqa = CausaGQA(model, noisy, device, L=a.L, vgae=vgae, feat_decoder=dec)
    noise_est = cqa.infer_noise(a.noise_mode, feat_noise_values=di["feat_noise_values"] if a.noise_mode == "oracle" else None)
    feat_mask, lab_mask, y = di["feat_mask"].cpu(), di["label_defect_mask"].cpu(), noisy.y.cpu()
    pred = model(noisy.x, noisy.edge_index).argmax(dim=1).cpu()
    n_true5 = n_lab = n_both = 0
    out = None
    for v in vs.tolist():
        at = cqa.attribute(int(v), noise_est, refine_label=not a.no_label_refine)
        top5 = at["feature_attribution"][:5]
        c1 = len(top5) == 5 and all(bool(feat_mask[i, k]) for (i, k), _ in top5)
        c2 = bool(at["label_attribution"]) and bool(lab_mask[at["label_attribution"][0][0]]) and at["label_attribution"][0][1] > 0
        n_true5, n_lab, n_both = n_true5 + c1, n_lab + c2, n_both + (c1 and c2)
        if out is None and c1 and c2:
            out = {
                "node": int(v), "true_label": int(y[v]), "base_loss": at["base_loss"],
                "receptive_field_nodes": at["n_rf_nodes"], "receptive_field_edges": at["n_rf_edges"],
                "missing_edge_candidates": at["n_fn_candidates"],
                "top_feature_units": [{"node": int(i), "dim": int(k), "iqde": float(s), "true_defect": bool(feat_mask[i, k])}
                                      for (i, k), s in at["feature_attribution"][:5]],
                "top_label_candidates": [{"node": int(j), "iqde": float(s), "true_defect": bool(lab_mask[j]),
                                          "observed_label": int(y[j]), "model_prediction": int(pred[j])}
                                         for j, s in at["label_attribution"][:3]],
                "top_edges": [{"u": int(u), "w": int(w), "type": t, "iqde": float(s)} for (u, w, t), s in at["edge_attribution"][:3]],
            }
    print(json.dumps(out, indent=2) if out else "no node in the sample satisfies both conditions")
    print("of {} sampled error nodes: top-5 features all true at {}, top label true at {}, both at {}".format(
        len(vs), n_true5, n_lab, n_both))
    save_json(os.path.join(a.out_dir, "case_{}_{}.json".format(a.dataset, a.seed)),
              {"dataset": a.dataset, "seed": a.seed, "n_sampled": int(len(vs)),
               "n_top5_feature_all_true": n_true5, "n_top_label_true": n_lab, "n_both": n_both, "example": out})


def cmd_summarize(a):
    """Mean +- std over seeds of every numeric field, grouped by experiment and dataset."""
    # file names: localization_<dataset>_<seed>_<tag>.json, <experiment>_<dataset>_<seed>.json
    groups = {}
    for path in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
        parts = os.path.basename(path)[:-5].split("_")
        exp = parts[0]
        if exp == "localization":
            seed, tag, ds = parts[-2], parts[-1], "_".join(parts[1:-2])
        else:
            seed, tag, ds = parts[-1], "main", "_".join(parts[1:-1])
        groups.setdefault((exp, ds, tag), []).append(json.load(open(path)))

    def leaves(d, pre=""):
        """(dotted key, value) for every numeric leaf of a (nested) result dict."""
        for k, v in d.items():
            if isinstance(v, dict):
                yield from leaves(v, pre + k + ".")
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                yield pre + k, v

    skip = {"seed", "n_sampled", "n_errors_attributed", "budget", "n_corrected", "n_errors"}
    for (exp, ds, tag), runs in sorted(groups.items()):
        print("\n== {} / {} / {} ({} seed{})".format(exp, ds, tag, len(runs), "s" if len(runs) > 1 else ""))
        runs = sorted(runs, key=lambda r: r.get("seed", 0))
        keys = [k for k, _ in leaves(runs[0]) if k.rsplit(".", 1)[-1] not in skip and "iqde" not in k]
        for k in keys:
            vals = [dict(leaves(r)).get(k) for r in runs]
            if any(v is None for v in vals):
                continue
            if len(vals) > 1:
                print("  {:46s} {:.4f} +- {:.4f}".format(k, float(np.mean(vals)), float(np.std(vals))))
            else:
                print("  {:46s} {:.4f}".format(k, float(vals[0])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["localization", "cleaning", "bottleneck", "calibration", "case", "summarize"])
    ap.add_argument("--dataset", default="Cora", choices=DATASETS)
    ap.add_argument("--seeds", default="42,43,44", help="comma-separated; one JSON file per seed")
    ap.add_argument("--seed", type=int, default=42, help="seed for the case command")
    ap.add_argument("--noise", type=float, default=0.15, help="injection strength of the uniform protocol")
    ap.add_argument("--max-errors", type=int, default=100, help="error nodes attributed per run")
    ap.add_argument("--no-label-refine", action="store_true", help="screening mode: skip the exact label counterfactuals")
    ap.add_argument("--noise-mode", default="vgae", choices=["vgae", "heuristic", "oracle"],
                    help="feature-noise abduction (A1); oracle uses the injected noise")
    ap.add_argument("--backbone", default="GCN", choices=["GCN", "GAT", "GraphSAGE"], help="A3")
    ap.add_argument("--L", type=int, default=2, help="receptive-field depth for candidates (A4)")
    ap.add_argument("--ig-steps", type=int, default=None, help="integrated-gradients steps (A5); default: plain gradient")
    ap.add_argument("--decompose", action="store_true", help="cleaning: add the value-source / action-type split")
    ap.add_argument("--tag", default="main", help="localization: file-name tag for a variant, e.g. screening, ig20")
    ap.add_argument("--cache-dir", default="~/.pyg/datasets/Planetoid", help="PyG dataset root")
    ap.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--dir", default="results", help="summarize: directory with result JSON files")
    a = ap.parse_args()
    a.seeds = [int(s) for s in a.seeds.split(",")]
    a.cache_dir = os.path.expanduser(a.cache_dir)
    if a.dataset == "ogbn-arxiv" and a.cmd != "summarize" and (a.device == "auto" or not a.no_label_refine):
        ap.error("ogbn-arxiv runs in screening mode only: pass --device cpu --no-label-refine")
    {"localization": cmd_localization, "cleaning": cmd_cleaning, "bottleneck": cmd_bottleneck,
     "calibration": cmd_calibration, "case": cmd_case, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
