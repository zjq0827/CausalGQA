# CausaGQA: Counterfactual Graph Data Quality Attribution

Code for **CausaGQA: Counterfactual Graph Data Quality Attribution for Reliable Graph Learning**.

Given a trained GNN and one of its mispredicted nodes, CausaGQA answers the question
*"which data-quality defects caused this error?"* with a ranked map of defect units, covering
feature noise, spurious and missing edges, and mislabeled training nodes in a single query.

This repository contains the running code of **our method only**. The comparison methods of the
paper (Random, Grad&times;Input, GNNExplainer, CF-lite), the plotting code, and the adversarial
(adaptive) evaluation protocol are not part of it.

---

## Contents

1. [Method in brief](#1-method-in-brief)
2. [Repository layout](#2-repository-layout)
3. [Installation](#3-installation)
4. [Datasets](#4-datasets)
5. [Defect injection](#5-defect-injection)
6. [Running the experiments](#6-running-the-experiments)
7. [Ablations](#7-ablations)
8. [Expected results](#8-expected-results)
9. [Reproducibility notes](#9-reproducibility-notes)
10. [Scope and limitations](#10-scope-and-limitations)

---

## 1. Method in brief

The three defect families are modeled as exogenous root variables of a Structural Causal Model of
graph data generation, so that correcting a defect is a well-defined intervention. The
**Individual Quality Defect Effect** of a unit $d$ for a mispredicted node $v$ is the counterfactual
*"would the prediction have been correct had $d$ alone been cleaned?"*. CausaGQA estimates it for
all candidate units of $v$'s receptive field as a signed loss reduction:

| Family | Candidate units | Score |
|---|---|---|
| Feature noise | feature entries $(i,k)$ of nodes in the receptive field | first-order estimate $\big[\partial\mathcal{L}_v/\partial X_{i,k}\cdot\hat\varepsilon_{i,k}\big]_+$, where $\hat\varepsilon$ is the abducted noise |
| Spurious / missing edges | observed edges, plus missing edges proposed by feature similarity | edge-weight relaxation: one backward pass w.r.t. edge weights gives $\partial\mathcal{L}_v/\partial w_e$ for all candidates |
| Mislabeled training nodes | training nodes in the receptive field | screening by disagreement &times; gradient relevance, then an exact warm-start counterfactual for the top candidates |

All families share one loss-reduction scale, so the map ranks them together.
**Abduction** of the feature noise uses a variational graph auto-encoder (VGAE) trained jointly with
a feature decoder on the observed graph: $\hat\varepsilon = X - g_X(Z)$.
Per-node maps are aggregated into the reference-standardized **Defect Impact Score** (DIS) per family.

The implementation is in `causagqa/attribution.py`; it is the code the paper's numbers come from.

## 2. Repository layout

```
causagqa-release/
├── run.py                    command-line entry point (all experiments)
├── causagqa/
│   ├── attribution.py        VGAE abduction, IQDE attribution (features / edges / labels), DIS
│   ├── data.py               dataset loading, splits, defect injection (uniform protocol)
│   ├── models.py             backbones (GCN, GAT, GraphSAGE), training with early stopping
│   ├── metrics.py            HR@k, MRR, edge hit rate within the candidate scope
│   └── pipeline.py           end-to-end pipelines: localization, cleaning, bottleneck, calibration
├── requirements.txt
├── LICENSE                   MIT
└── README.md
```

Results are written as JSON, one file per (dataset, seed), into `results/` (created on first run).

## 3. Installation

Tested with Python 3.14, PyTorch 2.14, PyTorch Geometric 2.8, NumPy 2.5 on macOS (Apple silicon).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # torch, torch_geometric, numpy; ogb is optional
```

PyTorch Geometric needs no compiled extensions for this code (pure-Python `GCNConv`, `GATConv`,
`SAGEConv`, `VGAE`). Any device works: pass `--device cuda`, `--device mps`, or `--device cpu`
(`auto` picks CUDA, then MPS, then CPU).

## 4. Datasets

| Name (argument) | Nodes | Features | Feature density | Split |
|---|---|---|---|---|
| `Cora` | 2,708 | 1,433 | 0.013 | public (Planetoid) |
| `CiteSeer` | 3,327 | 3,703 | 0.009 | public (Planetoid) |
| `PubMed` | 19,717 | 500 | 0.100 | public (Planetoid) |
| `AmazonComputers` | 13,752 | 767 | 0.348 | fixed, 20 train / 30 validation labels per class (no split is shipped) |
| `WikiCS` | 11,701 | 300 | 1.000 | public split 0 |
| `ogbn-arxiv` | 169,343 | 128 | dense | official OGB split; screening mode only |

Feature density is the fraction of nonzero feature entries. Features are used raw (no row
normalization). Cora, CiteSeer and PubMed are read from the Planetoid raw files; Amazon Computers
and WikiCS are downloaded through PyTorch Geometric on first use and cached under `--cache-dir`
(default `~/.pyg/datasets/Planetoid`). `ogbn-arxiv` requires the `ogb` package.

## 5. Defect injection

The **uniform protocol** injects all three families at strength $\rho$ (default 15%):

- feature noise: $\mathcal{N}(0,1)$ added to half of the feature dimensions of $\rho$ of the nodes;
- edge noise: removal of $\rho$ of the true edges, plus $\rho/2$ random spurious edges;
- label noise: symmetric flips on $\rho$ of the training nodes.

The three injections use seeds `seed`, `seed+1`, `seed+2`, so a run is fully determined by its seed.
`causagqa/data.py: inject_all` returns the ground truth (`feat_mask`, `feat_noise_values`,
`edge_fp_edges`, `edge_fn_edges`, `label_defect_mask`) that the metrics use.

## 6. Running the experiments

Each command takes a dataset, a list of seeds, and writes one JSON file per seed into `--out-dir`.

| Command | Paper | What it does | Output |
|---|---|---|---|
| `localization` | RQ1, RQ5 | train the GCN on the noisy graph, attribute the sampled error nodes, report HR@k, MRR, per-node time | `localization_<dataset>_<seed>_<tag>.json` |
| `calibration` | RQ2 | protocol property: revert each injected edge in the error node's scope individually and measure the exact loss change | `calibration_<dataset>_<seed>.json` |
| `cleaning` | RQ3 | correct the top-$b$ ranked units, retrain from scratch with a fixed seed, report relative recovery | `cleaning_<dataset>_<seed>.json` |
| `bottleneck` | RQ4 | for variants with one family injected at 30% and the others at 5%, rank the families by DIS | `bottleneck_<dataset>_<seed>.json` |
| `case` | case study | print one attribution map in detail | `case_<dataset>_<seed>.json` |
| `summarize` | | mean &plusmn; std over seeds of every numeric field | terminal |

```bash
# localization on the five full-protocol graphs, three seeds each
for d in Cora CiteSeer PubMed AmazonComputers WikiCS; do
  python run.py localization --dataset $d --seeds 42,43,44
done

python run.py calibration --dataset Cora   --seeds 42,43,44
python run.py cleaning     --dataset Cora   --seeds 42,43,44 --decompose
python run.py bottleneck   --dataset PubMed --seeds 42,43,44
python run.py case         --dataset Cora   --seed 42
python run.py summarize    --dir results

# scale: screening mode, CPU
python run.py localization --dataset ogbn-arxiv --seeds 42 --max-errors 50 --device cpu --no-label-refine --tag screening
```

**Protocol defaults** (identical to the paper): 100 sampled error nodes per run (60 for
`bottleneck`, 50 for `calibration`), three seeds 42–44, backbone 2-layer GCN with 256 hidden units,
Adam, early stopping. CausaGQA's hyperparameters were selected on a development split (Cora, seed 42)
and are fixed: VGAE abduction, refinement budget 8 candidates &times; 30 fine-tuning epochs, 150
similarity-prefiltered missing-edge candidates, top-30/20/10 returned units per family,
receptive-field depth $L=2$.

**Main output fields** of `localization`:

| Field | Meaning |
|---|---|
| `HR@k.feature`, `MRR.feature` | a true injected feature noise is in the top-$k$ feature units |
| `FP_HR@k`, `FN_HR@k` | a true spurious / missing edge is in the top-$k$ edge units (ground truth restricted to the candidate scope) |
| `HR@k.label`, `MRR.label` | a true mislabeled training node is in the top-$k$ label units |
| `time_per_node` | attribution time per error node, including the label refinement when enabled |
| `n_rf_nodes_mean`, `test_acc` | mean receptive-field size; test accuracy of the trained backbone |

## 7. Ablations

Each ablation is a flag of the `localization` command (seed 42, 60 error nodes unless stated).

| Paper | Command option | Note |
|---|---|---|
| A1 noise inference | `--noise-mode vgae \| heuristic \| oracle` | `oracle` uses the injected noise (upper reference) |
| A2 injection rate | `--noise 0.05` (also 0.10, 0.15, 0.20) | run once per rate |
| A3 backbone | `--backbone GCN \| GAT \| GraphSAGE` | GAT and GraphSAGE have no edge-weight relaxation: feature and label scores only |
| A4 candidate depth | `--L 2 \| 3 \| 4` | receptive-field depth of the candidate scope |
| A5 integrated gradients | `--ig-steps 20` | integrates the feature gradient along the correction path |
| A7 label refinement | `--no-label-refine` | screening mode; compare with the default run on the same seed |
| cleaning decomposition | `cleaning --decompose` | splits the corrections by value source and by action type |

Use `--tag <name>` to keep variant outputs apart, e.g.
`--no-label-refine --tag screening`.

## 8. Expected results

Numbers below are from the paper; HR@5 in %, mean &plusmn; std over seeds 42–44, 100 error nodes.

**Localization (CausaGQA)**

| Dataset | Feature HR@5 | Spurious-edge HR@5 | Label HR@5 | Label MRR | Time / node |
|---|---|---|---|---|---|
| CiteSeer | 40.0 &plusmn; 3.7 | 12.7 &plusmn; 4.5 | 35.7 &plusmn; 6.9 | 0.296 | 0.27 s |
| Cora | 53.7 &plusmn; 5.8 | 19.3 &plusmn; 1.2 | 58.0 &plusmn; 2.4 | 0.463 | 0.42 s |
| PubMed | 72.7 &plusmn; 2.1 | 19.7 &plusmn; 3.7 | 67.3 &plusmn; 4.5 | 0.505 | 2.55 s |
| AmazonComputers | 67.0 &plusmn; 5.7 | 67.3 &plusmn; 5.2 | 57.0 &plusmn; 8.3 | 0.517 | 6.1 s |
| WikiCS | 81.3 &plusmn; 3.3 | 69.7 &plusmn; 3.4 | 81.7 &plusmn; 5.2 | 0.613 | 13.0 s |

Missing-edge HR@5 is at most 0.7% on every dataset. Times are measured on an Apple GPU (MPS) and
include the exact label refinement.

**Targeted cleaning** (relative recovery of the accuracy gap, in %, for corrected fractions
$b = 0.01, 0.03, 0.05, 0.10, 0.15$ of the candidate pool)

| Dataset | Strategy | b=0.01 | 0.03 | 0.05 | 0.10 | 0.15 |
|---|---|---|---|---|---|---|
| Cora | `causagqa_feat` (features only) | −0.4 | +9.1 | +7.2 | +12.1 | +17.3 |
| CiteSeer | `causagqa_feat` | −3.8 | −0.5 | +3.9 | +5.6 | +6.6 |
| PubMed | `causagqa_feat` | +0.8 | +2.4 | +8.1 | +10.0 | +20.4 |
| WikiCS | `causagqa` (all families) | +4.5 | +6.4 | +9.4 | +6.1 | +7.0 |
| AmazonComputers | both | within seed noise (std 11–41 pp) | | | | |

Decomposition on Cora at $b=0.15$ (`--decompose`): true values on the selected units +4.2%,
estimated values on truly-defective units −3.3%, feature corrections of the same slice +15.1%,
edge/label corrections of the same slice −14.4%.

**Bottleneck discovery**: the dominant family is identified in 2/9 (Cora), 2/9 (CiteSeer), 7/9
(PubMed), 7/9 (AmazonComputers) and 8/9 (WikiCS) variant &times; seed combinations.

**Edge calibration** (share of injected edges that change the correct-class loss by more than 0.01;
share whose single reversion flips the prediction): Cora 41.2% / 8.5%, CiteSeer 37.3% / 14.6%,
PubMed 34.1% / 9.4%, AmazonComputers 6.0% / 0.4%, WikiCS 5.0% / 0.5%.

**Ablations** (feature HR@5 on Cora unless stated)

| Ablation | Result |
|---|---|
| A1 noise inference, VGAE / median heuristic / oracle | Cora 56.7 / 50.0 / 66.7; CiteSeer 33.3 / 23.3 / 48.3; PubMed 71.7 / 70.0 / 65.0; AmazonComputers 71.7 / 55.0 / 86.7; WikiCS 85.0 / 85.0 / 91.7 |
| A2 injection rate 0.05 → 0.20 | Cora 25.0 → 68.3; CiteSeer 6.7 → 38.3; PubMed 63.3 → 83.3; AmazonComputers 30.0 → 60.0; WikiCS 71.7 → 95.0 |
| A3 backbone GCN / GAT / GraphSAGE | feature 56.7 / 50.0 / 55.0; label 56.7 / 65.0 / 46.7 |
| A4 depth L = 2 / 3 / 4 | 56.7 each; time 0.42 / 0.66 / 0.89 s per node |
| A5 integrated gradients, 20 steps | 56.7 at 1.2&times; the time |
| A7 label refinement, MRR off → on | Cora 0.434 → 0.461; CiteSeer 0.290 → 0.296; PubMed 0.523 → 0.560; time 0.017 → 0.49 s, 0.021 → 0.32 s, 0.053 → 2.98 s per node |

## 9. Reproducibility notes

- **Run-to-run variation on GPU.** Training on Apple's MPS is not bit-reproducible, so two runs of
  the same configuration can sample slightly different error nodes. Most metrics move by well
  under 1 pp, but label MRR on PubMed varied by about 0.08 between two identical runs. Compare
  configurations on the same seed, and average over the three seeds.
- **CPU** gives deterministic runs and is the safest way to reproduce a table.
- **Dense graphs.** The VGAE is trained on CPU for `AmazonComputers` and `WikiCS` even when the rest
  runs on MPS (per-epoch negative sampling is pathologically slow on MPS there); this is handled
  automatically by `vgae_device_for`.
- **Cost.** With the label refinement enabled, attribution takes 0.4–13 s per error node on the five
  graphs, nearly all of it in the refinement. `--no-label-refine` brings this down to 0.02–0.26 s per node.
  One seed of `localization` (100 error nodes) takes about 1 minute on the citation graphs, 5 minutes
  on PubMed, 12 minutes on AmazonComputers, and 25 minutes on WikiCS, on an Apple GPU.
- **`ogbn-arxiv`** must run with `--device cpu --no-label-refine`; the command refuses other settings.

## 10. Scope and limitations

- **Comparison methods are not included.** The paper's tables also list Random, Grad&times;Input,
  GNNExplainer and CF-lite; they are not part of this release, so the ratios against them (for
  example the label MRR ratio to random ranking) cannot be recomputed from this code alone.
- **Not included:** the adversarial (Nettack-style) protocol of RQ2, the feature–edge interaction
  audit, and all figures.
- **Known weak spots, as reported in the paper:** on sparse bag-of-words graphs the feature ranking
  trails mask-based explainers; missing edges are essentially not recoverable under uniform
  injection; spurious-edge localization is weak on the citation graphs, where injected edges are
  mostly causally inert; the label refinement was selected on the Cora development split and gives
  only a small MRR gain elsewhere.
- The release was exercised end to end on Cora (all commands) and is the verbatim code used for
  all five graphs; the `ogbn-arxiv` loader is ported from the paper's scale run.

## License and citation

Released under the [MIT License](LICENSE).

If you use this code, please cite the paper (reference to be added).
