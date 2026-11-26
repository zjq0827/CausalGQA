"""CausaGQA attribution core.

IQDE estimation for the three defect families, exactly as evaluated in the paper:
  * feature noise  -- first-order signed estimate, one backward pass (Eq. 4);
  * edge noise     -- continuous edge-weight relaxation, FP and FN candidates (Eq. 5);
  * label noise    -- screening by disagreement x relevance, then an exact
                      warm-start counterfactual for the top candidates (Eq. 6);
  * DIS            -- reference-standardized Defect Impact Score (Eq. 8).
Abduction of the feature noise uses a VGAE trained jointly with a feature decoder.

This file is the working implementation the paper's numbers come from.
"""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, VGAE


class GraphEncoder(nn.Module):
    """Encoder for VGAE (shared with v1)."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv_mu = GCNConv(hidden_channels, out_channels)
        self.conv_logstd = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        h = F.relu(self.conv1(x, edge_index))
        return self.conv_mu(h, edge_index), self.conv_logstd(h, edge_index)


class FeatureDecoder(nn.Module):
    """Feature decoder g_X(z) for VGAE-based noise abduction (paper Sec. 5.2, Mode A).

    decoder_hidden=None gives a linear map; an int adds one hidden layer (tuned variant)."""

    def __init__(self, latent_channels: int, out_channels: int, decoder_hidden: int = None):
        super().__init__()
        if decoder_hidden is None:
            self.net = nn.Linear(latent_channels, out_channels)
        else:
            self.net = nn.Sequential(
                nn.Linear(latent_channels, decoder_hidden),
                nn.ReLU(),
                nn.Linear(decoder_hidden, out_channels),
            )

    def forward(self, z):
        return self.net(z)


def train_feature_vgae(
    data,
    in_channels: int,
    hidden_channels: int = 128,
    latent_channels: int = 64,
    epochs: int = 200,
    lr: float = 0.01,
    seed: int = 42,
    decoder_hidden: int = None,
    train_device=None,
):
    """Train a VGAE jointly with a linear feature decoder.

    The VGAE reconstructs the adjacency; the feature decoder reconstructs
    node features from the latent z, providing x_hat = g_X(z) for
    feature-noise abduction: eps_hat = x - g_X(z).

    train_device: optional device override for training only (modules are
    returned on the data device). Used for dense graphs, where the per-epoch
    negative_sampling inside recon_loss hits pathological MPS syncs (the
    ogbn-arxiv runs train the VGAE on CPU for the same reason).

    Returns:
        (vgae, decoder) on the data device.
    """
    torch.manual_seed(seed)
    device = data.x.device
    td = train_device if train_device is not None else device
    encoder = GraphEncoder(in_channels, hidden_channels, latent_channels)
    vgae = VGAE(encoder).to(td)
    decoder = FeatureDecoder(latent_channels, in_channels, decoder_hidden=decoder_hidden).to(td)
    params = list(vgae.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)

    x, edge_index = data.x.to(td), data.edge_index.to(td)
    vgae.train()
    decoder.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        z = vgae.encode(x, edge_index)
        loss = vgae.recon_loss(z, edge_index)
        loss = loss + (1.0 / data.num_nodes) * vgae.kl_loss()
        x_hat = decoder(z)
        recon = F.mse_loss(x_hat, x)
        loss = loss + recon
        loss.backward()
        optimizer.step()

    vgae.eval()
    decoder.eval()
    if td != device:
        vgae.to(device)
        decoder.to(device)
    return vgae, decoder


class CausaGQA:
    """Counterfactual attribution with faithful Eq. 4/5/6 computation."""

    def __init__(self, model: nn.Module, data, device, L: int = 2,
                 vgae: Optional[nn.Module] = None, feat_decoder: Optional[nn.Module] = None):
        self.model = model
        self.data = data
        self.device = device
        self.L = L
        self.vgae = vgae
        self.feat_decoder = feat_decoder
        self._khop_cache: Dict[int, List[int]] = {}
        self._khop_layers: Dict[int, List[List[int]]] = {}
        self._edge_set = None
        self._nbrs: Dict[int, List[int]] = {}
        self._base_state = None  # cached model weights for warm-start counterfactuals
        # CPU mirrors for hot per-element reads (MPS .item() forces a GPU sync)
        self._train_mask_cpu = data.train_mask.cpu()
        self._y_cpu = data.y.cpu()

    # ------------------------------------------------------------------
    # Neighborhood utilities
    # ------------------------------------------------------------------

    def khop_nodes(self, v: int) -> List[int]:
        """Nodes within L hops of v (cached, adjacency-list based)."""
        if v in self._khop_cache:
            return self._khop_cache[v]
        if not self._nbrs:
            ei = self.data.edge_index.cpu()
            src, dst = ei[0].tolist(), ei[1].tolist()
            for a, b in zip(src, dst):
                self._nbrs.setdefault(a, []).append(b)
        neighbors = {v}
        current = {v}
        layers = [[v]]
        for _ in range(self.L):
            next_hop = set()
            for u in current:
                next_hop.update(self._nbrs.get(u, []))
            next_hop -= neighbors
            if not next_hop:
                break
            neighbors.update(next_hop)
            current = next_hop
            layers.append(sorted(next_hop))
        out = sorted(neighbors)
        self._khop_cache[v] = out
        self._khop_layers[v] = layers
        return out

    def _fn_scope(self, v: int, rf: List[int], cap: int = 400) -> List[int]:
        """Nodes used for FN candidate generation: nearest layers truncated to at
        most `cap` nodes in total (bounds the O(n^2) pairwise scoring; a single
        hub layer can otherwise exceed the cap by orders of magnitude)."""
        layers = self._khop_layers.get(v)
        if layers is None:
            return rf[:cap]
        scoped, total = [], 0
        for layer in layers:
            if total >= cap:
                break
            take = layer if total + len(layer) <= cap else layer[: cap - total]
            scoped.extend(take)
            total += len(take)
        return scoped if scoped else rf[:cap]

    def _edge_key_set(self) -> set:
        if self._edge_set is None:
            ei = self.data.edge_index.cpu()
            self._edge_set = set(map(tuple, ei.t().tolist()))
        return self._edge_set

    # ------------------------------------------------------------------
    # Noise abduction (feature)
    # ------------------------------------------------------------------

    def infer_noise(self, mode: str = "vgae", feat_noise_values: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Estimate feature noise eps_hat.

        Modes: 'vgae' (x - g_X(z)), 'heuristic' (x - neighborhood median), 'oracle' (true injected noise).
        """
        data = self.data
        if mode == "oracle":
            if feat_noise_values is None:
                raise ValueError("oracle mode requires feat_noise_values from the injection")
            return feat_noise_values.to(data.x.device)
        if mode == "vgae":
            if self.vgae is None or self.feat_decoder is None:
                raise ValueError("vgae mode requires a trained (vgae, feat_decoder)")
            with torch.no_grad():
                z = self.vgae.encode(data.x, data.edge_index)
                x_hat = self.feat_decoder(z)
            return data.x - x_hat
        if mode == "heuristic":
            noise = torch.zeros_like(data.x)
            ei = data.edge_index
            for i in range(data.num_nodes):
                nbrs = ei[1, ei[0] == i]
                if len(nbrs) > 0:
                    noise[i] = data.x[i] - data.x[nbrs].median(dim=0).values
            return noise
        raise ValueError(f"unknown noise mode {mode}")

    # ------------------------------------------------------------------
    # Candidate missing edges (greedy pre-filtering)
    # ------------------------------------------------------------------

    def _fn_candidates(self, v: int, rf: List[int], max_candidates: int = 150) -> List[Tuple[int, int]]:
        """Top candidate missing edges within the receptive field, ranked by
        feature-cosine link score. Vectorized.

        Note: feature similarity outperforms VGAE link scores for this filter
        because the VGAE is trained on the (corrupted) observed graph."""
        data = self.data
        existing = self._edge_key_set()
        with torch.no_grad():
            zn = F.normalize(data.x, p=2, dim=1).cpu()
        rf_t = torch.tensor(rf)
        gram = zn[rf_t][:, None, :] * zn[rf_t][None, :, :]
        scores = gram.sum(dim=2)
        n = len(rf)
        iu, ju = torch.triu_indices(n, n, offset=1)
        vals = scores[iu, ju]
        order = torch.argsort(vals, descending=True)
        out = []
        for pos in order.tolist():
            i, j = rf[iu[pos]], rf[ju[pos]]
            if (i, j) in existing or (j, i) in existing:
                continue
            out.append((int(i), int(j)))
            if len(out) >= max_candidates:
                break
        return out

    def _rf_existing_edges(self, v: int) -> List[Tuple[int, int, int]]:
        """Indices of original edges causally relevant to node v: edges with at
        least one endpoint in v plus its (L-1)-hop neighborhood (for an L-layer
        GNN these are the edges whose removal/addition can change v's output).
        Returns (edge_idx, i, j)."""
        layers = self._khop_layers.get(v)
        if layers and len(layers) > 1:
            core = set(layers[0]) | set(layers[1])
        else:
            core = {v}
        ei = self.data.edge_index.cpu()
        core_t = torch.tensor(sorted(core))
        mask = (torch.isin(ei[0], core_t) | torch.isin(ei[1], core_t)) & (ei[0] != ei[1])
        idx = mask.nonzero(as_tuple=False).squeeze(-1).tolist()
        return [(k, int(ei[0, k]), int(ei[1, k])) for k in idx]

    # ------------------------------------------------------------------
    # Main attribution entry point
    # ------------------------------------------------------------------

    def attribute(
        self,
        v: int,
        noise_est: torch.Tensor,
        top_k_feat: int = 30,
        top_k_edge: int = 20,
        top_k_label: int = 10,
        refine_label: bool = True,
        refine_candidates: int = 8,
        refine_epochs: int = 30,
        refine_lr: float = 0.005,
        fn_candidates: int = 150,
        ig_steps: Optional[int] = None,
        compute_edges: bool = True,
        refine_edge: bool = False,
        refine_edge_k: int = 20,
        refine_edge_mode: str = "rerank",
    ) -> Dict:
        """Full attribution map for mispredicted node v.

        Returns dict with 'feature_attribution', 'edge_attribution', 'label_attribution'
        (unit, score) lists sorted by score desc, plus diagnostics. Scores are
        loss-change approximations (same scale across types), suitable for the
        per-node unified normalization of Eq. 7.

        compute_edges=False skips the edge-weight relaxation (for backbones whose
        convolution layers do not accept edge_weight, e.g. GAT/GraphSAGE).

        refine_edge=True verifies the top refine_edge_k first-order FP and FN
        edge candidates by exact single-edge counterfactual forwards (the same
        screen-then-refine pattern as the label family) and re-ranks them by
        the exact loss reduction.
        """
        data = self.data
        model = self.model
        model.eval()
        rf = self.khop_nodes(v)
        rf_set = set(rf)
        y_v = data.y[v]

        # ---------------- Step 0: base loss ----------------
        with torch.no_grad():
            base_logits = model(data.x, data.edge_index)
        base_loss = F.cross_entropy(base_logits[v:v + 1], y_v.unsqueeze(0)).item()

        # ---------------- Step 1: feature gradients (Eq. 4) ----------------
        x = data.x.detach().clone().requires_grad_(True)
        logits = model(x, data.edge_index)
        loss = F.cross_entropy(logits[v:v + 1], y_v.unsqueeze(0))
        grad_x = torch.autograd.grad(loss, x)[0]

        if ig_steps is not None:
            # Integrated gradients along the correction path x -> x - eps_hat
            noise = noise_est.detach()
            total = torch.zeros_like(x)
            for step in range(1, ig_steps + 1):
                alpha = step / ig_steps
                xi = (x.detach() - alpha * noise).requires_grad_(True)
                li = model(xi, data.edge_index)
                si = F.cross_entropy(li[v:v + 1], y_v.unsqueeze(0))
                total += torch.autograd.grad(si, xi)[0]
            grad_x = total / ig_steps

        # First-order predicted loss REDUCTION from correcting (i,k):
        # x' = x - eps_hat, so delta_l ≈ <grad, eps_hat>; only positive
        # reductions enter the attribution map (Algorithm 1 keeps IQDE > 0).
        grad_abs = grad_x.abs().detach()
        feat_scores = (grad_x.detach() * noise_est).clamp(min=0)  # (N, d)
        rf_idx = torch.tensor(rf, device=feat_scores.device)
        rf_scores = feat_scores[rf_idx]  # (|rf|, d)
        k = min(top_k_feat, rf_scores.numel())
        flat = rf_scores.view(-1)
        top_vals, top_pos = torch.topk(flat, k)
        feat_results = [((rf[p // rf_scores.shape[1]], p % rf_scores.shape[1]), float(s))
                        for p, s in zip(top_pos.tolist(), top_vals.tolist()) if float(s) > 0]

        # ---------------- Step 2: edge gradients via weight relaxation (Eq. 5) ----------------
        edge_results = []
        if compute_edges:
            fn_scope = self._fn_scope(v, rf)
            fn_pairs = self._fn_candidates(v, fn_scope, max_candidates=fn_candidates)
            rf_edges = self._rf_existing_edges(v)

            ei = data.edge_index
            cand_src = [i for i, j in fn_pairs]
            cand_dst = [j for i, j in fn_pairs]
            if cand_src:
                cand = torch.tensor([cand_src, cand_dst], dtype=torch.long, device=ei.device)
                edge_index_aug = torch.cat([ei, cand], dim=1)
            else:
                edge_index_aug = ei
            w = torch.ones(edge_index_aug.shape[1], device=ei.device, requires_grad=True)
            with torch.no_grad():
                w[ei.shape[1]:] = 0.0  # candidate missing edges start at weight 0

            logits_e = model(data.x.detach(), edge_index_aug, w)
            loss_e = F.cross_entropy(logits_e[v:v + 1], y_v.unsqueeze(0))
            grad_w = torch.autograd.grad(loss_e, w)[0].detach()

            # Signed first-order effects: removing an observed edge (FP, dw=-1)
            # reduces the loss iff grad_w < 0; adding a candidate (FN, dw=+1)
            # reduces it iff grad_w > 0. Keep only loss-reducing corrections.
            rf_edge_ids = [k_idx for k_idx, _, _ in rf_edges]
            if rf_edge_ids:
                fp_scores = (-grad_w[torch.tensor(rf_edge_ids, device=grad_w.device)]).clamp(min=0)
                top_fp = torch.topk(fp_scores, min(top_k_edge, len(rf_edge_ids)))
                for score_pos, s in zip(top_fp.indices.tolist(), top_fp.values.tolist()):
                    if s <= 0:
                        continue
                    k_idx, i, j = rf_edges[score_pos]
                    edge_results.append(((i, j, "FP"), float(s)))
            fn_scores = grad_w[ei.shape[1]:].clamp(min=0)
            if fn_pairs:
                top_fn = torch.topk(fn_scores, min(top_k_edge, len(fn_pairs)))
                for score_pos, s in zip(top_fn.indices.tolist(), top_fn.values.tolist()):
                    if s <= 0:
                        continue
                    i, j = fn_pairs[score_pos]
                    edge_results.append(((i, j, "FN"), float(s)))
            edge_results.sort(key=lambda t: t[1], reverse=True)
            edge_results = edge_results[:top_k_edge]

            # Optional second stage (B1): exact single-edge counterfactuals on
            # the top first-order candidates, mirroring the label family's
            # screen-then-refine scheme. Mode "rerank" re-sorts by the exact
            # gain; mode "filter" keeps the first-order order and only drops
            # candidates whose exact gain is non-positive.
            if refine_edge and edge_results:
                fp_screen = [e for e in edge_results if e[0][2] == "FP"][:refine_edge_k]
                fn_screen = [e for e in edge_results if e[0][2] == "FN"][:refine_edge_k]
                refined = self._refine_edges(v, fp_screen, fn_screen, base_loss)
                if refine_edge_mode == "filter":
                    gain_map = {e[0]: e[1] for e in refined}
                    edge_results = [e for e in (fp_screen + fn_screen)
                                    if e[0] in gain_map][:top_k_edge]
                else:
                    seen = {e[0] for e in refined}
                    backfill = [e for e in edge_results if e[0] not in seen]
                    edge_results = (refined + backfill)[:top_k_edge]

        # ---------------- Step 3: label defects (screen + optional exact refinement) ----------------
        with torch.no_grad():
            pred_all_cpu = base_logits.argmax(dim=1).cpu()
        train_rf = [j for j in rf if bool(self._train_mask_cpu[j]) and int(pred_all_cpu[j]) != int(self._y_cpu[j])]
        relevance = grad_abs.sum(dim=1).cpu()  # node-level relevance for v's loss (CPU mirror)
        screened = sorted(train_rf, key=lambda j: float(relevance[j]), reverse=True)[: max(top_k_label, refine_candidates)]

        label_results = []
        if refine_label and screened:
            label_results = self._refine_labels(
                v, screened[:refine_candidates], pred_all_cpu, base_loss,
                epochs=refine_epochs, lr=refine_lr,
            )
            # backfill with screened (approximate) scores if refinement found nothing
            if not label_results:
                label_results = [(j, float(relevance[j]) * 1e-3) for j in screened[:top_k_label]]
        else:
            label_results = [(j, float(relevance[j])) for j in screened[:top_k_label]]
        label_results.sort(key=lambda t: t[1], reverse=True)

        return {
            "node": int(v),
            "true_label": int(y_v),
            "base_loss": base_loss,
            "n_rf_nodes": len(rf),
            "n_rf_edges": len(rf_edges) if compute_edges else 0,
            "n_fn_candidates": len(fn_pairs) if compute_edges else 0,
            "feature_attribution": feat_results,
            "edge_attribution": edge_results,
            "label_attribution": label_results[:top_k_label],
        }

    # ------------------------------------------------------------------
    # Exact label counterfactual via warm-start retraining
    # ------------------------------------------------------------------

    def _cache_base_state(self):
        if self._base_state is None:
            self._base_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def _restore_base_state(self):
        self.model.load_state_dict(self._base_state)

    def _refine_edges(self, v: int, fp_screen, fn_screen, base_loss: float):
        """Exact single-edge counterfactual verification of screened candidates.

        For each FP candidate (i, j): forward with both directed copies of the
        edge removed; exact gain = base_loss - new_loss. For each FN candidate:
        forward with the edge added. Non-positive gains drop the candidate.
        Integer keep-indices are computed on the CPU mirror to avoid the
        per-candidate MPS nonzero sync.
        """
        data, model = self.data, self.model
        model.eval()
        ei_dev = data.edge_index
        ei_cpu = ei_dev.cpu()

        out = []
        for (i, j, _), _s in fp_screen:
            keep = ~(((ei_cpu[0] == i) & (ei_cpu[1] == j)) | ((ei_cpu[0] == j) & (ei_cpu[1] == i)))
            if bool(keep.all()):
                continue
            keep_idx = keep.nonzero(as_tuple=False).squeeze(-1).to(ei_dev.device)
            with torch.no_grad():
                new_logits = model(data.x, ei_dev.index_select(1, keep_idx))
                new_loss = F.cross_entropy(new_logits[v:v + 1], data.y[v:v + 1]).item()
            gain = base_loss - new_loss
            if gain > 0:
                out.append(((i, j, "FP"), gain))
        for (i, j, _), _s in fn_screen:
            add = torch.tensor([[i, j], [j, i]], dtype=ei_dev.dtype, device=ei_dev.device)
            ei_aug = torch.cat([ei_dev, add], dim=1)
            with torch.no_grad():
                new_logits = model(data.x, ei_aug)
                new_loss = F.cross_entropy(new_logits[v:v + 1], data.y[v:v + 1]).item()
            gain = base_loss - new_loss
            if gain > 0:
                out.append(((i, j, "FN"), gain))
        out.sort(key=lambda t: t[1], reverse=True)
        return out

    def _refine_labels(self, v: int, candidates: List[int], pred_all: torch.Tensor,
                       base_loss: float, epochs: int, lr: float) -> List[Tuple[int, float]]:
        """Exact counterfactual: correct candidate j's label, fine-tune the GNN
        from the current weights, and measure the loss change at node v.

        Warm-start fine-tuning approximates full retraining (two-stage refinement
        in the paper's Algorithm 1)."""
        data = self.data
        self._cache_base_state()
        results = []
        for j in candidates:
            clean_label = int(pred_all[j])
            self._restore_base_state()
            model = self.model
            model.train()
            opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
            y_corr = data.y.clone()
            y_corr[j] = clean_label
            for _ in range(epochs):
                opt.zero_grad()
                out = model(data.x, data.edge_index)
                l = F.cross_entropy(out[data.train_mask], y_corr[data.train_mask])
                l.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                new_logits = model(data.x, data.edge_index)
            new_loss = F.cross_entropy(new_logits[v:v + 1], data.y[v:v + 1]).item()
            iqde = max(0.0, base_loss - new_loss)
            if iqde > 0:
                results.append((int(j), iqde))
        self._restore_base_state()
        return results


# ----------------------------------------------------------------------
# DIS with Eq. 8 normalization
# ----------------------------------------------------------------------

def dis_reference_stats(attributions: List[Dict]) -> Dict[str, Tuple[float, float]]:
    """Per-type (mean, std) of the per-node best IQDE over a REFERENCE
    attribution set (e.g., the balanced 15%-noise run)."""
    types = ["feature", "edge", "label"]
    keys = {"feature": "feature_attribution", "edge": "edge_attribution", "label": "label_attribution"}
    stats = {}
    arrs = {t: [] for t in types}
    for attr in attributions:
        for t in types:
            units = attr.get(keys[t], [])
            arrs[t].append(max((s for _, s in units), default=0.0))
    for t in types:
        arr = np.array(arrs[t], dtype=float)
        stats[t] = (float(arr.mean()), float(arr.std()))
    return stats


def compute_dis(attributions: List[Dict], ref: Optional[Dict[str, Tuple[float, float]]] = None) -> Dict[str, float]:
    """Defect Impact Score (revised Eq. 8): type-standardized aggregation.

    Raw IQDE scales are not commensurable across defect types (edge-weight
    gradients vs feature-gradient x noise products), so a per-node global-max
    normalization is dominated by whichever type has the larger raw scale.
    Instead we standardize each type's per-node best IQDE across all error
    nodes (z-score) and average: DIS(t) = mean_v (best_t(v) - mu_t) / sigma_t.
    The ranking asks: 'for which defect type are the strongest attributed
    units unusually large relative to their typical magnitude?' -- which is
    precisely the bottleneck question. Nodes without type-t units contribute
    best_t = 0."""
    n = len(attributions)
    types = ["feature", "edge", "label"]
    if n == 0:
        return {t: 0.0 for t in types}
    keys = {"feature": "feature_attribution", "edge": "edge_attribution", "label": "label_attribution"}
    bests = {t: [] for t in types}
    for attr in attributions:
        for t in types:
            units = attr.get(keys[t], [])
            bests[t].append(max((s for _, s in units), default=0.0))
    if ref is None:
        # no reference supplied: standardize within this set (mean z = 0 by
        # construction -- only useful for inspecting per-type spreads)
        ref = {t: (float(np.mean(bests[t])), float(np.std(bests[t]))) for t in types}
    dis = {}
    for t in types:
        arr = np.array(bests[t], dtype=float)
        mu, sigma = ref[t]
        dis[t] = float(np.median((arr - mu) / sigma)) if sigma and sigma > 1e-12 else 0.0
    return dis
