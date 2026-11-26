"""Backbone GNNs (GCN, GAT, GraphSAGE), training with early stopping, prediction."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv
from typing import Tuple


class GCN(nn.Module):
    """2-layer Graph Convolutional Network."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor = None) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index, edge_weight))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index, edge_weight)
        return x

    def get_embeddings(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Return intermediate embeddings for VGAE training."""
        x = F.relu(self.conv1(x, edge_index))
        return x


class GAT(nn.Module):
    """2-layer Graph Attention Network."""

    def __init__(
        self, in_channels: int, hidden_channels: int, out_channels: int,
        heads: int = 8, dropout: float = 0.5
    ):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class GraphSAGE(nn.Module):
    """2-layer GraphSAGE model."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, dropout: float = 0.5):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


def build_model(
    model_name: str, in_channels: int, hidden_channels: int, out_channels: int, dropout: float = 0.5
) -> nn.Module:
    """Factory function for GNN models."""
    models = {
        "GCN": GCN,
        "GAT": GAT,
        "GraphSAGE": GraphSAGE,
    }
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
    return models[model_name](in_channels, hidden_channels, out_channels, dropout=dropout)


def train_gnn(
    model: nn.Module,
    data,
    epochs: int = 200,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    patience: int = 20,
    verbose: bool = False,
) -> dict:
    """Train a GNN model with early stopping.

    Returns:
        dict with training history.
    """
    device = data.x.device
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_acc = 0.0
    best_model_state = None
    patience_counter = 0
    history = {"train_acc": [], "val_acc": [], "test_acc": 0.0, "best_epoch": 0}

    for epoch in range(1, epochs + 1):
        # Training
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        # Evaluation
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)
            pred = out.argmax(dim=1)

            train_acc = (pred[data.train_mask] == data.y[data.train_mask]).float().mean().item()
            val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()

        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            history["best_epoch"] = epoch
        else:
            patience_counter += 1

        if patience_counter >= patience:
            if verbose:
                print(f"  Early stopping at epoch {epoch}")
            break

    # Load best model
    model.load_state_dict(best_model_state)

    # Final test accuracy
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        pred = out.argmax(dim=1)
        test_acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()
    history["test_acc"] = test_acc

    return history


@torch.no_grad()
def get_predictions(model: nn.Module, data) -> Tuple:
    """Get model predictions and identify mispredicted test nodes.

    Returns:
        Tuple of (predictions, correct_mask, error_indices, logits).
    """
    model.eval()
    logits = model(data.x, data.edge_index)
    pred = logits.argmax(dim=1)

    test_mask = data.test_mask
    correct = pred[test_mask] == data.y[test_mask]
    error_indices = test_mask.nonzero(as_tuple=False).squeeze()
    error_indices = error_indices[~correct]

    return pred, correct, error_indices, logits
