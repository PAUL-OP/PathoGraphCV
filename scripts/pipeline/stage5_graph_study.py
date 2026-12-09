"""Phase 1 controlled spatial graph study: MLP vs GCN vs GATv2 vs shuffled-edge GATv2."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import f1_score

from src.evaluation.bootstrap import patient_bootstrap_ci
from src.evaluation.metrics import compute_metrics
from src.graph.builder import build_image_graphs, collate_graphs
from src.models.graph_models import NodeGATv2, NodeGCN, NodeMLP


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_model(kind: str, in_dim: int, heads: int = 4, dropout: float = 0.3):
    if kind == "mlp":
        return NodeMLP(in_dim, hidden_dim=128, dropout=dropout)
    if kind == "gcn":
        return NodeGCN(in_dim, hidden_dim=128, dropout=dropout)
    if kind == "gatv2":
        return NodeGATv2(in_dim, hidden_dim=128, heads=heads, dropout=dropout)
    raise ValueError(kind)


@torch.no_grad()
def fast_val_f1(model, x, y_np, edge_index, edge_attr):
    model.eval()
    pred = model(x, edge_index, edge_attr).argmax(dim=1).cpu().numpy()
    return float(f1_score(y_np, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))


@torch.no_grad()
def eval_batched(model, x, y, edge_index, edge_attr, pats):
    model.eval()
    logits = model(x, edge_index, edge_attr)
    probs = F.softmax(logits, dim=1).cpu().numpy()
    y_np = y.cpu().numpy()
    return compute_metrics(y_np, probs), y_np, probs, pats


def run_one(kind: str, graphs_by_split, seed: int, heads: int = 4, epochs: int = 80, lr: float = 1e-3):
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    in_dim = graphs_by_split["train"][0].x.size(1)
    model = make_model(kind, in_dim, heads=heads).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_x, tr_y, tr_ei, tr_ea = [t.to(device) for t in collate_graphs(graphs_by_split["train"])]
    va_x, va_y, va_ei, va_ea = [t.to(device) for t in collate_graphs(graphs_by_split["val"])]
    te_x, te_y, te_ei, te_ea = [t.to(device) for t in collate_graphs(graphs_by_split["test"])]
    va_y_np = va_y.cpu().numpy()
    va_pats = np.concatenate([np.full(len(g.y), g.patient) for g in graphs_by_split["val"]])
    te_pats = np.concatenate([np.full(len(g.y), g.patient) for g in graphs_by_split["test"]])

    best_val_f1, best_state, best_epoch = -1.0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(tr_x, tr_ei, tr_ea)
        loss = F.cross_entropy(logits, tr_y)
        loss.backward()
        opt.step()
        sched.step()

        vf1 = fast_val_f1(model, va_x, va_y_np, va_ei, va_ea)
        if vf1 > best_val_f1:
            best_val_f1 = vf1
            best_epoch = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_m, _, _, _ = eval_batched(model, va_x, va_y, va_ei, va_ea, va_pats)
    test_m, test_y, test_probs, test_pats = eval_batched(model, te_x, te_y, te_ei, te_ea, te_pats)
    return {"best_epoch": best_epoch, "val": val_m, "test": test_m,
            "test_y": test_y, "test_probs": test_probs, "test_pats": test_pats}


def main():
    seeds = [0, 1, 42]
    # Build graph caches by edge topology
    g_knn3 = build_image_graphs(mode="knn", k=3, radius=120.0)
    g_knn5 = build_image_graphs(mode="knn", k=5, radius=120.0)
    g_knn8 = build_image_graphs(mode="knn", k=8, radius=120.0)
    g_knn12 = build_image_graphs(mode="knn", k=12, radius=120.0)
    g_rad120 = build_image_graphs(mode="radius", radius=120.0)
    g_shuf8 = build_image_graphs(mode="knn", k=8, radius=120.0, shuffle_edges=True, seed=42)

    # Frozen CNN reference on the exact same test set
    cnn_probs = np.concatenate([F.softmax(g.cnn_logits, dim=1).numpy() for g in g_knn8["test"]])
    cnn_y = np.concatenate([g.y.numpy() for g in g_knn8["test"]])
    cnn_ref = compute_metrics(cnn_y, cnn_probs)
    print(f"Frozen CNN Reference (test): Macro-F1={cnn_ref['macro_f1']:.4f} | "
          f"Bal-Acc={cnn_ref['balanced_accuracy']:.4f} | "
          f"Mac-F1={cnn_ref['per_class']['Macrophage']['f1']:.3f} | "
          f"Neu-F1={cnn_ref['per_class']['Neutrophil']['f1']:.3f}\n")

    experiments = [
        ("mlp_no_graph", "mlp", g_knn8, 4),
        ("gcn_knn8", "gcn", g_knn8, 4),
        ("gatv2_knn3_h4", "gatv2", g_knn3, 4),
        ("gatv2_knn5_h4", "gatv2", g_knn5, 4),
        ("gatv2_knn8_h1", "gatv2", g_knn8, 1),
        ("gatv2_knn8_h4", "gatv2", g_knn8, 4),
        ("gatv2_knn8_h8", "gatv2", g_knn8, 8),
        ("gatv2_knn12_h4", "gatv2", g_knn12, 4),
        ("gatv2_rad120_h4", "gatv2", g_rad120, 4),
        ("gatv2_knn8_h4_SHUFFLED", "gatv2", g_shuf8, 4),
    ]

    summary = {"frozen_cnn_test": cnn_ref, "experiments": {}}
    print(f"{'Experiment':<26} {'Val F1':>12} {'Test F1':>14} {'Bal-Acc':>12} {'Mac-F1':>10} {'Neu-F1':>10}")
    print("-" * 90)

    for name, kind, graphs, heads in experiments:
        val_f1s, test_f1s, test_bals, mac_f1s, neu_f1s = [], [], [], [], []
        ens_probs = []
        for s in seeds:
            res = run_one(kind, graphs, seed=s, heads=heads)
            val_f1s.append(res["val"]["macro_f1"])
            test_f1s.append(res["test"]["macro_f1"])
            test_bals.append(res["test"]["balanced_accuracy"])
            mac_f1s.append(res["test"]["per_class"]["Macrophage"]["f1"])
            neu_f1s.append(res["test"]["per_class"]["Neutrophil"]["f1"])
            ens_probs.append(res["test_probs"])

        mean_probs = np.mean(ens_probs, axis=0)
        ci = patient_bootstrap_ci(res["test_y"], mean_probs, res["test_pats"], n_boot=1000, seed=42)
        summary["experiments"][name] = {
            "val_macro_f1_mean": float(np.mean(val_f1s)),
            "val_macro_f1_std": float(np.std(val_f1s)),
            "test_macro_f1_mean": float(np.mean(test_f1s)),
            "test_macro_f1_std": float(np.std(test_f1s)),
            "test_bal_acc_mean": float(np.mean(test_bals)),
            "macrophage_f1_mean": float(np.mean(mac_f1s)),
            "neutrophil_f1_mean": float(np.mean(neu_f1s)),
            "ensemble_3seed_bootstrap_95ci": ci,
        }
        print(f"{name:<26} "
              f"{np.mean(val_f1s):.3f}+/-{np.std(val_f1s):.3f} "
              f"{np.mean(test_f1s):.3f}+/-{np.std(test_f1s):.3f}   "
              f"{np.mean(test_bals):.3f}      "
              f"{np.mean(mac_f1s):.3f}      "
              f"{np.mean(neu_f1s):.3f}")

    out_path = Path("results/phase1_graph_study.json")
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
