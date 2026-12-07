"""
FILE PURPOSE: training and checking of the ratio estimator. This is the "deep learning task" of the project:
binary classification of pairs. Positive pair (label 1): (theta_i, x_i) from the same simulation.
Negative pair (label 0): (theta_j, x_i) with j != i. Loss: binary cross-entropy on the logits.
Chance level of the summed loss is 2 ln 2 = 1.386.
"""
import copy
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def pair_loss(model, theta, xs, shift):
    """pair_loss(model, theta, xs, shift): computes the training loss for one mini-batch.
    Positives are (theta_i, x_i). Negatives are made by rolling theta by `shift` positions inside the batch
    (batch order is random, so this is a random re-pairing with j != i for 0 < shift < batch size).
    loss = BCE(logit_pos, 1) + BCE(logit_neg, 0). Returns the loss tensor.
    If the model can embed x separately (RatioNet), the data embedding is computed once and used for both pairs
    (identical result, about half the cost for a CNN encoder)."""
    if hasattr(model, "encode_x"):
        x_emb, t_emb = model.encode_x(xs), model.encode_theta(theta)
        l_pos = model.score(t_emb, x_emb)
        l_neg = model.score(torch.roll(t_emb, shift, dims=0), x_emb)
    else:
        l_pos = model(theta, xs)
        l_neg = model(torch.roll(theta, shift, dims=0), xs)
    return (F.binary_cross_entropy_with_logits(l_pos, torch.ones_like(l_pos))
            + F.binary_cross_entropy_with_logits(l_neg, torch.zeros_like(l_neg)))


# evaluate_pairs(model, theta, xs, n_shifts, seed): measures the model on held-out data (no gradient).
# Negatives use n_shifts fixed random shifts so the number is stable between epochs.
# Returns a dict: loss (summed BCE, compare with 1.386), balancing (mean sigmoid(l) on positives +
# mean sigmoid(l) on negatives; should be about 1 at optimality), auc and accuracy (sanity checks only).
# Large inputs (raw signals) are embedded in chunks of `chunk` recordings to keep memory small.
@torch.no_grad()
def evaluate_pairs(model, theta, xs, n_shifts=5, seed=0, chunk=1024):
    """evaluate_pairs(model, theta, xs, n_shifts=5, seed=0, chunk=1024): measures the model on held-out data (no gradient).
    Negatives use n_shifts fixed random shifts so the number is stable between epochs.
    Returns a dict: loss (summed BCE, compare with 1.386), balancing (mean sigmoid(l) on positives +
    mean sigmoid(l) on negatives; should be about 1 at optimality), auc and accuracy (sanity checks only).
    Large inputs (raw signals) are embedded in chunks of `chunk` recordings to keep memory small."""
    model.eval()
    n = theta.shape[0]
    g = torch.Generator().manual_seed(seed)
    n_shifts = max(1, min(n_shifts, n - 1))
    shifts = (torch.randperm(n - 1, generator=g)[:n_shifts] + 1).tolist()
    if hasattr(model, "encode_x"):
        x_emb = torch.cat([model.encode_x([x[s:s + chunk] for x in xs]) for s in range(0, n, chunk)])
        t_emb = model.encode_theta(theta)
        l_pos = model.score(t_emb, x_emb)
        l_neg = torch.cat([model.score(torch.roll(t_emb, int(s), dims=0), x_emb) for s in shifts])
    else:
        l_pos = model(theta, xs)
        l_neg = torch.cat([model(torch.roll(theta, int(s), dims=0), xs) for s in shifts])
    loss = (F.binary_cross_entropy_with_logits(l_pos, torch.ones_like(l_pos))
            + F.binary_cross_entropy_with_logits(l_neg, torch.zeros_like(l_neg))).item()
    balancing = (torch.sigmoid(l_pos).mean() + torch.sigmoid(l_neg).mean()).item()
    y = np.concatenate([np.ones(len(l_pos)), np.zeros(len(l_neg))])
    s = torch.cat([l_pos, l_neg]).cpu().numpy()
    return {"loss": loss, "balancing": balancing, "auc": float(roc_auc_score(y, s)),
            "accuracy": float(((s > 0) == (y > 0.5)).mean())}


def train_nre(model, train, val, hp, device="cpu", seed=0, verbose=True):
    """train_nre(model, train, val, hp, device, seed, verbose): the training loop.
    train, val: tuples (theta [N, d] tensor, [x tensors [N, f_k]]).
    hp: dict with lr, weight_decay, batch_size, max_epochs, patience.
    Each epoch: shuffle the training set, go through mini-batches, make negatives by rolling theta with a random shift,
    BCE loss, backpropagation (AdamW). After each epoch: evaluate on validation data. Early stopping: stop when the
    validation loss has not improved for `patience` epochs; the best weights are restored.
    Returns history = list of dicts (epoch, train_loss, val_loss, val_balancing, val_auc)."""
    device = torch.device(device)
    model.to(device)
    th_tr, xs_tr = train[0].to(device), [x.to(device) for x in train[1]]
    th_va, xs_va = val[0].to(device), [x.to(device) for x in val[1]]
    # AdamW = Adam with DECOUPLED weight decay. Plain Adam(weight_decay=...) adds the decay to the gradient; with the
    # small initial gradients of the Conv1D+LSTM encoder the decay then dominates and training never leaves chance level.
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    g = torch.Generator().manual_seed(seed)
    n = th_tr.shape[0]
    bs = min(int(hp["batch_size"]), n)
    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(1, int(hp["max_epochs"]) + 1):
        model.train()
        perm = torch.randperm(n, generator=g).to(device)
        losses = []
        for start in range(0, n - bs + 1, bs):
            idx = perm[start:start + bs]
            shift = int(torch.randint(1, bs, (1,), generator=g)) if bs > 1 else 0
            loss = pair_loss(model, th_tr[idx], [x[idx] for x in xs_tr], shift)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val_m = evaluate_pairs(model, th_va, xs_va, seed=seed)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_m["loss"],
                        "val_balancing": val_m["balancing"], "val_auc": val_m["auc"]})
        if val_m["loss"] < best - 1e-4:
            best, best_state, bad = val_m["loss"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(f"  epoch {epoch:3d}  train {history[-1]['train_loss']:.4f}  val {val_m['loss']:.4f}  "
                  f"balancing {val_m['balancing']:.3f}  (chance 1.386)")
        if bad >= int(hp["patience"]):
            if verbose:
                print(f"  early stop at epoch {epoch} (best val loss {best:.4f})")
            break
    model.load_state_dict(best_state)
    return history
