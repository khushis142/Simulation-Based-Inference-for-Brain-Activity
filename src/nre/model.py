"""
FILE PURPOSE: the ratio-estimator network (roadmap Section 5, Stage A).
INPUT : a pair (theta, x): theta = scaled parameter(s), x = one or more feature vectors (fMRI now, EEG later).
OUTPUT: one number per pair, the logit l(theta, x). At the optimum  l = log p(x|theta)/p(x).
Structure: theta-encoder (MLP) -> 64 numbers, one encoder per data type -> 64 numbers each,
           concatenate -> final MLP -> 1 logit. Adding EEG later = adding one more entry to x_dims.
"""
import torch
import torch.nn as nn


"""
mlp(sizes): builds Linear -> GELU -> Linear -> GELU ... for the given layer sizes.
If last_activation is False the final layer has no activation (used for the logit output).
"""
def mlp(sizes, last_activation=True):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_activation:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


"""
RatioNet(theta_dim, x_dims, ...): the full network.
  theta_dim: number of parameters (1 in the prototype, 3 later).
  x_dims: list with the feature length of each data type, e.g. [54] for fMRI, [54, 310] for fMRI + EEG.
forward(theta, xs): theta [B, theta_dim], xs = list of tensors [B, x_dims[k]]  ->  logits [B].
"""
class RatioNet(nn.Module):
    def __init__(self, theta_dim, x_dims, emb_dim=64, theta_hidden=64, x_hidden=128, head_hidden=128):
        super().__init__()
        self.theta_enc = mlp([theta_dim, theta_hidden, emb_dim])
        self.x_encs = nn.ModuleList([mlp([d, x_hidden, emb_dim]) for d in x_dims])
        self.head = mlp([emb_dim * (1 + len(x_dims)), head_hidden, 1], last_activation=False)

    def forward(self, theta, xs):
        parts = [self.theta_enc(theta)] + [enc(x) for enc, x in zip(self.x_encs, xs)]
        return self.head(torch.cat(parts, dim=1)).squeeze(-1)
