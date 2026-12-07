"""
FILE PURPOSE: the ratio-estimator network (roadmap Section 5).
INPUT : a pair (theta, x): theta = scaled parameter(s), x = one or more data inputs (fMRI / EEG features, or raw EEG).
OUTPUT: one number per pair, the logit l(theta, x). At the optimum  l = log p(x|theta)/p(x).
Structure: theta-encoder -> 64 numbers, one encoder per data type -> 64 numbers each,
           concatenate -> final MLP (head) -> 1 logit. Adding EEG = adding one more encoder.
Stage A encoders: MLP on summary features.  Stage B encoder: Conv1D + LSTM on the raw multi-channel signal
(the architecture presented in milestone 1). The theta-encoder is an MLP, optionally on Fourier features of theta.
"""
import math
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
FourierThetaEncoder(theta_dim, n_freq, hidden, emb_dim): theta encoder of milestone 1.
theta in [0, 1] is mapped to t in [-1, 1]; features = [t, sin(pi k t), cos(pi k t) for k = 1..n_freq]
(1 + 2 n_freq numbers per parameter, 17 for n_freq = 8), then MLP -> hidden -> emb_dim.
Why: sine/cosine features let a small MLP represent sharp changes of the logit along theta.
"""
class FourierThetaEncoder(nn.Module):
    def __init__(self, theta_dim=1, n_freq=8, hidden=64, emb_dim=64):
        super().__init__()
        self.register_buffer("k", torch.arange(1, n_freq + 1, dtype=torch.float32) * math.pi)
        self.net = mlp([theta_dim * (1 + 2 * n_freq), hidden, emb_dim])

    def forward(self, theta):
        t = 2.0 * theta - 1.0
        a = t.unsqueeze(-1) * self.k
        feats = torch.cat([t, torch.sin(a).flatten(1), torch.cos(a).flatten(1)], dim=1)
        return self.net(feats)


"""
ConvLSTMEncoder(n_channels, emb_dim, ...): raw-signal encoder of milestone 1 (Stage B).
Input  [B, channels, time] (e.g. 4 EEG channels x 400 samples).
3 x (Conv1D + GELU) with kernels 7, 5, 5 and stride 2 (channels 4 -> 32 -> 64 -> 64, time 400 -> 50),
then an LSTM with 64 hidden units over the 50 time steps; its last hidden state is the 64-number embedding.
The convolutions find local wave shapes (oscillation cycles); the LSTM summarises how they evolve over time.
"""
class ConvLSTMEncoder(nn.Module):
    def __init__(self, n_channels=4, emb_dim=64, conv_channels=(32, 64, 64), kernels=(7, 5, 5)):
        super().__init__()
        layers, c_in = [], n_channels
        for c_out, k in zip(conv_channels, kernels):
            layers += [nn.Conv1d(c_in, c_out, k, stride=2, padding=k // 2), nn.GELU()]
            c_in = c_out
        self.conv = nn.Sequential(*layers)
        self.lstm = nn.LSTM(c_in, emb_dim, batch_first=True)

    def forward(self, x):
        h = self.conv(x).transpose(1, 2)
        _, (h_n, _) = self.lstm(h)
        return h_n[-1]


"""
RatioNet(theta_dim, x_dims, ...): the full network.
  theta_dim: number of parameters (1 in the prototype, 3 later).
  x_dims: list with the feature length of each data type, e.g. [54] for fMRI, [54, 310] for fMRI + EEG
          (each gets an MLP encoder). Ignored where x_encoders is given.
  theta_encoder / x_encoders: optional custom modules (e.g. FourierThetaEncoder, [ConvLSTMEncoder(4)]).
  head_layers: number of hidden layers of the head (milestone-1 design: 2, i.e. 128 -> 128 -> 128 -> 1).
forward(theta, xs): theta [B, theta_dim], xs = list of tensors (one per data type)  ->  logits [B].
encode_theta / encode_x / score: the same computation split in parts, so an expensive data embedding can be computed
once and reused for many theta values (negative pairs in training, grid points at inference). Same result as forward.
"""
class RatioNet(nn.Module):
    def __init__(self, theta_dim, x_dims, emb_dim=64, theta_hidden=64, x_hidden=128, head_hidden=128,
                 theta_encoder=None, x_encoders=None, head_layers=1):
        super().__init__()
        self.theta_enc = theta_encoder or mlp([theta_dim, theta_hidden, emb_dim])
        self.x_encs = nn.ModuleList(x_encoders or [mlp([d, x_hidden, emb_dim]) for d in x_dims])
        n_in = emb_dim * (1 + len(self.x_encs))
        self.head = mlp([n_in] + [head_hidden] * head_layers + [1], last_activation=False)

    def encode_theta(self, theta):
        return self.theta_enc(theta)

    def encode_x(self, xs):
        return torch.cat([enc(x) for enc, x in zip(self.x_encs, xs)], dim=1)

    def score(self, t_emb, x_emb):
        return self.head(torch.cat([t_emb, x_emb], dim=1)).squeeze(-1)

    def forward(self, theta, xs):
        return self.score(self.encode_theta(theta), self.encode_x(xs))
