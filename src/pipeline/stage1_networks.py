"""The Stage-1 forecasters of the benchmark, wrapped for the Stage-1 trainer.

The classes of FTS-NNet (`src/models/benchmark_forecasters.py` and
`spatiotemporal_gnn_lstm_v5.py`) are used as they are, with the sizes their own
search selected (Table D.2). Only the interface changes: a sample is one whole
carriageway snapshot (B, W, P, C), so the corridor graph is the exact chain of
the P kilometres at one instant, and the output layer has the 16 Stage-1 heads.

Three classes mix over the whole minibatch (dense diffusion matrices, adaptive
adjacency, spatial attention). Here the same operation is applied inside each
snapshot. `selftest()` checks that, for one snapshot, every adapted network
returns what the paper's unmodified class returns.
"""
from __future__ import annotations

import os
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from settings import REPO

FTS_ROOT = str(REPO)

# baseline sizes: those selected by the 30-trial search of the submitted version (Table D.2)
PAPER_SIZES = {
    "geolstm":      dict(hidden_size=128, num_layers=2, dropout_prob=0.2327, pk_embed_dim=64, graph_hidden_dim=32, num_graph_layers=3),
    "gnn_lstm":     dict(hidden_size=192, num_layers=3, dropout_prob=0.2047, pk_embed_dim=64, graph_hidden_dim=64, num_graph_layers=2),
    "stgcn":        dict(hidden_size=128, num_layers=3, dropout_prob=0.2698, pk_embed_dim=64, graph_hidden_dim=64, num_graph_layers=3),
    "dcrnn":        dict(hidden_size=192, num_layers=3, dropout_prob=0.2005, pk_embed_dim=32, graph_hidden_dim=64, num_graph_layers=2),
    "graphwavenet": dict(hidden_size=256, num_layers=3, dropout_prob=0.3824, pk_embed_dim=32, graph_hidden_dim=32, num_graph_layers=3),
    "astgcn":       dict(hidden_size=192, num_layers=2, dropout_prob=0.2128, pk_embed_dim=16, graph_hidden_dim=32, num_graph_layers=2),
}
CORRIDOR = ("gnn_gru", "gnn_lstm_swap")     # the proposed GNN-GRU, and the same network with an LSTM cell
NETWORKS = CORRIDOR + tuple(PAPER_SIZES)


def _paper_class(arch):
    from src.models import benchmark_forecasters as bf
    return {"geolstm": bf.GeoLSTMForecaster, "gnn_lstm": bf.SpatioTemporalGNN_LSTM_V5, "stgcn": bf.STGCNForecaster,
            "dcrnn": bf.DCRNNForecaster, "graphwavenet": bf.GraphWaveNetForecaster, "astgcn": bf.ASTGCNForecaster}[arch]


class _SnapshotDiffusion(nn.Module):
    """`DiffusionConv` with its transition matrices built per snapshot (P x P)."""

    def __init__(self, paper_layer, n_pks):
        super().__init__()
        self.K, self.lin, self.P = paper_layer.K, paper_layer.lin, n_pks
        A = torch.zeros(n_pks, n_pks)
        i = torch.arange(n_pks - 1)
        A[i, i + 1] = A[i + 1, i] = 1.0
        self.register_buffer("P_f", A / A.sum(1, keepdim=True).clamp(min=1.0))
        self.register_buffer("P_b", A.t() / A.sum(0, keepdim=True).clamp(min=1.0).t())

    def forward(self, h, edge_index):
        h3 = h.view(-1, self.P, h.shape[-1])
        out, xf, xb = [h3], h3, h3
        P_f, P_b = self.P_f.to(h3.dtype), self.P_b.to(h3.dtype)
        for _ in range(self.K):
            xf, xb = P_f @ xf, P_b @ xb
            out += [xf, xb]
        return self.lin(torch.cat(out, dim=-1)).reshape(h.shape[0], -1)


def _adaptive_mix(self, h, pk_ids):                  # Graph WaveNet, per snapshot
    P = self._P
    e1, e2 = self.E1[pk_ids].view(-1, P, self.E1.shape[1]), self.E2[pk_ids].view(-1, P, self.E2.shape[1])
    A = F.softmax(F.relu(e1 @ e2.transpose(1, 2)), dim=-1).to(h.dtype)
    return self.adapt_lin((A @ h.view(-1, P, h.shape[-1])).reshape(h.shape))


def _astgcn_forward(self, x, pk_ids, static_features, sen_directions=None):   # spatial attention per snapshot
    P = self._P
    ctx = self._location_context(pk_ids, static_features, x.shape[1])
    h = self.input_proj(torch.cat([x, ctx], dim=-1))
    h_attn, _ = self.t_attn(h, h, h)
    h = h + self.dropout(h_attn)
    last = h[:, -1, :]
    l3 = last.view(-1, P, last.shape[-1])
    s = F.softmax(F.relu(l3 @ l3.transpose(1, 2)) / (last.shape[-1] ** 0.5), dim=-1)
    spatial = (s @ l3).reshape(last.shape)
    graph = F.relu(self.cheb(spatial, self.build_highway_graph(pk_ids, sen_directions, x.device)))
    tconv = self.temporal_conv(h.transpose(1, 2))[:, :, -1]
    return self.fc(self.dropout(self.layer_norm(last + self.dropout(graph) + self.dropout(tconv))))


class PaperNetwork(nn.Module):
    def __init__(self, arch, in_dim, static_idx, n_pks, n_out):
        super().__init__()
        self.P = n_pks
        net = _paper_class(arch)(input_size=in_dim, output_size=n_out, learning_rate=1e-3, weight_decay=0.0,
                                 num_pks=2 * n_pks, static_feature_dim=len(static_idx), **PAPER_SIZES[arch])
        net._P = n_pks
        if arch == "dcrnn":
            net.diffusion = _SnapshotDiffusion(net.diffusion, n_pks)
        elif arch == "graphwavenet":
            net._adaptive_mix = types.MethodType(_adaptive_mix, net)
        elif arch == "astgcn":
            net.forward = types.MethodType(_astgcn_forward, net)
        net.build_highway_graph = lambda pk_ids, sen, device: self._edges(pk_ids.shape[0] // self.P, device)
        self.net = net
        self.register_buffer("static_idx", torch.as_tensor(static_idx, dtype=torch.long))
        self.register_buffer("pk_cre", torch.arange(n_pks) + n_pks)
        self.register_buffer("pk_dec", torch.arange(n_pks - 1, -1, -1))
        self._cache = {}

    def _edges(self, B, device):
        if B not in self._cache:
            i = torch.arange(self.P - 1, device=device)
            e = torch.cat([torch.stack([i, i + 1]), torch.stack([i + 1, i])], dim=1)
            off = (torch.arange(B, device=device) * self.P).repeat_interleave(e.shape[1])
            self._cache[B] = e.repeat(1, B) + off
        return self._cache[B]

    def flat(self, x_win, sen):
        B, W, P, C = x_win.shape
        ids = torch.where(sen.unsqueeze(1) == 1, self.pk_cre.unsqueeze(0), self.pk_dec.unsqueeze(0)).reshape(-1)
        return (x_win.permute(0, 2, 1, 3).reshape(B * P, W, C), ids,
                x_win[:, 0][..., self.static_idx].reshape(B * P, -1), sen.repeat_interleave(P))

    def forward(self, x_win, sen):
        return self.net(*self.flat(x_win, sen)).view(x_win.shape[0], self.P, -1)


class CorridorNetwork(nn.Module):
    """gnn_gru.MultiScaleCorridorGNNV2 with the recurrent cell as an option.

    With cell='gru' and a centred window it is that class, layer by layer and in
    the same creation order, so a seed gives the same initial weights."""

    def __init__(self, cell, in_dim, n_pks, n_out, read, d_model=128):
        super().__init__()
        from gnn_gru import MultiScaleDirectedCorridorGNNLayer as Layer
        self.read = read
        self.loc_emb = nn.Embedding(2 * n_pks, 32)
        self.in_proj = nn.Linear(in_dim + 32, d_model)
        rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.gru = rnn(d_model, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.t_norm = nn.LayerNorm(d_model)
        self.gnn1, self.gnn2 = Layer(d_model, dropout=0.15), Layer(d_model, dropout=0.15)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(0.10), nn.Linear(d_model, n_out))
        self.register_buffer("pk_cre", torch.arange(n_pks) + n_pks)
        self.register_buffer("pk_dec", torch.arange(n_pks - 1, -1, -1))

    def forward(self, x_win, sen):
        B, W, P, C = x_win.shape
        ids = torch.where(sen.unsqueeze(1) == 1, self.pk_cre.unsqueeze(0), self.pk_dec.unsqueeze(0))
        le = self.loc_emb(ids).unsqueeze(1).expand(B, W, P, -1)
        z = F.gelu(self.in_proj(torch.cat([x_win, le], dim=-1)))
        out, _ = self.gru(z.permute(0, 2, 1, 3).reshape(B * P, W, -1))
        h = self.t_norm(out[:, self.read, :].reshape(B, P, -1) + z[:, self.read])
        return self.head(self.gnn2(self.gnn1(h)))


def build_network(arch, in_dim, static_idx, n_pks, n_out, read):
    if arch in CORRIDOR:
        return CorridorNetwork("gru" if arch == "gnn_gru" else "lstm", in_dim, n_pks, n_out, read)
    return PaperNetwork(arch, in_dim, static_idx, n_pks, n_out)


def selftest():
    from gnn_gru import MultiScaleCorridorGNNV2
    P, W, C, K, st = 12, 13, 20, 16, [0, 3, 5]
    x, sen = torch.randn(4, W, P, C), torch.tensor([1, 0, 1, 0])
    x[:, :, :, st] = x[:, :1, :, st]
    for arch in PAPER_SIZES:
        torch.manual_seed(0)
        m = PaperNetwork(arch, C, st, P, K).eval()
        ref = _paper_class(arch)(input_size=C, output_size=K, learning_rate=1e-3, weight_decay=0.0, num_pks=2 * P,
                                 static_feature_dim=len(st), **PAPER_SIZES[arch]).eval()
        sd = {k: v for k, v in m.net.state_dict().items() if not k.startswith("diffusion.P_")}
        ref.load_state_dict(sd)
        with torch.no_grad():
            out = m(x, sen)
            err = max(float((ref(*m.flat(x[i:i + 1], sen[i:i + 1])) - out[i]).abs().max()) for i in range(4))
        assert err < 1e-5, (arch, err)
        print(f"PASS {arch:13s} = paper class on each snapshot (max diff {err:.1e}); {sum(p.numel() for p in m.parameters()):,} parameters")
    torch.manual_seed(1); a = MultiScaleCorridorGNNV2(C, P, 128, K).eval()
    torch.manual_seed(1); b = build_network("gnn_gru", C, st, P, K, read=W // 2).eval()
    with torch.no_grad():
        err = float((a(x, sen) - b(x, sen)).abs().max())
    assert err == 0.0, err
    print(f"PASS gnn_gru       = gnn_gru.MultiScaleCorridorGNNV2, same seed (max diff {err:.1e}); {sum(p.numel() for p in b.parameters()):,} parameters")
    print(f"     gnn_lstm_swap: {sum(p.numel() for p in build_network('gnn_lstm_swap', C, st, P, K, 6).parameters()):,} parameters")


if __name__ == "__main__":
    selftest()
