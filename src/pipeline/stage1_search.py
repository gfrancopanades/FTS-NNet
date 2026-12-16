"""Hyperparameter search of the proposed Stage-1 forecaster (GNN-GRU; Table D.1a).

Same strategy as the Stage-1 search of the submitted version: 30 Optuna TPE trials, at most 150 epochs, early stopping
after 40 epochs without a 1e-5 improvement, learning rate halved after 3 flat epochs, gradient clip 0.5, median pruner
(15 start-up trials, 30 warm-up epochs), validation on the last 20 % of the training period.
The best model is on disk at every moment: each trial writes trials/NNN.{json,pt} whenever its validation loss improves.

Differences from the submitted version, all needed by the data or network:
  * learning rate 2e-5 .. 1.2e-3 (submitted: 2e-5 .. 1e-4): a batch here is 192 whole corridors = 19,200 cells, not 1,024;
  * objective = validation loss over the 16 outputs Stage 2 uses (submitted: RMSE over 3 outputs), unweighted, best epoch;
  * graph_hidden_dim does not exist in this network (the graph layers are hidden_size wide); dropout may go down to 0.10,
    num_layers to 1, so that the space contains the setting before the search. That setting is trial 0.

Only data before 2025-05-01 is used (cache 202505: fit blocks 0-3, validate on block 4), so no test month plays a part.

  --init                 create the study and queue trial 0 (the setting before the search)
  --worker               run trials until 30 are complete or pruned (several workers may share the study)
  --best | --snapshot    list the best trials | save the best one as configs/gnn_gru_tNN.json and print its tag
  --fit TAG --test-ym M  the cross-fitted forecast of month M with that configuration (the proposed run is gnn_gru_t18);
                         suffixes: _nolag, _2m, _lstm (LSTM cell), _s1.._s3 (another seed)
  --selftest             (--smoke: 2 short trials, output under smoke/)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import socket
import sys
import time

import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F

import stage1_train as g
from settings import REPO, epochs as _cap

f, nf = g.f, g.nf
SMOKE = "--smoke" in sys.argv
ROOT = (f.OUT / "smoke" if SMOKE else f.OUT) / "search_gnn_gru"
EPOCHS, PATIENCE, MIN_DELTA, TRIALS = (3, 2, 1e-5, 2) if SMOKE else (_cap(150), 40, 1e-5, 30)
REFIT_PATIENCE = 20            # cross-fitted refits: the rate has been halved five times by then
CURRENT = dict(hidden_size=128, num_layers=1, dropout_prob=0.15, learning_rate=1.2e-3, weight_decay=2e-4, pk_embed_dim=32,
               num_graph_layers=2, target_weight_speed=1.0, target_weight_intensity=1.0)
GROUP = [t[3] for t in nf.NN_TARGETS_V2]


def suggest(t):
    return dict(hidden_size=t.suggest_int("hidden_size", 64, 256, step=64), num_layers=t.suggest_categorical("num_layers", [1, 2, 3]),
                dropout_prob=t.suggest_float("dropout_prob", 0.10, 0.40, log=True),
                learning_rate=t.suggest_float("learning_rate", 2e-5, 1.2e-3, log=True),
                weight_decay=t.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
                pk_embed_dim=t.suggest_categorical("pk_embed_dim", [16, 32, 64]),
                num_graph_layers=t.suggest_categorical("num_graph_layers", [2, 3]),
                target_weight_speed=t.suggest_float("target_weight_speed", 0.5, 2.0),
                target_weight_intensity=t.suggest_float("target_weight_intensity", 1.0, 4.0))


class TunedCorridor(nn.Module):
    """stage1_networks.CorridorNetwork(cell='gru') with its sizes as arguments; CURRENT gives that network exactly."""

    def __init__(self, hp, in_dim, n_pks, n_out, read):
        super().__init__()
        from gnn_gru import MultiScaleDirectedCorridorGNNLayer as Layer
        d, p, n = hp["hidden_size"], hp["dropout_prob"], hp["num_layers"]; self.read = read
        self.loc_emb = nn.Embedding(2 * n_pks, hp["pk_embed_dim"]); self.in_proj = nn.Linear(in_dim + hp["pk_embed_dim"], d)
        self.gru = {"gru": nn.GRU, "lstm": nn.LSTM}[hp.get("cell", "gru")](d, d // 2, num_layers=n, batch_first=True, bidirectional=True, dropout=p if n > 1 else 0.0)
        self.t_norm = nn.LayerNorm(d); self.gnn = nn.ModuleList(Layer(d, dropout=p) for _ in range(hp["num_graph_layers"]))
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(p * 2 / 3), nn.Linear(d, n_out))
        self.register_buffer("pk_cre", torch.arange(n_pks) + n_pks); self.register_buffer("pk_dec", torch.arange(n_pks - 1, -1, -1))

    def forward(self, x, sen):
        B, W, P, _ = x.shape
        ids = torch.where(sen.unsqueeze(1) == 1, self.pk_cre.unsqueeze(0), self.pk_dec.unsqueeze(0))
        z = F.gelu(self.in_proj(torch.cat([x, self.loc_emb(ids).unsqueeze(1).expand(B, W, P, -1)], dim=-1)))
        out, _ = self.gru(z.permute(0, 2, 1, 3).reshape(B * P, W, -1))
        h = self.t_norm(out[:, self.read, :].reshape(B, P, -1) + z[:, self.read])
        for layer in self.gnn:
            h = layer(h)
        return self.head(h)


def weighted_loss(pred, y, m, w):
    """masked_multitask_loss with a weight per output; all weights 1 gives that loss."""
    R, B = g.REG, g.BIN
    reg = (F.smooth_l1_loss(pred[..., :R], y[..., :R], reduction="none") * m[..., :R] * w[:R]).sum() / m[..., :R].sum().clamp_min(1.0)
    bce = (F.binary_cross_entropy_with_logits(pred[..., R:B], y[..., R:B], reduction="none") * m[..., R:B] * w[R:B]).sum() / m[..., R:B].sum().clamp_min(1.0)
    e = y[..., 15] - pred[..., 15]
    return reg + 3.0 * bce + 1.5 * w[15] * (torch.maximum(0.10 * e, -0.90 * e) * m[..., 15]).sum() / m[..., 15].sum().clamp_min(1.0)


def fit(D, data, b, hp, seed, epochs, patience, after_epoch=None):
    """One network, validated on block b. Returns best loss, its history, the network at its best epoch."""
    X, Y = data; dev = D.dev; torch.manual_seed(seed); np.random.seed(seed)
    fit_t, val_t = np.flatnonzero((D.blk >= 0) & (D.blk != b)), np.flatnonzero(D.blk == b)
    off = torch.arange(-g.HALF, g.HALF + 1, device=dev); tr, va = g.pairs_of(fit_t[::3], dev), g.pairs_of(val_t[::4], dev)
    net = TunedCorridor(hp, len(D.keep), D.P, Y.shape[-1], g.HALF).to(dev)
    w = torch.tensor([hp["target_weight_speed"] if k == "spd" else hp["target_weight_intensity"] for k in GROUP], device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3, min_lr=1e-7)
    scaler = torch.cuda.amp.GradScaler(); best, stop_at, wait, state, hist, rmse = np.inf, np.inf, 0, None, [], []
    for ep in range(epochs):
        net.train(); order = torch.randperm(len(tr)).to(dev)
        for i in range(0, len(tr), 192):
            x, y, m, s = D.batch(X, tr[order[i:i + 192]], off, Y); opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                loss = weighted_loss(net(x, s), y, m, w)
            scaler.scale(loss).backward(); scaler.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            if scaler.is_enabled() or torch.isfinite(gn):  # off without CUDA: skip a non-finite step as the scaler does on the GPU
                scaler.step(opt)
            scaler.update()
        net.eval(); tot, se, cnt = 0.0, torch.zeros(3, device=dev), torch.zeros(3, device=dev)
        with torch.no_grad():
            for i in range(0, len(va), 256):
                x, y, m, s = D.batch(X, va[i:i + 256], off, Y)
                with torch.cuda.amp.autocast():
                    o = net(x, s); tot += float(nf.masked_multitask_loss(o, y, m)) * len(x)
                q = [0, 1, 3]; se += ((o[..., q].float() - y[..., q]) ** 2 * m[..., q]).sum((0, 1)); cnt += m[..., q].sum((0, 1))
        val = tot / len(va); hist.append(round(val, 5)); rmse.append([round(float(v), 4) for v in (se / cnt).sqrt()])
        sched.step(val if np.isfinite(val) else 1e6)
        if np.isfinite(val) and val < best:
            best, state = val, {k: p.detach().cpu().clone() for k, p in net.state_dict().items()}
        wait = 0 if np.isfinite(val) and val < stop_at - MIN_DELTA else wait + 1
        stop_at = min(stop_at, val) if np.isfinite(val) else stop_at
        if after_epoch:
            after_epoch(ep, val, best, hist, rmse, state)
        if wait >= patience:
            break
    assert state is not None, hist
    net.load_state_dict(state); net.eval()
    return best, hist, net, val_t, off


def write(path, obj):
    tmp = path.with_name(path.name + f".{os.getpid()}.{socket.gethostname()}.tmp")
    torch.save(obj, tmp) if path.suffix == ".pt" else tmp.write_text(json.dumps(obj, indent=1)); os.replace(tmp, path)


def trials_on_disk():
    t = [json.loads(p.read_text()) for p in sorted((ROOT / "trials").glob("*.json"))]
    return sorted((x for x in t if x.get("best_val") is not None), key=lambda x: x["best_val"])


def study():
    from optuna.storages import JournalFileStorage, JournalStorage
    (ROOT / "trials").mkdir(parents=True, exist_ok=True); (ROOT / "configs").mkdir(exist_ok=True)
    return optuna.create_study(study_name="gnn_gru", storage=JournalStorage(JournalFileStorage(str(ROOT / "study.log"))), direction="minimize", load_if_exists=True,
                               sampler=optuna.samplers.TPESampler(constant_liar=True),
                               pruner=optuna.pruners.MedianPruner(n_startup_trials=15, n_warmup_steps=30, interval_steps=3, n_min_trials=7))


def worker():
    st, timer = study(), f.Timer(); D = g.Data(202505, g.parse("gnn_gru"), g.DEV)
    X, Y, ymu, ysd = D.standardise(np.flatnonzero((D.blk >= 0) & (D.blk != 4))); S = optuna.trial.TrialState

    def objective(t):
        hp, t0, best = suggest(t), time.time(), [np.inf]; stem = ROOT / "trials" / f"{t.number:03d}"
        timer.log(f"TRIAL {t.number} start {json.dumps({k: round(v, 6) for k, v in hp.items()})}")

        def info(state, hist, rmse):
            i = int(np.nanargmin(hist))
            return dict(trial=t.number, state=state, best_val=float(np.nanmin(hist)), best_epoch=i + 1, epochs_run=len(hist), val_rmse_speed_flow_heavy=rmse[i],
                        params=hp, seconds=round(time.time() - t0), node=socket.gethostname(), history=hist)

        def after(ep, val, b, hist, rmse, state):
            if b < best[0]:
                best[0] = b; write(stem.with_suffix(".pt"), dict(state=state, params=hp, ymu=ymu, ysd=ysd, cols=D.cols)); write(stem.with_suffix(".json"), info("running", hist, rmse))
            after.last = (hist, rmse); t.report(val, ep)
            if t.should_prune():
                raise optuna.TrialPruned()
        state = "failed"
        try:
            b, *_ = fit(D, (X, Y), 4, hp, nf.RNG_SEED, EPOCHS, PATIENCE, after); state = "complete"
            return float(b)
        except optuna.TrialPruned:
            state = "pruned"; raise
        finally:
            if hasattr(after, "last"):
                write(stem.with_suffix(".json"), info(state, *after.last))
                i = trials_on_disk()[0]; write(ROOT / "best.json", i)
                timer.log(f"TRIAL {t.number} {state}: best {np.nanmin(after.last[0]):.5f} at epoch {int(np.nanargmin(after.last[0])) + 1}/{len(after.last[0])} "
                          f"[{time.time() - t0:.0f}s, GPU peak {(torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0):.1f} GiB] | best so far: trial {i['trial']} {i['best_val']:.5f}")
            gc.collect(); torch.cuda.empty_cache()
    while True:
        ts = st.get_trials(deepcopy=False)
        if sum(t.state in (S.COMPLETE, S.PRUNED, S.RUNNING) for t in ts) >= TRIALS or sum(t.state == S.FAIL for t in ts) >= 10:
            break
        st.optimize(objective, n_trials=1, catch=(RuntimeError,))
    timer.log("WORKER DONE")


def refit(tag, ym):
    """The cross-fitted forecast of one month with a saved configuration, through stage1_train.main (same files as every other network)."""
    base, v = tag, dict(net="gnn_gru", drop_hist=False, two_months=False, seed=nf.RNG_SEED); cell = "gru"
    for suf, upd in (("_nolag", dict(drop_hist=True)), ("_2m", dict(two_months=True)), ("_lstm", dict(cell="lstm")), *((f"_s{i}", dict(seed=i)) for i in (1, 2, 3))):
        if base.endswith(suf):                                # the variants of stage1_train.parse, plus the LSTM cell
            base = base[: -len(suf)]; cell = upd.pop("cell", cell); v.update(upd)
    cf = ROOT / "configs" / f"{base}.json"                  # written by --snapshot; the paper's is also in experiments/
    c = json.loads((cf if cf.exists() else REPO / "experiments" / f"{base}.json").read_text()); hp = {**c["params"], **({"cell": cell} if cell != "gru" else {})}
    g.parse = lambda name: dict(v)
    f.PRESET["gnn_gru"] = dict(window="centre", lr=hp["learning_rate"], search_trial=c["trial"], **hp)

    def fit_block(D, v, b, cfg, timer, epochs):
        X, Y, ymu, ysd = D.standardise(np.flatnonzero((D.blk >= 0) & (D.blk != b))); t0 = time.time()
        best, hist, net, val_t, off = fit(D, (X, Y), b, hp, v["seed"], EPOCHS, min(PATIENCE, REFIT_PATIENCE))
        timer.log(f"  block {b} {tag}: best_val={best:.4f} at epoch {int(np.argmin(hist)) + 1}/{len(hist)} [{time.time() - t0:.0f}s, GPU peak {(torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0):.1f} GiB]")

        def predict(t):                                      # as in stage1_train.fit_block
            pr = g.pairs_of(t, D.dev); out = np.zeros((len(pr), D.P, Y.shape[-1]), np.float32)
            with torch.no_grad():
                for i in range(0, len(pr), 256):
                    x, s = D.batch(X, pr[i:i + 256], off)
                    with torch.cuda.amp.autocast():
                        o = net(x, s)
                    o = o.float(); o[..., g.REG:g.BIN] = torch.sigmoid(o[..., g.REG:g.BIN].clamp(-15.0, 15.0))
                    o = o * torch.as_tensor(ysd, device=D.dev) + torch.as_tensor(ymu, device=D.dev)
                    rev = s == 0; o[rev] = o[rev].flip(1); out[i:i + len(o)] = o.cpu().numpy()
            return out.reshape(len(t), 2, D.P, -1)
        return best, hist, predict, val_t
    g.fit_block = fit_block; sys.argv = ["stage1_train.py", "--arch", tag, "--test-ym", str(ym), *(["--smoke"] if SMOKE else [])]; g.main()


def selftest():
    from stage1_networks import build_network
    K, P, C = 16, 12, 20; x, s = torch.randn(4, 13, P, C), torch.tensor([1, 0, 1, 0])
    torch.manual_seed(1); a = build_network("gnn_gru", C, [0, 3], P, K, 6).eval(); torch.manual_seed(1); b = TunedCorridor(CURRENT, C, P, K, 6).eval()
    p, y, m = torch.randn(4, P, K), torch.rand(4, P, K), (torch.rand(4, P, K) > .3).float()
    print("network equals the current one:", torch.equal(a(x, s), b(x, s)), "| dropout", [q.p for q in a.modules() if isinstance(q, nn.Dropout)], [round(q.p, 6) for q in b.modules() if isinstance(q, nn.Dropout)])
    print("loss equals the current one:", abs(float(weighted_loss(p, y, m, torch.ones(16)) - nf.masked_multitask_loss(p, y, m))) < 1e-6, "| groups", GROUP)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for o in ("init", "worker", "best", "snapshot", "selftest", "smoke"):
        ap.add_argument("--" + o, action="store_true")
    ap.add_argument("--fit"); ap.add_argument("--test-ym", type=int); a = ap.parse_args()
    if a.selftest:
        selftest()
    if a.init:
        s = study()
        if not s.get_trials(deepcopy=False):
            s.enqueue_trial(CURRENT)
        print("study ready:", ROOT, len(s.get_trials(deepcopy=False)), "trial(s) queued or done")
    if a.worker:
        worker()
    if a.best or a.snapshot:
        t = trials_on_disk()
        for x in t[:5] if a.best else []:
            print(f"trial {x['trial']:2d} {x['state']:8s} val {x['best_val']:.5f} epoch {x['best_epoch']}/{x['epochs_run']} rmse {x['val_rmse_speed_flow_heavy']} {x['params']}")
        if a.snapshot:
            tag = f"gnn_gru_t{t[0]['trial']:02d}"; p = ROOT / "configs" / f"{tag}.json"
            if not p.exists():
                write(p, t[0])
            print(tag)
    if a.fit:
        refit(a.fit, a.test_ym)
