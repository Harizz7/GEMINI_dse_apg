#!/usr/bin/env python3
"""
train_spm.py  (v2)
Standalone training script for SPM-VAE. Run via sbatch (see submit_train.sh).

v2 changes vs v1:
  Architecture:
    - P-head: factored bilinear with Z on BOTH sides + layer_idx_norm + alpha_norm
    - kld_max 0.001 -> 0.1, warmup 0.2 -> 0.3
    - Per-term loss weights: lambda_P=3.0
  Training:
    - WeightedRandomSampler: 4x weight for N_L>=2
    - batch_size 256 -> 512
    - Mixed precision (AMP) for ~2x throughput on V100
    - patience 15 -> 30, epochs 200 -> 400
    - Per-batch progress logging with timing + loss breakdown
  Checkpoints: training_checkpoints_v2/ (incompatible with v1)

Usage: python train_spm.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math, csv, os, time, json, glob, random
import mmap as mmap_module
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================================
# CONFIG
# ============================================================================
CONFIG = {
    "z_dim": 128, "h_ctx_dim": 256, "h_hw_dim": 32,
    "x_dim": 24, "x_hw_dim": 9,
    "t_dim": 4, "d_dim": 3, "p_dim": 2,
    "gnn_heads": 4, "gnn_steps": 4, "d_classes": 6,
    "enc_pool_dim": 64,
    "z_proj_dim": 32,
    "p_feat_dim": 32,
}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)


# ==============================================================================
# Model modules
# ==============================================================================

class HW_MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config["x_hw_dim"], config["h_hw_dim"]),
            nn.ReLU(),
        )
    def forward(self, x_hw):
        return self.net(x_hw)


class CondGNN(nn.Module):
    """(X, A) -> H_ctx [B, N_L, 256], h_seg [B, 256]"""
    def __init__(self, config):
        super().__init__()
        self.h         = config["h_ctx_dim"]
        self.num_heads = config["gnn_heads"]
        self.steps     = config["gnn_steps"]
        self.init_linear = nn.Linear(config["x_dim"], self.h)
        self.mha_steps = nn.ModuleList([
            nn.MultiheadAttention(self.h, self.num_heads, batch_first=True)
            for _ in range(self.steps)
        ])
        self.update_linears = nn.ModuleList([
            nn.Linear(self.h * 2, self.h) for _ in range(self.steps)
        ])

    def forward(self, X, A, layer_mask=None):
        B, N_L, _ = X.shape
        H = F.relu(self.init_linear(X))

        block = (A.transpose(-2, -1) == 0)
        has_pred    = (~block).any(dim=-1)
        eye         = torch.eye(N_L, dtype=torch.bool, device=X.device).unsqueeze(0)
        self_fix    = (~has_pred).unsqueeze(-1) & eye
        block       = block & ~self_fix

        attn_mask = block.repeat_interleave(self.num_heads, dim=0)
        has_pred_col = has_pred.unsqueeze(-1).float()

        for mha, update in zip(self.mha_steps, self.update_linears):
            agg, _ = mha(H, H, H, attn_mask=attn_mask, need_weights=False)
            agg    = agg * has_pred_col
            H      = F.relu(update(torch.cat([H, agg], dim=-1)))

        H_ctx = H
        if layer_mask is not None:
            m     = layer_mask.unsqueeze(-1).float()
            h_seg = (H_ctx * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            h_seg = H_ctx.mean(dim=1)
        return H_ctx, h_seg


class ComponentAttentionPool(nn.Module):
    def __init__(self, in_dim, embed_dim=64):
        super().__init__()
        self.embed      = nn.Sequential(nn.Linear(in_dim, embed_dim), nn.ReLU())
        self.attn_score = nn.Linear(embed_dim, 1)

    def forward(self, x, mask=None):
        feats   = self.embed(x)
        scores  = self.attn_score(feats)
        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        weights = F.softmax(scores, dim=1)
        return torch.sum(weights * feats, dim=1)


class SPMEncoder(nn.Module):
    """(T, D, P) -> Z, mu, logvar"""
    def __init__(self, config):
        super().__init__()
        e = config["enc_pool_dim"]
        self.pool_T  = ComponentAttentionPool(config["t_dim"], e)
        self.pool_D  = ComponentAttentionPool(config["d_dim"], e)
        self.pool_P  = ComponentAttentionPool(config["p_dim"], e)
        self.fc_mu     = nn.Linear(e * 3, config["z_dim"])
        self.fc_logvar = nn.Linear(e * 3, config["z_dim"])

    def forward(self, T, D, P, layer_mask=None, core_mask=None, sample=True):
        g_T = self.pool_T(T, layer_mask)
        g_D = self.pool_D(D, layer_mask)
        g_P = self.pool_P(P, core_mask)
        g   = torch.cat([g_T, g_D, g_P], dim=-1)
        mu     = self.fc_mu(g)
        logvar = self.fc_logvar(g)
        if sample:
            Z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            Z = mu
        return Z, mu, logvar


class SPMDecoder(nn.Module):
    """
    v2 P-head: factored bilinear with Z on BOTH sides.
      core_feat  = MLP(Z_proj, pos_i)                   [B, N_C, p_feat_dim]
      layer_feat = MLP(Z_proj, layer_idx_norm, alpha)    [B, N_L, p_feat_dim]
      logits_P   = core_feat · layer_feat                [B, N_C, N_L]

    Why: Z encodes the specific placement pattern (when kld_max is non-trivial).
    pos_i×Z interaction lets the model learn spatial partition boundaries per sample.
    layer_idx_norm is guaranteed unique per layer (breaks H_ctx homogeneity).
    alpha_norm carries compute-share hint (Spearman 0.53 with core share).
    """
    def __init__(self, config):
        super().__init__()
        in_dim          = config["z_dim"] + config["h_ctx_dim"] + config["h_hw_dim"]
        self.d_classes  = config["d_classes"]
        self.d_dim      = config["d_dim"]
        zp              = config["z_proj_dim"]
        pf              = config["p_feat_dim"]

        # T head (unchanged)
        self.t_net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 128),   nn.ReLU(),
            nn.Linear(128, config["t_dim"]), nn.Softplus(),
        )
        # D head (unchanged)
        self.d_net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 128),   nn.ReLU(),
            nn.Linear(128, config["d_dim"] * config["d_classes"]),
        )

        # v2 P-head
        self.z_proj_p = nn.Sequential(nn.Linear(config["z_dim"], zp), nn.ReLU())
        self.p_core_net = nn.Sequential(
            nn.Linear(zp + 2, 64), nn.ReLU(),
            nn.Linear(64, pf),     nn.ReLU(),
        )
        self.p_layer_net = nn.Sequential(
            nn.Linear(zp + 2, 64), nn.ReLU(),
            nn.Linear(64, pf),     nn.ReLU(),
        )

    def forward(self, Z, H_ctx, h_hw, pos_i, layer_mask=None,
                tau=1.0, training=True):
        B, N_L, _ = H_ctx.shape
        _, N_C, _ = pos_i.shape

        # T and D heads (unchanged)
        Z_L    = Z.unsqueeze(1).expand(-1, N_L, -1)
        h_hw_L = h_hw.unsqueeze(1).expand(-1, N_L, -1)
        inp_L  = torch.cat([Z_L, H_ctx, h_hw_L], dim=-1)

        raw_T = self.t_net(inp_L)
        prod  = torch.prod(raw_T.clamp(min=1e-6), dim=-1)
        if layer_mask is not None:
            prod = prod.masked_fill(~layer_mask, float("-inf"))
        alpha = F.softmax(prod, dim=-1) * N_C

        logits_D = self.d_net(inp_L).view(B, N_L, self.d_dim, self.d_classes)

        # v2 P-head
        z_p = self.z_proj_p(Z)                                # [B, 32]

        # Core features: Z varies per sample, pos_i per core
        z_p_C     = z_p.unsqueeze(1).expand(-1, N_C, -1)      # [B, N_C, 32]
        core_feat = self.p_core_net(
            torch.cat([z_p_C, pos_i], dim=-1))                 # [B, N_C, 32]

        # Layer features: Z per sample, layer_idx unique per layer
        with torch.no_grad():
            if layer_mask is not None:
                N_L_real = layer_mask.float().sum(dim=1, keepdim=True)
            else:
                N_L_real = torch.full((B, 1), float(N_L), device=Z.device)
            l_idx = torch.arange(N_L, device=Z.device, dtype=torch.float32)
            layer_idx_norm = (l_idx.unsqueeze(0) /
                              (N_L_real - 1).clamp(min=1)).unsqueeze(-1)

        alpha_norm = (alpha / N_C).unsqueeze(-1).detach()

        z_p_L      = z_p.unsqueeze(1).expand(-1, N_L, -1)     # [B, N_L, 32]
        layer_feat = self.p_layer_net(
            torch.cat([z_p_L, layer_idx_norm, alpha_norm], dim=-1))  # [B, N_L, 32]

        logits_P = torch.einsum("bci,bli->bcl",
                                core_feat, layer_feat)         # [B, N_C, N_L]
        if layer_mask is not None:
            logits_P = logits_P.masked_fill(
                ~layer_mask.unsqueeze(1), float("-inf"))

        if training:
            P_soft = F.gumbel_softmax(logits_P, tau=tau, hard=False, dim=-1)
        else:
            P_soft = logits_P

        return raw_T, alpha, logits_D, logits_P, P_soft


class Predictor(nn.Module):
    """(Z, h_seg, h_hw) -> e_hat, d_hat"""
    def __init__(self, config):
        super().__init__()
        in_dim = config["z_dim"] + config["h_ctx_dim"] + config["h_hw_dim"]
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 128),   nn.ReLU(),
            nn.Linear(128, 64),    nn.ReLU(),
        )
        self.head_e = nn.Linear(64, 1)
        self.head_d = nn.Linear(64, 1)

    def forward(self, Z, h_seg, h_hw):
        h = self.backbone(torch.cat([Z, h_seg, h_hw], dim=-1))
        return self.head_e(h).squeeze(-1), self.head_d(h).squeeze(-1)


class SPMVAE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hw_mlp    = HW_MLP(config)
        self.cond_gnn  = CondGNN(config)
        self.encoder   = SPMEncoder(config)
        self.decoder   = SPMDecoder(config)
        self.predictor = Predictor(config)

    def forward(self, batch, tau=1.0, training=True):
        h_hw           = self.hw_mlp(batch["x_hw"])
        H_ctx, h_seg   = self.cond_gnn(batch["X"], batch["A"],
                                        batch.get("layer_mask"))
        Z, mu, logvar  = self.encoder(batch["T"], batch["D"], batch["P"],
                                       batch.get("layer_mask"),
                                       batch.get("core_mask"),
                                       sample=training)
        raw_T, alpha, logits_D, logits_P, P_soft = self.decoder(
            Z, H_ctx, h_hw, batch["pos_i"],
            batch.get("layer_mask"), tau=tau, training=training)
        e_hat, d_hat   = self.predictor(Z, h_seg, h_hw)
        return {
            "mu": mu, "logvar": logvar, "Z": Z,
            "raw_T": raw_T, "alpha": alpha,
            "logits_D": logits_D, "logits_P": logits_P, "P_soft": P_soft,
            "e_hat": e_hat, "d_hat": d_hat,
        }


# ==============================================================================
# Loss
# ==============================================================================

class SPMLoss(nn.Module):
    """
    L = λ_T·L_T + λ_D·L_D + λ_P·L_P + λ_pred·L_pred + β(epoch)·L_KLD
    """
    def __init__(self, total_epochs,
                 kld_warmup_frac=0.3, kld_max=0.1,
                 lambda_T=1.0, lambda_D=1.0, lambda_P=3.0, lambda_pred=1.0):
        super().__init__()
        self.total_epochs      = total_epochs
        self.kld_warmup_epochs = max(int(total_epochs * kld_warmup_frac), 1)
        self.kld_max           = kld_max
        self.lT = lambda_T; self.lD = lambda_D
        self.lP = lambda_P; self.lPred = lambda_pred

    def beta(self, epoch):
        return min(epoch / self.kld_warmup_epochs, 1.0) * self.kld_max

    def forward(self, out, targets, epoch,
                layer_mask=None, core_mask=None, d_free_mask=None):
        B, N_L, _ = out["raw_T"].shape
        _, N_C, _ = out["logits_P"].shape

        T_pred = out["raw_T"] / out["raw_T"].sum(-1, keepdim=True).clamp(1e-6)
        L_T = self._mm((T_pred - targets["T_norm"]).pow(2).mean(-1), layer_mask)

        D_cls = (targets["D_raw_int"] + 2).long()
        ce_D  = F.cross_entropy(out["logits_D"].reshape(-1, 6),
                                D_cls.reshape(-1), reduction="none"
                                ).reshape(B, N_L, 3)
        mask_D = d_free_mask if d_free_mask is not None else torch.ones_like(ce_D, dtype=torch.bool)
        if layer_mask is not None:
            mask_D = mask_D & layer_mask.unsqueeze(-1)
        L_D = (ce_D * mask_D.float()).sum() / mask_D.float().sum().clamp(1)

        ce_P = F.cross_entropy(out["logits_P"].reshape(-1, N_L),
                               targets["layerno_gt"].reshape(-1).long(),
                               reduction="none").reshape(B, N_C)
        L_P = self._mm(ce_P, core_mask)

        L_pred = (out["e_hat"] - targets["e_norm"]).pow(2).mean() + \
                 (out["d_hat"] - targets["d_norm"]).pow(2).mean()

        mu, lv = out["mu"], out["logvar"]
        L_KLD  = (-0.5 * (1 + lv - mu.pow(2) - lv.exp())).mean()

        b = self.beta(epoch)
        total = (self.lT * L_T + self.lD * L_D + self.lP * L_P +
                 self.lPred * L_pred + b * L_KLD)

        return {"total": total,
                "L_T": L_T.item(), "L_D": L_D.item(), "L_P": L_P.item(),
                "L_pred": L_pred.item(), "L_KLD": L_KLD.item(), "beta": b}

    @staticmethod
    def _mm(x, mask):
        if mask is None: return x.mean()
        return (x * mask.float()).sum() / mask.float().sum().clamp(1)


# ==============================================================================
# Normaliser
# ==============================================================================

class Normaliser:
    C_MAX = 4096; SPATIAL_MAX = 224; MAC_MAX = 5e10; BYTES_MAX = 1e9
    XHW_LOG_IDX = {2: 512, 3: 1024, 7: 64, 8: 128}
    XHW_LIN_MAX = {0: 8, 1: 4, 4: 1024, 5: 64, 6: 16}

    def __init__(self):
        self.mu_e = 0.0; self.sigma_e = 1.0
        self.mu_d = 0.0; self.sigma_d = 1.0

    def fit(self, energies, latencies):
        log_e = np.log1p(np.array(energies, dtype=np.float64))
        log_d = np.log1p(np.array(latencies, dtype=np.float64))
        self.mu_e = float(log_e.mean()); self.sigma_e = float(log_e.std()) or 1.0
        self.mu_d = float(log_d.mean()); self.sigma_d = float(log_d.std()) or 1.0

    def norm_X(self, X_raw):
        X = X_raw.copy().astype(np.float32)
        for i, mx in [(7, self.C_MAX), (8, self.SPATIAL_MAX), (9, self.SPATIAL_MAX),
                      (10, self.C_MAX), (11, self.SPATIAL_MAX), (12, self.SPATIAL_MAX)]:
            X[:, i] = np.log1p(X[:, i]) / np.log1p(mx)
        X[:, 13] = (X[:, 13] - 1) / 6
        X[:, 14] = (X[:, 14] - 1) / 6
        X[:, 15] = (X[:, 15] - 1) / 3
        X[:, 16] = np.log1p(X[:, 16]) / np.log1p(self.MAC_MAX)
        for i in [17, 18, 19]:
            X[:, i] = np.log1p(X[:, i]) / np.log1p(self.BYTES_MAX)
        return np.clip(X, 0, 1)

    def norm_xhw(self, xhw):
        out = np.zeros(9, dtype=np.float32)
        for i, v in enumerate(xhw):
            if i in self.XHW_LOG_IDX:
                out[i] = math.log1p(v) / math.log1p(self.XHW_LOG_IDX[i])
            else:
                out[i] = v / self.XHW_LIN_MAX[i]
        return out

    @staticmethod
    def norm_T(T_raw, C_out, H_out, W_out, batch_size):
        T = T_raw.astype(np.float32)
        T[:, 0] /= max(batch_size, 1)
        T[:, 1] /= np.maximum(C_out, 1)
        T[:, 2] /= np.maximum(H_out, 1)
        T[:, 3] /= np.maximum(W_out, 1)
        return np.clip(T, 0, 1)

    @staticmethod
    def norm_D(D_raw):
        return ((D_raw.astype(np.float32) + 2) / 5).clip(0, 1)

    @staticmethod
    def norm_P(P_raw, N_L, siz):
        P = P_raw.astype(np.float32)
        P[:, 0] /= max(N_L - 1, 1)
        for i in range(len(P)):
            P[i, 1] = P_raw[i, 1] / max(int(siz[int(P_raw[i, 0])]) - 1, 1)
        return np.clip(P, 0, 1)

    def norm_labels(self, e, d):
        return ((math.log1p(e) - self.mu_e) / self.sigma_e,
                (math.log1p(d) - self.mu_d) / self.sigma_d)

    def denorm_labels(self, e_n, d_n):
        return (math.expm1(e_n * self.sigma_e + self.mu_e),
                math.expm1(d_n * self.sigma_d + self.mu_d))


# ==============================================================================
# Dataset
# ==============================================================================
MAX_NL = 32
MAX_NC = 64

def _strip(s): return s.strip().strip("[]")

def parse_P(s):
    rows = []
    for e in _strip(s).split(";"):
        if not e: continue
        _, v = e.split("->"); ln, pn = v.split(":")
        rows.append([int(ln), int(pn)])
    return np.array(rows, dtype=np.int32)

def parse_T(s):
    rows = []
    for e in _strip(s).split(";"):
        if not e: continue
        _, v = e.split("->"); b,c,h,w = v.split(":")
        rows.append([int(b),int(c),int(h),int(w)])
    return np.array(rows, dtype=np.int32)

def parse_D(s):
    rows = []
    for e in _strip(s).split(";"):
        if not e: continue
        _, v = e.split("->")
        rows.append([int(x) for x in v.split(":")])
    return np.array(rows, dtype=np.int32)

def parse_X(s):
    rows = []
    for e in _strip(s).split(";"):
        if not e: continue
        _, v = e.split("->")
        rows.append([float(x) for x in v.split(":")])
    return np.array(rows, dtype=np.float32)

def parse_A(s):
    edges = []
    for e in _strip(s).split(";"):
        if not e: continue
        src, dst = e.split("->"); edges.append((int(src), int(dst)))
    return edges

def parse_xhw(s):
    return [float(v) for v in _strip(s).split(";")]

def build_d_free_mask(D_raw, X_raw):
    N_L = D_raw.shape[0]
    mask = np.ones((N_L, 3), dtype=bool)
    for l in range(N_L):
        if int(X_raw[l, 20]) == 0: mask[l, 1] = False
        if int(X_raw[l, 21]) == 0: mask[l, 0] = False
    return mask

def build_packed_arrays(csv_paths, norm, max_NL=MAX_NL, max_NC=MAX_NC, verbose=True):
    Xs, As, xhws, Ts, Draws, Pns, lyns, dfrees, eN, dN, NLs, NCs = (
        [], [], [], [], [], [], [], [], [], [], [], [])
    skipped = 0
    for path in csv_paths:
        t0 = time.time(); n_before = len(Xs)
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    P_raw = parse_P(row["P"]); T_raw = parse_T(row["T"])
                    D_raw = parse_D(row["D"]); X_raw = parse_X(row["X"])
                    xhw_raw = parse_xhw(row["x_hw"])
                    N_L, N_C = T_raw.shape[0], P_raw.shape[0]
                    if N_L > max_NL or N_C > max_NC: skipped += 1; continue
                    C_out, H_out, W_out = X_raw[:,10], X_raw[:,11], X_raw[:,12]
                    batch_inf = max(int(T_raw[:,0].max()), 1)
                    siz = np.bincount(P_raw[:,0], minlength=N_L).astype(np.int32)
                    X_n = norm.norm_X(X_raw)
                    T_n = Normaliser.norm_T(T_raw, C_out, H_out, W_out, batch_inf)
                    P_n = Normaliser.norm_P(P_raw, N_L, siz)
                    e_n, d_n = norm.norm_labels(float(row["energy_pJ"]),
                                                float(row["latency_cycles"]))
                    dfree = build_d_free_mask(D_raw, X_raw)
                    Xp = np.zeros((max_NL,24), np.float16); Xp[:N_L] = X_n
                    Ap = np.zeros((max_NL,max_NL), np.int8)
                    for s, d in parse_A(row["A"]):
                        if s < N_L and d < N_L: Ap[s, d] = 1
                    Tp = np.zeros((max_NL,4), np.float16); Tp[:N_L] = T_n
                    Drp = np.full((max_NL,3), -1, np.int8); Drp[:N_L] = D_raw
                    Pnp = np.zeros((max_NC,2), np.float16); Pnp[:N_C] = P_n
                    lynp = np.zeros((max_NC,), np.int8); lynp[:N_C] = P_raw[:,0]
                    dfp = np.zeros((max_NL,3), np.int8); dfp[:N_L] = dfree
                    xhp = np.array(norm.norm_xhw(xhw_raw), np.float16)
                    Xs.append(Xp); As.append(Ap); xhws.append(xhp); Ts.append(Tp)
                    Draws.append(Drp); Pns.append(Pnp); lyns.append(lynp)
                    dfrees.append(dfp); eN.append(e_n); dN.append(d_n)
                    NLs.append(N_L); NCs.append(N_C)
                except Exception:
                    skipped += 1; continue
        if verbose:
            print(f"  {os.path.basename(path):<30} "
                  f"+{len(Xs)-n_before:>9,} rows  ({time.time()-t0:.1f}s)")
    if verbose:
        print(f"  Skipped: {skipped:,}  Total: {len(Xs):,}")
    return dict(X=np.stack(Xs), A=np.stack(As), xhw=np.stack(xhws), T=np.stack(Ts),
                D_raw=np.stack(Draws), P=np.stack(Pns), layerno=np.stack(lyns),
                dfree=np.stack(dfrees), e_norm=np.array(eN, np.float32),
                d_norm=np.array(dN, np.float32),
                N_L=np.array(NLs, np.int8), N_C=np.array(NCs, np.int8))

def save_cache(arrays, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    for k, v in arrays.items():
        np.save(os.path.join(cache_dir, f"{k}.npy"), v)

def load_cache(cache_dir, mmap=True):
    mode = "r" if mmap else None
    def _adv(arr):
        if mmap and hasattr(arr, "_mmap") and arr._mmap is not None:
            try: arr._mmap.madvise(mmap_module.MADV_RANDOM)
            except Exception: pass
        return arr
    data_path = os.path.join(cache_dir, "data.npy")
    if os.path.exists(data_path):
        return {"_record": _adv(np.load(data_path, mmap_mode=mode))}
    return {f[:-4]: _adv(np.load(os.path.join(cache_dir, f), mmap_mode=mode))
            for f in os.listdir(cache_dir) if f.endswith(".npy")}

def cache_size_gb(cache_dir):
    return sum(os.path.getsize(os.path.join(cache_dir, f))
               for f in os.listdir(cache_dir) if f.endswith(".npy")) / 1e9


class ArrayDataset(Dataset):
    def __init__(self, arrays, max_NL=None, max_NC=None):
        self.a = arrays
        self.structured = "_record" in arrays
        if self.structured:
            rec = arrays["_record"]
            self.max_NL = max_NL or rec.dtype["X"].shape[0]
            self.max_NC = max_NC or rec.dtype["P"].shape[0]
            self.n = len(rec)
        else:
            self.max_NL = max_NL or arrays["X"].shape[1]
            self.max_NC = max_NC or arrays["P"].shape[1]
            self.n = len(arrays["N_L"])

    def __len__(self): return self.n

    def get_nl_array(self):
        """Return N_L per sample. Prefers the small separate N_L.npy file
        over scanning the full structured data.npy (avoids 29GB random reads)."""
        if self.structured:
            # _record came from load_cache which knows the cache_dir;
            # but we don't store it. Fall back to iterating the mmap in
            # large slices to avoid per-record random seeks.
            rec = self.a["_record"]
            n = len(rec)
            out = np.empty(n, dtype=np.int32)
            chunk = 100_000
            for i in range(0, n, chunk):
                out[i:i+chunk] = rec[i:i+chunk]["N_L"]
            return out
        return np.array(self.a["N_L"], dtype=np.int32)

    def __getitem__(self, idx):
        nc_side_fn = lambda N_C: max(int(math.isqrt(N_C)), 1)
        if self.structured:
            rec = self.a["_record"][idx]
            N_L, N_C = int(rec["N_L"]), int(rec["N_C"])
            nc_side = nc_side_fn(N_C)
            pos = np.zeros((self.max_NC, 2), np.float32)
            ar = np.arange(N_C)
            pos[:N_C, 0] = (ar % nc_side) / nc_side
            pos[:N_C, 1] = (ar // nc_side) / nc_side
            return {
                "X": np.array(rec["X"], dtype=np.float32),
                "A": np.array(rec["A"], dtype=np.float32),
                "x_hw": np.array(rec["xhw"], dtype=np.float32),
                "T": np.array(rec["T"], dtype=np.float32),
                "D": ((np.array(rec["D_raw"], dtype=np.float32)+2)/5).clip(0,1),
                "D_raw_int": np.array(rec["D_raw"], dtype=np.int64),
                "P": np.array(rec["P"], dtype=np.float32),
                "layerno_gt": np.array(rec["layerno"], dtype=np.int64),
                "pos_i": pos,
                "d_free": np.array(rec["dfree"], dtype=bool),
                "layer_mask": (np.arange(self.max_NL) < N_L),
                "core_mask": (np.arange(self.max_NC) < N_C),
                "e_norm": np.float32(rec["e_norm"]),
                "d_norm": np.float32(rec["d_norm"]),
            }
        a = self.a
        N_L, N_C = int(a["N_L"][idx]), int(a["N_C"][idx])
        nc_side = nc_side_fn(N_C)
        pos = np.zeros((self.max_NC, 2), np.float32)
        ar = np.arange(N_C)
        pos[:N_C, 0] = (ar % nc_side) / nc_side
        pos[:N_C, 1] = (ar // nc_side) / nc_side
        return {
            "X": a["X"][idx].astype(np.float32),
            "A": a["A"][idx].astype(np.float32),
            "x_hw": a["xhw"][idx].astype(np.float32),
            "T": a["T"][idx].astype(np.float32),
            "D": ((a["D_raw"][idx].astype(np.float32)+2)/5).clip(0,1),
            "D_raw_int": a["D_raw"][idx].astype(np.int64),
            "P": a["P"][idx].astype(np.float32),
            "layerno_gt": a["layerno"][idx].astype(np.int64),
            "pos_i": pos,
            "d_free": a["dfree"][idx].astype(bool),
            "layer_mask": (np.arange(self.max_NL) < N_L),
            "core_mask": (np.arange(self.max_NC) < N_C),
            "e_norm": np.float32(a["e_norm"][idx]),
            "d_norm": np.float32(a["d_norm"][idx]),
        }


def array_collate_fn(batch):
    out = {}
    for key in batch[0]:
        arr = np.stack([s[key] for s in batch])
        dtype = (torch.bool if arr.dtype == np.bool_ else
                 torch.long if arr.dtype == np.int64 else torch.float32)
        out[key] = torch.as_tensor(arr, dtype=dtype)
    return out


def build_sampler(dataset, cache_dir, nl_weight_ratio=4.0):
    """Oversample N_L>=2 segments to ~55% of each batch (was 36%).
    Reads N_L from the small separate N_L.npy (~8MB) instead of
    scanning the full structured data.npy (~29GB)."""
    nl_path = os.path.join(cache_dir, "N_L.npy")
    if os.path.exists(nl_path):
        nl = np.load(nl_path).astype(np.int32)
    else:
        print("  (N_L.npy not found, reading from structured cache — may be slow)")
        nl = dataset.get_nl_array()
    weights = np.where(nl >= 2, nl_weight_ratio, 1.0).astype(np.float64)
    return WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)


# ==============================================================================
# Training
# ==============================================================================

class EarlyStopper:
    def __init__(self, patience=30, min_delta=1e-4):
        self.patience = patience; self.min_delta = min_delta
        self.best = float("inf"); self.counter = 0; self.should_stop = False
    def step(self, val_loss):
        if val_loss < self.best - self.min_delta:
            self.best = val_loss; self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience: self.should_stop = True
        return self.should_stop


def _fmt_time(secs):
    if secs < 3600:
        return f"{int(secs)//60:02d}:{int(secs)%60:02d}"
    h = int(secs) // 3600
    return f"{h}:{(int(secs)%3600)//60:02d}:{int(secs)%60:02d}"


def _run_epoch(model, loader, loss_fn, optimiser, scaler, epoch, device,
               training, tau):
    """
    Runs one epoch with AMP. Prints progress at 25/50/75/100% milestones.
    """
    model.train(training)
    totals = {"total": 0, "L_T": 0, "L_D": 0, "L_P": 0, "L_pred": 0, "L_KLD": 0}
    n = 0
    n_batches = len(loader)
    milestones = {int(n_batches * f) for f in (0.25, 0.50, 0.75)}
    milestones.add(n_batches - 1)
    t0 = time.time()
    use_amp = (scaler is not None) and ("cuda" in str(device))
    ctx = torch.enable_grad() if training else torch.no_grad()
    tag = "train" if training else "val"

    with ctx:
        for bi, b in enumerate(loader):
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            inp = {k: b[k] for k in
                   ("X","A","x_hw","T","D","P","pos_i","layer_mask","core_mask")}
            tgt = {"T_norm": b["T"], "D_raw_int": b["D_raw_int"],
                   "layerno_gt": b["layerno_gt"],
                   "e_norm": b["e_norm"], "d_norm": b["d_norm"]}

            with torch.amp.autocast("cuda", enabled=use_amp):
                out    = model(inp, tau=tau, training=training)
                losses = loss_fn(out, tgt, epoch,
                                 b["layer_mask"], b["core_mask"], b["d_free"])

            if training:
                optimiser.zero_grad()
                if use_amp:
                    scaler.scale(losses["total"]).backward()
                    scaler.unscale_(optimiser)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimiser)
                    scaler.update()
                else:
                    losses["total"].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimiser.step()

            totals["total"] += losses["total"].item()
            for k in ("L_T","L_D","L_P","L_pred","L_KLD"):
                totals[k] += losses[k]
            n += 1

            if bi in milestones:
                el = time.time() - t0
                eta = el / (bi + 1) * (n_batches - bi - 1)
                pct = 100 * (bi + 1) / n_batches
                avg = {k: v / n for k, v in totals.items()}
                print(f"  [{tag}] {pct:3.0f}%  {bi+1}/{n_batches}  "
                      f"T={avg['L_T']:.4f} D={avg['L_D']:.4f} "
                      f"P={avg['L_P']:.4f} pred={avg['L_pred']:.4f} "
                      f"kld={avg['L_KLD']:.3f}  "
                      f"total={avg['total']:.4f}  "
                      f"{_fmt_time(el)}<{_fmt_time(eta)}",
                      flush=True)

    return {k: v / max(n, 1) for k, v in totals.items()}


def train(
    model, train_loader, val_loader, *,
    total_epochs=400, lr=1e-3, weight_decay=1e-5, patience=30,
    tau_start=1.0, tau_end=0.1,
    checkpoint_dir="training_checkpoints_v2",
    log_dir="runs/spm_vae_v2",
    verbose=True, device="cpu", resume_from=None,
):
    ckpt_dir = Path(checkpoint_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    writer  = SummaryWriter(log_dir=log_dir)
    stopper = EarlyStopper(patience=patience)
    loss_fn = SPMLoss(total_epochs=total_epochs)
    optim   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(
                  optim, mode="min", factor=0.5, patience=10, min_lr=1e-6)

    # AMP scaler for mixed precision
    use_amp = False
    scaler  = torch.amp.GradScaler("cuda") if use_amp else None
    if use_amp and verbose:
        print("Mixed precision (AMP) enabled")

    model.to(device)
    best_val = float("inf"); history = []; start_epoch = 1

    # Resume
    if resume_from and os.path.exists(resume_from):
        if verbose: print(f"Resuming from {resume_from}")
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        if ckpt.get("config") != CONFIG:
            print("  [WARNING] checkpoint CONFIG differs — loading anyway")
        model.load_state_dict(ckpt["model_state"])
        optim.load_state_dict(ckpt["optim_state"])
        if "scheduler_state" in ckpt:
            sched.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
        hp = ckpt_dir / "history.json"
        if hp.exists():
            with open(hp) as f: history = json.load(f)
        if history:
            bi = min(range(len(history)), key=lambda i: history[i]["val"]["total"])
            best_val = history[bi]["val"]["total"]
            stopper.best = best_val; stopper.counter = (len(history)-1) - bi
        else:
            best_val = ckpt.get("val_loss", float("inf")); stopper.best = best_val
        if verbose:
            print(f"  start_epoch={start_epoch}  best_val={best_val:.4f}  "
                  f"counter={stopper.counter}/{patience}")
        if start_epoch > total_epochs:
            writer.close(); return history
    elif resume_from and verbose:
        print(f"  {resume_from} not found — starting fresh.")

    for epoch in range(start_epoch, total_epochs + 1):
        frac = (epoch - 1) / max(total_epochs - 1, 1)
        tau  = tau_start + frac * (tau_end - tau_start)
        beta = loss_fn.beta(epoch)
        lr_now = optim.param_groups[0]["lr"]
        t0 = time.time()

        if verbose:
            print(f"\n{'='*80}\n"
                  f"Epoch {epoch}/{total_epochs}  tau={tau:.3f}  "
                  f"beta={beta:.5f}  lr={lr_now:.2e}")

        tr = _run_epoch(model, train_loader, loss_fn, optim, scaler,
                        epoch, device, True, tau)
        va = _run_epoch(model, val_loader, loss_fn, optim, scaler,
                        epoch, device, False, tau)
        elapsed = time.time() - t0

        for tag, val in tr.items(): writer.add_scalar(f"train/{tag}", val, epoch)
        for tag, val in va.items(): writer.add_scalar(f"val/{tag}", val, epoch)
        writer.add_scalar("meta/tau", tau, epoch)
        writer.add_scalar("meta/beta", beta, epoch)
        writer.add_scalar("meta/lr", lr_now, epoch)

        is_best = va["total"] < best_val
        flag = " *NEW BEST*" if is_best else ""

        if verbose:
            print(f"\n  Epoch {epoch} summary ({_fmt_time(elapsed)}){flag}\n"
                  f"  {'':>10} {'total':>8} {'L_T':>8} {'L_D':>8} "
                  f"{'L_P':>8} {'L_pred':>8} {'L_KLD':>8}\n"
                  f"  {'train':>10} {tr['total']:>8.4f} {tr['L_T']:>8.4f} "
                  f"{tr['L_D']:>8.4f} {tr['L_P']:>8.4f} "
                  f"{tr['L_pred']:>8.4f} {tr['L_KLD']:>8.4f}\n"
                  f"  {'val':>10} {va['total']:>8.4f} {va['L_T']:>8.4f} "
                  f"{va['L_D']:>8.4f} {va['L_P']:>8.4f} "
                  f"{va['L_pred']:>8.4f} {va['L_KLD']:>8.4f}")

        state = {"epoch": epoch, "model_state": model.state_dict(),
                 "optim_state": optim.state_dict(),
                 "scheduler_state": sched.state_dict(),
                 "val_loss": va["total"], "config": CONFIG}
        if is_best:
            best_val = va["total"]
            torch.save(state, ckpt_dir / "best.pth")
        torch.save(state, ckpt_dir / "latest.pth")

        sched.step(va["total"])
        history.append({"epoch": epoch, "tau": tau, "beta": beta, "lr": lr_now,
                        "train": tr, "val": va})
        with open(ckpt_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

        if stopper.step(va["total"]):
            print(f"\nEarly stop at epoch {epoch}. Best val: {best_val:.4f}")
            break

    writer.close()
    if verbose: print(f"\nDone. Best val={best_val:.4f}  -> {ckpt_dir}/")
    return history


def save_plots(history, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    epochs  = [h["epoch"] for h in history]
    metrics = ["total", "L_T", "L_D", "L_P", "L_pred", "L_KLD"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, m in zip(axes.flat, metrics):
        ax.plot(epochs, [h["train"][m] for h in history], label="train")
        ax.plot(epochs, [h["val"][m]   for h in history], label="val")
        ax.set_title(m); ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "all_losses.png"), dpi=120)
    plt.close(fig)
    for m in metrics:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(epochs, [h["train"][m] for h in history], label="train")
        ax.plot(epochs, [h["val"][m]   for h in history], label="val")
        ax.set_title(m); ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=0.3)
        fig.savefig(os.path.join(out_dir, f"{m}.png"), dpi=120)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, [h["tau"]  for h in history], label="tau")
    ax.plot(epochs, [h["beta"]*1000 for h in history], label="beta x1000")
    ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=0.3); ax.set_title("Schedules")
    fig.savefig(os.path.join(out_dir, "schedules.png"), dpi=120)
    plt.close(fig)
    print(f"Plots saved to {out_dir}/")


# ==============================================================================
# Main
# ==============================================================================
if __name__ == '__main__':
    CACHE_ROOT = os.environ.get("SPM_CACHE_ROOT", "spm_cache")
    BATCH_SIZE = 512

    all_csvs = sorted(glob.glob("vae_segment_data/**/CONFIG_*.csv", recursive=True))
    if not all_csvs:
        raise FileNotFoundError("No CSV files found in vae_segment_data/.")

    random.seed(42)
    shuffled = all_csvs.copy(); random.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * 0.1))
    n_test = max(1, int(len(shuffled) * 0.1))
    splits = {"test": shuffled[:n_test],
              "val": shuffled[n_test:n_test+n_val],
              "train": shuffled[n_test+n_val:]}
    for name, paths in splits.items():
        print(f"{name:>5} files ({len(paths)}): {[os.path.basename(p) for p in paths]}")

    norm_stats_path = os.path.join(CACHE_ROOT, "norm_stats.json")
    norm = Normaliser()
    if os.path.exists(norm_stats_path):
        with open(norm_stats_path) as f: stats = json.load(f)
        norm.mu_e, norm.sigma_e = stats["mu_e"], stats["sigma_e"]
        norm.mu_d, norm.sigma_d = stats["mu_d"], stats["sigma_d"]
        print(f"\nLoaded normaliser stats from {norm_stats_path}")
    else:
        print("\nFitting normaliser on training set...")
        energies, latencies = [], []
        for path in splits["train"]:
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        energies.append(float(row["energy_pJ"]))
                        latencies.append(float(row["latency_cycles"]))
                    except (ValueError, KeyError): pass
        norm.fit(energies, latencies)
        os.makedirs(CACHE_ROOT, exist_ok=True)
        with open(norm_stats_path, "w") as f:
            json.dump({"mu_e": norm.mu_e, "sigma_e": norm.sigma_e,
                       "mu_d": norm.mu_d, "sigma_d": norm.sigma_d}, f, indent=2)
        print(f"Fitted on {len(energies):,} samples -> {norm_stats_path}")
    print(f"  mu_e={norm.mu_e:.4f}  sigma_e={norm.sigma_e:.4f}  "
          f"mu_d={norm.mu_d:.4f}  sigma_d={norm.sigma_d:.4f}")

    datasets = {}
    for split_name, paths in splits.items():
        split_dir = os.path.join(CACHE_ROOT, split_name)
        marker = os.path.join(split_dir, "N_L.npy")
        if os.path.exists(marker):
            print(f"\n[{split_name}] loading cache from {split_dir}/ (mmap)")
            arrays = load_cache(split_dir, mmap=True)
        else:
            print(f"\n[{split_name}] building cache...")
            t0 = time.time()
            arrays = build_packed_arrays(paths, norm, verbose=True)
            save_cache(arrays, split_dir)
            print(f"[{split_name}] {cache_size_gb(split_dir):.2f} GB in {time.time()-t0:.1f}s")
        datasets[split_name] = ArrayDataset(arrays)
        print(f"[{split_name}] {len(datasets[split_name]):,} samples")

    train_ds, val_ds, test_ds = datasets["train"], datasets["val"], datasets["test"]

    print("\nBuilding weighted sampler...", flush=True)
    train_cache_dir = os.path.join(CACHE_ROOT, "train")
    train_sampler = build_sampler(train_ds, train_cache_dir, nl_weight_ratio=4.0)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              sampler=train_sampler,
                              collate_fn=array_collate_fn,
                              num_workers=8, pin_memory=True,
                              persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=array_collate_fn,
                            num_workers=4, pin_memory=True,
                            persistent_workers=True)

    nl_path = os.path.join(train_cache_dir, "N_L.npy")
    nl = np.load(nl_path).astype(np.int32) if os.path.exists(nl_path) else train_ds.get_nl_array()
    w = np.where(nl >= 2, 4.0, 1.0); w /= w.sum()
    print(f"\nDataLoaders ready (batch_size={BATCH_SIZE})")
    print(f"  train: {len(train_loader)} batches  "
          f"(sampler: ~{w[nl>=2].sum():.0%} N_L>=2, was 36%)")
    print(f"  val:   {len(val_loader)} batches")

    model = SPMVAE(CONFIG)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters: {n_params:,}")
    print(f"Device: {device}")
    print(f"Loss weights: λ_T=1 λ_D=1 λ_P=3 λ_pred=1  kld_max=0.1")

    CKPT_DIR = "training_checkpoints_v2"
    latest = os.path.join(CKPT_DIR, "latest.pth")
    resume = latest if os.path.exists(latest) else None
    if resume:
        print(f"\nResuming from {latest}")
        print(f"  (delete {CKPT_DIR}/ to start fresh)")
    else:
        print(f"\nNo checkpoint found -> starting fresh.")

    print(f"\nStarting training...\n")

    history = train(
        model, train_loader, val_loader,
        total_epochs=400, lr=1e-3, weight_decay=1e-5, patience=30,
        tau_start=1.0, tau_end=0.1,
        checkpoint_dir=CKPT_DIR, log_dir="runs/spm_vae_v2",
        verbose=True, device=str(device), resume_from=resume,
    )

    if history:
        save_plots(history, f"{CKPT_DIR}/plots")
        best = min(history, key=lambda r: r["val"]["total"])
        print(f"\nBest epoch: {best['epoch']}")
        for k in ("total","L_T","L_D","L_P","L_pred","L_KLD"):
            print(f"  val {k:>6}: {best['val'][k]:.4f}")
    else:
        print("\nNo epochs run (already at total_epochs).")