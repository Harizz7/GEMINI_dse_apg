#!/usr/bin/env python3
"""
train_spm_v6.py

Changes from v5:
  1. LayerPosEmb removed. Trained v5 weights show H_ctx already has mean
     cosine similarity of 0.24 between adjacent layers (none above 0.95),
     so the position embedding was doing redundant work.
  2. Epoch progress: no per-batch 25%/50%/75% prints. One summary line per
     epoch printed after both train and val complete, with wall time.
  3. Log file written to ~/train_spm_v6.log alongside checkpoints.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, math, os, time, json, sys, argparse
import mmap as mmap_module
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

CONFIG = {
    "z_dim": 128, "h_ctx_dim": 256, "h_hw_dim": 32,
    "x_dim": 24, "x_hw_dim": 9,
    "t_dim": 4, "d_dim": 3, "d_classes": 6,
    "gnn_heads": 4, "gnn_steps": 4,
    "max_nl": 32, "max_nc": 64,
    "p_match_dim": 64,
    "enc_pool_dim": 64,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)


# ── Building blocks ────────────────────────────────────────────────────────────

class ResMLPBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(),
            nn.Linear(dim, dim), nn.LayerNorm(dim))
    def forward(self, x): return x + self.net(x)


class HW_MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(c["x_hw_dim"], c["h_hw_dim"]), nn.ReLU())
    def forward(self, x): return self.net(x)


class CondGNN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h = c["h_ctx_dim"]; self.nh = c["gnn_heads"]; self.steps = c["gnn_steps"]
        self.init_linear = nn.Linear(c["x_dim"], self.h)
        self.mha_steps = nn.ModuleList(
            [nn.MultiheadAttention(self.h, self.nh, batch_first=True)
             for _ in range(self.steps)])
        self.update_linears = nn.ModuleList(
            [nn.Linear(self.h * 2, self.h) for _ in range(self.steps)])

    def forward(self, X, A, layer_mask=None):
        B, NL, _ = X.shape
        H = F.relu(self.init_linear(X))
        block = (A.transpose(-2, -1) == 0)
        hp = (~block).any(-1)
        eye = torch.eye(NL, dtype=torch.bool, device=X.device).unsqueeze(0)
        block = block & ~((~hp).unsqueeze(-1) & eye)
        am = block.repeat_interleave(self.nh, dim=0)
        hpc = hp.unsqueeze(-1).float()
        for mha, upd in zip(self.mha_steps, self.update_linears):
            agg, _ = mha(H, H, H, attn_mask=am, need_weights=False)
            H = F.relu(upd(torch.cat([H, agg * hpc], -1)))
        return H  # [B, NL, h_ctx_dim]


class ComponentAttentionPool(nn.Module):
    def __init__(self, in_dim, embed_dim=64):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, embed_dim), nn.ReLU())
        self.attn_score = nn.Linear(embed_dim, 1)

    def forward(self, x, mask=None):
        f = self.embed(x); sc = self.attn_score(f)
        if mask is not None:
            sc = sc.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        return torch.sum(F.softmax(sc, dim=1) * f, dim=1)


# ── Encoder ─────────────────────────────────────────────────────────────────────
#
# Pools T, D, P, H_ctx each to a fixed-size vector, concatenates with h_hw,
# and maps to (mu, logvar) for Z. H_ctx here is the raw CondGNN output —
# LayerPosEmb is removed because trained weights show H_ctx rows are already
# distinct (mean cosine sim 0.24 across adjacent layers, none above 0.95).

class SPMEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        e = c["enc_pool_dim"]
        self.pool_T = ComponentAttentionPool(c["t_dim"], e)
        self.pool_D = ComponentAttentionPool(c["d_dim"], e)
        self.pool_P = ComponentAttentionPool(2 + 1, e)   # (pos_i[2], layerno_norm[1])
        self.pool_H = ComponentAttentionPool(c["h_ctx_dim"], e)

        in_dim = e * 4 + c["h_hw_dim"]  # 64*4 + 32 = 288
        self.proj = nn.Linear(in_dim, 256)
        self.mlp = nn.Sequential(ResMLPBlock(256), ResMLPBlock(256))
        self.fc_mu = nn.Linear(256, c["z_dim"])
        self.fc_logvar = nn.Linear(256, c["z_dim"])

    def forward(self, H_ctx, T, D, p_enc_feat, h_hw,
                layer_mask=None, core_mask=None, sample=True):
        g_T = self.pool_T(T, layer_mask)
        g_D = self.pool_D(D, layer_mask)
        g_P = self.pool_P(p_enc_feat, core_mask)
        g_H = self.pool_H(H_ctx, layer_mask)
        g = self.mlp(self.proj(torch.cat([g_T, g_D, g_P, g_H, h_hw], -1)))
        mu = self.fc_mu(g)
        logvar = self.fc_logvar(g).clamp(-10, 5)
        Z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else mu
        return Z, mu, logvar


# ── Decoder ─────────────────────────────────────────────────────────────────────
#
# T head: per-layer MLP. inp_L = cat(H_ctx[l], Z, h_hw) [B, NL, 416].
#         Outputs raw_T [B, NL, 4] via sigmoid.
#
# D head: per-layer MLP, same inp_L.
#         Outputs logits_D [B, NL, 3, 6] — 3 DRAM slots, 6 classes each.
#
# P head: bilinear matching.
#   core_feat = MLP(cat(pos_i, h_hw, Z))  [B, NC, 64]
#   layer_feat = MLP(cat(H_ctx, Z))        [B, NL, 64]
#   logits_P = core_feat · layer_feat^T / sqrt(64)  [B, NC, NL]
#   Per-core softmax over NL → each core assigned to exactly one layer.
#   NC varies by sample (16/36/64); bilinear handles this naturally.

class SPMDecoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        p = c["p_match_dim"]
        in_td = c["h_ctx_dim"] + c["z_dim"] + c["h_hw_dim"]  # 256+128+32=416

        self.t_net = nn.Sequential(
            nn.Linear(in_td, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, c["t_dim"]))

        self.d_net = nn.Sequential(
            nn.Linear(in_td, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, c["d_dim"] * c["d_classes"]))

        self.p_core_net = nn.Sequential(
            nn.Linear(2 + c["h_hw_dim"] + c["z_dim"], 256), nn.ReLU(),
            nn.Linear(256, p))

        self.p_layer_net = nn.Sequential(
            nn.Linear(c["h_ctx_dim"] + c["z_dim"], 256), nn.ReLU(),
            nn.Linear(256, p))

        self.p_scale = math.sqrt(p)
        self.d_classes = c["d_classes"]; self.d_dim = c["d_dim"]

    def forward(self, Z, H_ctx, h_hw, pos_i, layer_mask=None):
        B, NL, _ = H_ctx.shape
        NC = pos_i.shape[1]

        ZL = Z.unsqueeze(1).expand(-1, NL, -1)
        hL = h_hw.unsqueeze(1).expand(-1, NL, -1)
        inp_L = torch.cat([H_ctx, ZL, hL], -1)           # [B, NL, 416]
        raw_T = torch.sigmoid(self.t_net(inp_L))          # [B, NL, 4]
        logits_D = self.d_net(inp_L).view(B, NL, self.d_dim, self.d_classes)

        ZC = Z.unsqueeze(1).expand(-1, NC, -1)
        hC = h_hw.unsqueeze(1).expand(-1, NC, -1)
        core_feat = self.p_core_net(torch.cat([pos_i, hC, ZC], -1))   # [B, NC, p]
        ZL_p = Z.unsqueeze(1).expand(-1, NL, -1)
        layer_feat = self.p_layer_net(torch.cat([H_ctx, ZL_p], -1))   # [B, NL, p]
        logits_P = torch.einsum("bcd,bld->bcl", core_feat, layer_feat) / self.p_scale

        if layer_mask is not None:
            logits_P = logits_P.masked_fill(~layer_mask.unsqueeze(1), float("-inf"))

        return raw_T, logits_D, logits_P


# ── Predictor ──────────────────────────────────────────────────────────────────

class Predictor(nn.Module):
    def __init__(self, c):
        super().__init__()
        ind = c["z_dim"] + c["h_ctx_dim"] + c["h_hw_dim"]
        self.backbone = nn.Sequential(
            nn.Linear(ind, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU())
        self.head_e = nn.Linear(64, 1); self.head_d = nn.Linear(64, 1)

    def forward(self, Z, h_seg, h_hw):
        h = self.backbone(torch.cat([Z, h_seg, h_hw], -1))
        return self.head_e(h).squeeze(-1), self.head_d(h).squeeze(-1)


# ── Full model ─────────────────────────────────────────────────────────────────

class SPMVAE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.hw_mlp = HW_MLP(c)
        self.cond_gnn = CondGNN(c)
        self.encoder = SPMEncoder(c)
        self.decoder = SPMDecoder(c)
        self.predictor = Predictor(c)

    def forward(self, batch, training=True, force_det=False):
        h_hw = self.hw_mlp(batch["x_hw"])
        H_ctx = self.cond_gnn(batch["X"], batch["A"], batch.get("layer_mask"))

        lm = batch.get("layer_mask")
        cm = batch.get("core_mask")

        if lm is not None:
            m = lm.unsqueeze(-1).float()
            h_seg = (H_ctx * m).sum(1) / m.sum(1).clamp(min=1.0)
        else:
            h_seg = H_ctx.mean(1)

        pos_i = batch["pos_i"]
        nl_actual = lm.float().sum(1).clamp(min=1).unsqueeze(-1) if lm is not None \
                    else torch.full((pos_i.shape[0], 1), H_ctx.shape[1],
                                    dtype=torch.float32, device=pos_i.device)
        layerno_norm = batch["layerno_gt"].float() / nl_actual
        p_enc_feat = torch.cat([pos_i, layerno_norm.unsqueeze(-1)], -1)  # [B, NC, 3]

        sample = training and not force_det
        Z, mu, logvar = self.encoder(
            H_ctx, batch["T"], batch["D"], p_enc_feat, h_hw,
            lm, cm, sample=sample)

        raw_T, logits_D, logits_P = self.decoder(Z, H_ctx, h_hw, pos_i, lm)

        e_hat, d_hat = self.predictor(Z.detach(), h_seg, h_hw)

        return {"mu": mu, "logvar": logvar, "Z": Z,
                "raw_T": raw_T, "logits_D": logits_D, "logits_P": logits_P,
                "e_hat": e_hat, "d_hat": d_hat}


# ── Loss ───────────────────────────────────────────────────────────────────────

class SPMLoss(nn.Module):
    def __init__(self, total_epochs, free_bits=0.05,
                 lambda_T=1.0, lambda_D=2.0, lambda_P=2.0, lambda_pred=1.0,
                 pred_warmup_epochs=20,
                 sample_warmup_frac=0.25, kld_warmup_frac=0.1):
        super().__init__()
        self.total_epochs = total_epochs; self.free_bits = free_bits
        self.lT, self.lD, self.lP, self.lPred = lambda_T, lambda_D, lambda_P, lambda_pred
        self.pred_warmup_epochs = pred_warmup_epochs
        self.sample_warmup_steps = max(int(total_epochs * sample_warmup_frac), 1)
        kld_start = self.sample_warmup_steps
        kld_end = kld_start + max(int(total_epochs * kld_warmup_frac), 1)
        self.kld_start = kld_start; self.kld_end = kld_end

    def is_deterministic(self, step):
        return step <= self.sample_warmup_steps

    def forward(self, out, tgt, step, layer_mask=None, core_mask=None, d_free_mask=None):
        B, NL, _ = out["raw_T"].shape
        _, NC, _ = out["logits_P"].shape

        L_T = self._mm((out["raw_T"] - tgt["T_norm"]).pow(2).mean(-1), layer_mask)

        Dc = (tgt["D_raw_int"] + 2).long().clamp(0, 5)
        ce_D = F.cross_entropy(out["logits_D"].reshape(-1, 6), Dc.reshape(-1),
                               reduction="none").reshape(B, NL, 3)
        mD = d_free_mask if d_free_mask is not None else torch.ones_like(ce_D, dtype=torch.bool)
        if layer_mask is not None:
            mD = mD & layer_mask.unsqueeze(-1)
        L_D = (ce_D * mD.float()).sum() / mD.float().sum().clamp(1)

        layerno_safe = tgt["layerno_gt"].clamp(min=0)
        ce_P = F.cross_entropy(out["logits_P"].reshape(-1, NL),
                               layerno_safe.reshape(-1).long(),
                               reduction="none").reshape(B, NC)
        L_P = self._mm(ce_P, core_mask)

        L_pred = ((out["e_hat"] - tgt["e_norm"]).pow(2).mean() +
                  (out["d_hat"] - tgt["d_norm"]).pow(2).mean())

        mu, lv = out["mu"], out["logvar"]
        kl_per_dim = -0.5 * (1 + lv - mu.pow(2) - lv.exp())
        L_KLD_freebits = torch.clamp(kl_per_dim - self.free_bits, min=0.0).sum(dim=-1).mean()
        L_KLD_raw = kl_per_dim.sum(dim=-1).mean()

        if step <= self.kld_start:
            kld_beta = 0.0
        elif step >= self.kld_end:
            kld_beta = 1.0
        else:
            kld_beta = (step - self.kld_start) / (self.kld_end - self.kld_start)
        pred_w = min(step / max(self.pred_warmup_epochs, 1), 1.0) * self.lPred
        total = (self.lT * L_T + self.lD * L_D + self.lP * L_P +
                 pred_w * L_pred + kld_beta * L_KLD_freebits)

        return {"total": total,
                "L_T": L_T.item(), "L_D": L_D.item(), "L_P": L_P.item(),
                "L_pred": L_pred.item(), "L_KLD": L_KLD_raw.item(),
                "L_KLD_freebits": L_KLD_freebits.item(),
                "kld_beta": kld_beta, "pred_w": pred_w}

    @staticmethod
    def _mm(x, mask):
        if mask is None: return x.mean()
        return (x * mask.float()).sum() / mask.float().sum().clamp(1)


# ── Normaliser ─────────────────────────────────────────────────────────────────

class Normaliser:
    C_MAX = 4096; SPATIAL_MAX = 224; MAC_MAX = 5e10; BYTES_MAX = 1e9
    XHW_LOG_IDX = {2: 512, 3: 1024, 7: 64, 8: 128}
    XHW_LIN_MAX = {0: 8, 1: 4, 4: 1024, 5: 64, 6: 16}

    def __init__(self): self.mu_e = 0.; self.sigma_e = 1.; self.mu_d = 0.; self.sigma_d = 1.

    def fit(self, e, d):
        le = np.log1p(np.array(e, np.float64)); ld = np.log1p(np.array(d, np.float64))
        self.mu_e = float(le.mean()); self.sigma_e = float(le.std()) or 1.
        self.mu_d = float(ld.mean()); self.sigma_d = float(ld.std()) or 1.

    def norm_labels(self, e, d):
        return ((math.log1p(e) - self.mu_e) / self.sigma_e,
                (math.log1p(d) - self.mu_d) / self.sigma_d)


# ── Dataset ────────────────────────────────────────────────────────────────────

MAX_NL = 32; MAX_NC = 64


def load_cache(d, mmap=True):
    mode = "r" if mmap else None
    def _a(arr):
        if mmap and hasattr(arr, "_mmap") and arr._mmap:
            try: arr._mmap.madvise(mmap_module.MADV_RANDOM)
            except: pass
        return arr
    for fname in ("data.npy", "_record.npy"):
        fp = os.path.join(d, fname)
        if os.path.exists(fp): return {"_record": _a(np.load(fp, mmap_mode=mode))}
    return {f[:-4]: _a(np.load(os.path.join(d, f), mmap_mode=mode))
            for f in os.listdir(d) if f.endswith(".npy")}


def save_cache(arrays, d):
    os.makedirs(d, exist_ok=True)
    for k, v in arrays.items(): np.save(os.path.join(d, f"{k}.npy"), v)


class ArrayDataset(Dataset):
    def __init__(self, arrays, max_NL=None, max_NC=None):
        self.a = arrays; self.structured = "_record" in arrays
        if self.structured:
            r = arrays["_record"]
            self.max_NL = max_NL or r.dtype["X"].shape[0]
            self.max_NC = max_NC or r.dtype["P"].shape[0]; self.n = len(r)
        else:
            self.max_NL = max_NL or arrays["X"].shape[1]
            self.max_NC = max_NC or arrays["P"].shape[1]; self.n = len(arrays["N_L"])

    def __len__(self): return self.n

    def __getitem__(self, idx):
        def nc_s(NC): return max(int(math.isqrt(NC)), 1)
        if self.structured:
            r = self.a["_record"][idx]; NL, NC = int(r["N_L"]), int(r["N_C"]); ns = nc_s(NC)
            pos = np.zeros((self.max_NC, 2), np.float32); ar = np.arange(NC)
            pos[:NC, 0] = (ar % ns) / ns; pos[:NC, 1] = (ar // ns) / ns
            layerno = np.array(r["layerno"], np.int64)
            return {"X": np.array(r["X"], np.float32),
                    "A": np.array(r["A"], np.float32),
                    "x_hw": np.array(r["xhw"], np.float32),
                    "T": np.array(r["T"], np.float32),
                    "D": ((np.array(r["D_raw"], np.float32) + 2) / 5).clip(0, 1),
                    "D_raw_int": np.array(r["D_raw"], np.int64),
                    "layerno_gt": layerno,
                    "pos_i": pos,
                    "d_free": np.array(r["dfree"], bool),
                    "layer_mask": (np.arange(self.max_NL) < NL),
                    "core_mask": (np.arange(self.max_NC) < NC),
                    "e_norm": np.float32(r["e_norm"]),
                    "d_norm": np.float32(r["d_norm"])}
        a = self.a; NL, NC = int(a["N_L"][idx]), int(a["N_C"][idx]); ns = nc_s(NC)
        pos = np.zeros((self.max_NC, 2), np.float32); ar = np.arange(NC)
        pos[:NC, 0] = (ar % ns) / ns; pos[:NC, 1] = (ar // ns) / ns
        layerno = a["layerno"][idx].astype(np.int64)
        return {"X": a["X"][idx].astype(np.float32),
                "A": a["A"][idx].astype(np.float32),
                "x_hw": a["xhw"][idx].astype(np.float32),
                "T": a["T"][idx].astype(np.float32),
                "D": ((a["D_raw"][idx].astype(np.float32) + 2) / 5).clip(0, 1),
                "D_raw_int": a["D_raw"][idx].astype(np.int64),
                "layerno_gt": layerno,
                "pos_i": pos,
                "d_free": a["dfree"][idx].astype(bool),
                "layer_mask": (np.arange(self.max_NL) < NL),
                "core_mask": (np.arange(self.max_NC) < NC),
                "e_norm": np.float32(a["e_norm"][idx]),
                "d_norm": np.float32(a["d_norm"][idx])}


def array_collate_fn(batch):
    out = {}
    for k in batch[0]:
        arr = np.stack([s[k] for s in batch])
        if arr.dtype == np.bool_: dt = torch.bool
        elif k == "layerno_gt" or arr.dtype == np.int64: dt = torch.long
        else: dt = torch.float32
        out[k] = torch.as_tensor(arr, dtype=dt)
    return out


def _pick_indices(nl_arr, nc_arr, target_total, nl1_cap_frac, rng, exclude=None):
    """
    Pick target_total indices from (nl_arr, nc_arr), stratified by (NL, NC) bucket
    so every combination present in the data is represented proportionally.
    NL=1 is capped at nl1_cap_frac of total to avoid it swamping everything.
    exclude: set of indices already used (for train/val/test non-overlap).
    """
    exclude = exclude or set()
    available = np.array([i for i in range(len(nl_arr)) if i not in exclude])

    nl_a = nl_arr[available]
    nc_a = nc_arr[available]

    # Build (NL, NC) buckets
    keys = sorted(set(zip(nl_a.tolist(), nc_a.tolist())))
    buckets = {k: available[np.where((nl_a == k[0]) & (nc_a == k[1]))[0]] for k in keys}

    nl1_keys = [k for k in keys if k[0] == 1]
    rest_keys = [k for k in keys if k[0] != 1]

    n_nl1 = int(target_total * nl1_cap_frac)
    n_rest = target_total - n_nl1

    # Distribute rest evenly across (NL>1, NC) buckets
    per_bucket = n_rest // max(len(rest_keys), 1)

    selected = []
    for k in rest_keys:
        take = min(per_bucket, len(buckets[k]))
        if take > 0:
            selected.append(rng.choice(buckets[k], size=take, replace=False))

    # Distribute NL=1 proportionally across NC values
    nl1_pool = np.concatenate([buckets[k] for k in nl1_keys]) if nl1_keys else np.array([], np.int64)
    if len(nl1_pool) > 0:
        take = min(n_nl1, len(nl1_pool))
        selected.append(rng.choice(nl1_pool, size=take, replace=False))

    idx = np.sort(np.concatenate(selected)) if selected else np.array([], np.int64)

    # Fill any shortfall from whatever is left
    shortfall = target_total - len(idx)
    if shortfall > 0:
        used = set(idx.tolist()) | exclude
        leftover = np.array([i for i in available if i not in used])
        if len(leftover) > 0:
            extra = rng.choice(leftover, size=min(shortfall, len(leftover)), replace=False)
            idx = np.sort(np.concatenate([idx, extra]))

    return idx


def build_balanced_subset(cache_root, subset_cache_dir, split_sizes,
                          nl1_cap_frac=0.5, seed=42, verbose=True):
    """
    Build train/val/test all from spm_cache/train so they share the same
    (NL, NC) distribution. Val and test are stratified subsets of train;
    they do not overlap with each other or with the train subset.
    """
    rng = np.random.default_rng(seed)
    marker = os.path.join(subset_cache_dir, "train", "_record.npy")
    if os.path.exists(marker):
        if verbose: print(f"\nLoading existing balanced subset: {subset_cache_dir}")
        datasets = {}
        for sp in split_sizes:
            sd = os.path.join(subset_cache_dir, sp)
            datasets[sp] = ArrayDataset(load_cache(sd, mmap=True))
            if verbose: print(f"  [{sp}] {len(datasets[sp]):,} samples")
        return datasets

    if verbose: print(f"\nBuilding v6 balanced subset from train cache → {subset_cache_dir}")

    # Load train cache only — all splits drawn from here for distribution match
    src_dir = os.path.join(cache_root, "train")
    arrays = load_cache(src_dir, mmap=True)
    structured = "_record" in arrays
    nl_arr = np.array(arrays["_record"]["N_L"] if structured else arrays["N_L"], dtype=int)
    nc_arr = np.array(arrays["_record"]["N_C"] if structured else arrays["N_C"], dtype=int)

    if verbose:
        from collections import Counter
        print(f"  Source: {len(nl_arr):,} samples  "
              f"NL={dict(sorted(Counter(nl_arr).items()))}  "
              f"NC={dict(sorted(Counter(nc_arr).items()))}")

    used = set()
    datasets = {}
    # Draw val and test first (smaller), then train gets the rest
    order = ["val", "test", "train"]
    indices = {}
    for sp in order:
        target = split_sizes[sp]
        idx = _pick_indices(nl_arr, nc_arr, target, nl1_cap_frac, rng, exclude=used)
        used.update(idx.tolist())
        indices[sp] = idx

    for sp in split_sizes:
        idx = indices[sp]
        sd_out = os.path.join(subset_cache_dir, sp)
        sub = {"_record": np.array(arrays["_record"][idx])} if structured else {
            k: np.array(v[idx]) for k, v in arrays.items()}
        save_cache(sub, sd_out)
        datasets[sp] = ArrayDataset(sub)
        nl_dist = dict(sorted({int(v): int((nl_arr[idx] == v).sum())
                                for v in np.unique(nl_arr[idx])}.items()))
        nc_dist = dict(sorted({int(v): int((nc_arr[idx] == v).sum())
                                for v in np.unique(nc_arr[idx])}.items()))
        if verbose:
            print(f"  [{sp}] {len(idx):,} samples  NL={nl_dist}  NC={nc_dist}")
    return datasets


# ── Training ───────────────────────────────────────────────────────────────────

class EarlyStopper:
    def __init__(self, patience=30, min_delta=1e-4):
        self.patience = patience; self.min_delta = min_delta
        self.best = float("inf"); self.counter = 0; self.should_stop = False

    def step(self, v):
        if v < self.best - self.min_delta: self.best = v; self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience: self.should_stop = True
        return self.should_stop


def _fmt(sec):
    if sec < 3600: return f"{int(sec)//60:02d}:{int(sec)%60:02d}"
    return f"{int(sec)//3600}:{(int(sec)%3600)//60:02d}:{int(sec)%60:02d}"


def _make_inp_tgt(b):
    inp = {k: b[k] for k in ("X", "A", "x_hw", "T", "D", "pos_i",
                               "layerno_gt", "layer_mask", "core_mask")}
    tgt = {"T_norm": b["T"], "D_raw_int": b["D_raw_int"],
           "layerno_gt": b["layerno_gt"],
           "e_norm": b["e_norm"], "d_norm": b["d_norm"]}
    return inp, tgt


def _run_epoch(model, loader, loss_fn, epoch, device, training,
               optimiser=None, force_det=False):
    model.train(training)
    totals = {"total": 0, "L_T": 0, "L_D": 0, "L_P": 0,
              "L_pred": 0, "L_KLD": 0, "L_KLD_freebits": 0, "kld_beta": 0}
    n = 0
    ctx = torch.enable_grad() if training else torch.no_grad()
    t0 = time.time()
    with ctx:
        for b in loader:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            inp, tgt = _make_inp_tgt(b)
            out = model(inp, training=training, force_det=force_det)
            L = loss_fn(out, tgt, epoch, b["layer_mask"], b["core_mask"], b["d_free"])
            if training:
                optimiser.zero_grad(); L["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
            totals["total"] += L["total"].item()
            for k in ("L_T", "L_D", "L_P", "L_pred", "L_KLD", "L_KLD_freebits", "kld_beta"):
                totals[k] += L[k]
            n += 1
    elapsed = time.time() - t0
    return {k: v / max(n, 1) for k, v in totals.items()}, elapsed


def run_overfit(model, loader, loss_fn, optimiser, total_steps, device,
                deterministic=False):
    model.train(True)
    step = 0; data_iter = iter(loader)
    mode_str = "deterministic Z=mu" if deterministic else "stochastic Z (VAE)"
    print(f"\n{'='*70}")
    print(f"OVERFIT TEST — {total_steps} steps  [{mode_str}]  (KLD disabled)")
    print(f"Expected: T→0, D→0, P→~0. P stuck ≈ log(avg_NL) means arch broken.")
    print(f"{'='*70}\n")
    training_flag = not deterministic
    with torch.enable_grad():
        while step < total_steps:
            try: b = next(data_iter)
            except StopIteration: data_iter = iter(loader); b = next(data_iter)
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            inp, tgt = _make_inp_tgt(b)
            out = model(inp, training=training_flag)
            L = loss_fn(out, tgt, step + 1, b["layer_mask"], b["core_mask"], b["d_free"])
            optimiser.zero_grad(); L["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimiser.step()
            step += 1
            if step == 1 or step % 10 == 0:
                print(f"  step {step:4d}  total={L['total'].item():.4f}  "
                      f"T={L['L_T']:.4f}  D={L['L_D']:.4f}  P={L['L_P']:.4f}  "
                      f"pred={L['L_pred']:.4f}  kld={L['L_KLD']:.3f}", flush=True)
    print(f"\nOverfit done.")


def train(model, train_loader, val_loader, *, total_epochs=400, lr=2e-3,
          weight_decay=1e-5, patience=30, checkpoint_dir="training_checkpoints_v6",
          log_dir="runs/spm_vae_v6", log_file=None, verbose=True,
          device="cpu", resume_from=None):
    cd = Path(checkpoint_dir); cd.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    loss_fn = SPMLoss(total_epochs=total_epochs,
                      sample_warmup_frac=0.25, kld_warmup_frac=0.1)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=total_epochs, eta_min=1e-6)
    stopper = EarlyStopper(patience=patience)
    model.to(device); best_val = float("inf"); history = []; se = 1

    lf = open(log_file, "a") if log_file else None

    def _log(msg):
        print(msg, flush=True)
        if lf:
            lf.write(msg + "\n"); lf.flush()

    if resume_from and os.path.exists(resume_from):
        _log(f"Resuming from {resume_from}")
        ck = torch.load(resume_from, map_location=device, weights_only=False)
        if ck.get("config") != CONFIG: _log("  [WARNING] CONFIG mismatch")
        model.load_state_dict(ck["model_state"]); opt.load_state_dict(ck["optim_state"])
        if "scheduler_state" in ck: sched.load_state_dict(ck["scheduler_state"])
        se = ck["epoch"] + 1
        hp = cd / "history.json"
        if hp.exists():
            with open(hp) as f: history = json.load(f)
        if history:
            bi = min(range(len(history)), key=lambda i: history[i]["val"]["total"])
            best_val = history[bi]["val"]["total"]
            stopper.best = best_val; stopper.counter = (len(history) - 1) - bi
        else:
            best_val = ck.get("val_loss", float("inf")); stopper.best = best_val
        _log(f"  start={se}  best_val={best_val:.4f}  counter={stopper.counter}/{patience}")
        if se > total_epochs:
            writer.close()
            if lf: lf.close()
            return history
    elif resume_from:
        _log(f"  {resume_from} not found — starting fresh.")

    _log(f"\n{'epoch':>6} {'phase':>10} {'lr':>8} "
         f"{'tr_total':>9} {'tr_T':>7} {'tr_D':>7} {'tr_P':>7} {'tr_pred':>8} {'tr_kld':>8} "
         f"{'va_total':>9} {'va_T':>7} {'va_D':>7} {'va_P':>7} "
         f"{'time':>7} {'best':>5}")

    for epoch in range(se, total_epochs + 1):
        lr_now = opt.param_groups[0]["lr"]
        force_det = loss_fn.is_deterministic(epoch)
        phase = "det-warm" if force_det else ("kld-ramp" if epoch <= loss_fn.kld_end else "full-vae")

        tr, tr_t = _run_epoch(model, train_loader, loss_fn, epoch, device,
                               True, optimiser=opt, force_det=force_det)
        va, va_t = _run_epoch(model, val_loader, loss_fn, epoch, device,
                               False, force_det=True)
        elapsed = tr_t + va_t

        for t, v in tr.items(): writer.add_scalar(f"train/{t}", v, epoch)
        for t, v in va.items(): writer.add_scalar(f"val/{t}", v, epoch)

        ib = va["total"] < best_val
        flag = "*" if ib else ""
        _log(f"{epoch:>6} {phase:>10} {lr_now:>8.2e} "
             f"{tr['total']:>9.4f} {tr['L_T']:>7.4f} {tr['L_D']:>7.4f} {tr['L_P']:>7.4f} "
             f"{tr['L_pred']:>8.4f} {tr['L_KLD']:>8.3f} "
             f"{va['total']:>9.4f} {va['L_T']:>7.4f} {va['L_D']:>7.4f} {va['L_P']:>7.4f} "
             f"{_fmt(elapsed):>7} {flag:>5}")

        st = {"epoch": epoch, "model_state": model.state_dict(),
              "optim_state": opt.state_dict(), "scheduler_state": sched.state_dict(),
              "val_loss": va["total"], "config": CONFIG}
        if ib: best_val = va["total"]; torch.save(st, cd / "best.pth")
        torch.save(st, cd / "latest.pth"); sched.step()
        history.append({"epoch": epoch, "lr": lr_now, "train": tr, "val": va})
        with open(cd / "history.json", "w") as f: json.dump(history, f, indent=2)

        if stopper.step(va["total"]):
            _log(f"\nEarly stop at epoch {epoch}. Best val: {best_val:.4f}")
            break

    writer.close()
    if lf: lf.close()
    _log(f"\nDone. Best val={best_val:.4f} → {cd}/")
    return history


def save_plots(history, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    metrics = ["total", "L_T", "L_D", "L_P", "L_pred", "L_KLD", "L_KLD_freebits"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, m in zip(axes.flat, metrics):
        ax.plot(epochs, [h["train"][m] for h in history], label="train")
        ax.plot(epochs, [h["val"][m] for h in history], label="val")
        ax.set_title(m); ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=.3)
    plt.tight_layout(); fig.savefig(os.path.join(out_dir, "all_losses.png"), dpi=120)
    plt.close(fig); print(f"Plots saved to {out_dir}/")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--nl-min", type=int, default=3)
    parser.add_argument("--overfit-steps", type=int, default=500)
    parser.add_argument("--overfit-det", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--patience", type=int, default=80)
    parser.add_argument("--ckpt-dir", type=str, default="training_checkpoints_v6")
    parser.add_argument("--cache-root", type=str,
                        default=os.environ.get("SPM_CACHE_ROOT", "spm_cache"))
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    log_file = os.path.join(Path.home(), "train_spm_v6.log")

    norm_stats_path = os.path.join(args.cache_root, "norm_stats.json")
    norm = Normaliser()
    if os.path.exists(norm_stats_path):
        with open(norm_stats_path) as f: st = json.load(f)
        norm.mu_e, norm.sigma_e = st["mu_e"], st["sigma_e"]
        norm.mu_d, norm.sigma_d = st["mu_d"], st["sigma_d"]
    else:
        print("ERROR: norm_stats.json not found."); sys.exit(1)

    SUBSET_CACHE_DIR = os.path.join(args.cache_root, "v6_balanced_250k")
    SUBSET_SIZES = {"train": 200_000, "val": 25_000, "test": 25_000}
    datasets = build_balanced_subset(
        args.cache_root, SUBSET_CACHE_DIR, SUBSET_SIZES, nl1_cap_frac=0.5)

    model = SPMVAE(CONFIG)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel params: {n_params:,}  Device: {device}")

    if args.overfit:
        rec = datasets["train"].a["_record"]
        nl_arr = np.array(rec["N_L"])
        multi_idxs = np.where(nl_arr >= args.nl_min)[0]
        if len(multi_idxs) == 0:
            print(f"No samples with N_L >= {args.nl_min} found."); sys.exit(1)
        rng = np.random.default_rng(42)
        chosen = rng.choice(multi_idxs, size=min(64, len(multi_idxs)), replace=False)
        print(f"\nOverfit: {len(chosen)} samples with N_L>={args.nl_min}")
        nl_chosen = nl_arr[chosen]
        print(f"  N_L dist: {dict(zip(*np.unique(nl_chosen, return_counts=True)))}")

        overfit_ds = Subset(datasets["train"], chosen.tolist())
        overfit_loader = DataLoader(overfit_ds, batch_size=len(chosen), shuffle=True,
                                    collate_fn=array_collate_fn)
        loss_fn = SPMLoss(total_epochs=args.overfit_steps,
                          pred_warmup_epochs=args.overfit_steps // 4,
                          sample_warmup_frac=1.0, kld_warmup_frac=0.0)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
        model.to(device)
        run_overfit(model, overfit_loader, loss_fn, opt, args.overfit_steps, device,
                    deterministic=args.overfit_det)
        sys.exit(0)

    num_workers = min(8, os.cpu_count() or 4)
    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                              collate_fn=array_collate_fn, num_workers=num_workers,
                              pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(datasets["val"], batch_size=args.batch_size, shuffle=True,
                            collate_fn=array_collate_fn, num_workers=4,
                            pin_memory=True, persistent_workers=True)

    ckpt = args.ckpt_dir
    latest = os.path.join(ckpt, "latest.pth")
    resume = None if args.no_resume else (latest if os.path.exists(latest) else None)

    history = train(model, train_loader, val_loader,
                    total_epochs=args.epochs, lr=args.lr, weight_decay=1e-5,
                    patience=args.patience, checkpoint_dir=ckpt,
                    log_dir="runs/spm_vae_v6", log_file=log_file,
                    verbose=True, device=str(device), resume_from=resume)

    if history:
        save_plots(history, f"{ckpt}/plots")
        best = min(history, key=lambda r: r["val"]["total"])
        print("\nBest val epoch:")
        for k in ("total", "L_T", "L_D", "L_P", "L_pred", "L_KLD"):
            print(f"  {k:>14}: {best['val'][k]:.4f}")
