#!/usr/bin/env python3
"""
train_spm.py (v4.3) — Detached Predictor, Z=128, D-Loss Weighted, ResMLP.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, math, csv, os, time, json, glob, random, sys
import mmap as mmap_module
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

CONFIG = {
    "z_dim": 128, "h_ctx_dim": 256, "h_hw_dim": 32, "x_dim": 24, "x_hw_dim": 9,
    "t_dim": 4, "d_dim": 3, "p_dim": 2, "gnn_heads": 4, "gnn_steps": 4,
    "d_classes": 6, "enc_pool_dim": 64,
    "max_grid": 8,           
    "p_grid_embed_dim": 64,  
    "p_seed_res": 2,         
    "p_seed_ch": 32,         
    "p_d_emb": 32,           
    "free_bits": 0.05,       
}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

class ResMLPBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(),
            nn.Linear(dim, dim), nn.LayerNorm(dim)
        )
    def forward(self, x): return x + self.net(x)

class HW_MLP(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(c["x_hw_dim"], c["h_hw_dim"]), nn.ReLU())
    def forward(s, x): return s.net(x)

class CondGNN(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.h = c["h_ctx_dim"]; s.nh = c["gnn_heads"]; s.steps = c["gnn_steps"]
        s.init_linear = nn.Linear(c["x_dim"], s.h)
        s.mha_steps = nn.ModuleList([nn.MultiheadAttention(s.h, s.nh, batch_first=True) for _ in range(s.steps)])
        s.update_linears = nn.ModuleList([nn.Linear(s.h*2, s.h) for _ in range(s.steps)])

    def forward(s, X, A, layer_mask=None):
        B, NL, _ = X.shape; H = F.relu(s.init_linear(X))
        block = (A.transpose(-2, -1) == 0); hp = (~block).any(-1)
        eye = torch.eye(NL, dtype=torch.bool, device=X.device).unsqueeze(0)
        block = block & ~((~hp).unsqueeze(-1) & eye)
        am = block.repeat_interleave(s.nh, dim=0); hpc = hp.unsqueeze(-1).float()
        for mha, upd in zip(s.mha_steps, s.update_linears):
            agg, _ = mha(H, H, H, attn_mask=am, need_weights=False)
            H = F.relu(upd(torch.cat([H, agg*hpc], -1)))
        if layer_mask is not None:
            m = layer_mask.unsqueeze(-1).float(); h_seg = (H*m).sum(1) / m.sum(1).clamp(min=1.0)
        else: h_seg = H.mean(1)
        return H, h_seg

class ComponentAttentionPool(nn.Module):
    def __init__(s, in_dim, embed_dim=64):
        super().__init__()
        s.embed = nn.Sequential(nn.Linear(in_dim, embed_dim), nn.ReLU()); s.attn_score = nn.Linear(embed_dim, 1)
    def forward(s, x, mask=None):
        f = s.embed(x); sc = s.attn_score(f)
        if mask is not None: sc = sc.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        return torch.sum(F.softmax(sc, dim=1) * f, dim=1)

class GridEncoderP(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.conv1 = nn.Conv2d(2, 32, 3, padding=1); s.conv2 = nn.Conv2d(32, c["p_grid_embed_dim"], 3, padding=1)
    def forward(s, P_grid):
        h = F.relu(s.conv1(P_grid)); h = F.relu(s.conv2(h))
        return h.mean(dim=[2, 3])  

class SPMEncoder(nn.Module):
    def __init__(s, c):
        super().__init__()
        e = c["enc_pool_dim"]
        s.pool_T = ComponentAttentionPool(c["t_dim"], e); s.pool_D = ComponentAttentionPool(c["d_dim"], e)
        s.grid_enc_P = GridEncoderP(c); s.pool_H = ComponentAttentionPool(c["h_ctx_dim"], e)
        
        g_dim = (e * 4) + c["h_hw_dim"]  
        s.in_proj = nn.Linear(g_dim, 256)
        s.deep_mlp = nn.Sequential(ResMLPBlock(256), ResMLPBlock(256), ResMLPBlock(256))
        s.fc_mu = nn.Linear(256, c["z_dim"]); s.fc_logvar = nn.Linear(256, c["z_dim"])

    def forward(s, T, D, P_grid, H_ctx, h_hw, layer_mask=None, sample=True):
        g_T = s.pool_T(T, layer_mask); g_D = s.pool_D(D, layer_mask)
        g_P = s.grid_enc_P(P_grid); g_H = s.pool_H(H_ctx, layer_mask)
        
        g = torch.cat([g_T, g_D, g_P, g_H, h_hw], -1)
        g = s.in_proj(g); g = s.deep_mlp(g)
        
        mu, logvar = s.fc_mu(g), s.fc_logvar(g)
        Z = mu + torch.randn_like(mu) * torch.exp(0.5*logvar) if sample else mu
        return Z, mu, logvar

class SpatialDecoderP(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.seed_res = c["p_seed_res"]; s.c0 = c["p_seed_ch"]; s.max_grid = c["max_grid"]
        s.seed_proj = nn.Linear(c["z_dim"], s.c0 * s.seed_res * s.seed_res)
        layers = []; ch = s.c0; r = s.seed_res
        while r < s.max_grid:
            layers += [nn.ConvTranspose2d(ch, ch, kernel_size=4, stride=2, padding=1), nn.ReLU()]
            r *= 2
        s.upsample = nn.Sequential(*layers); s.proj_out = nn.Conv2d(ch, c["p_d_emb"], kernel_size=1)

    def forward(s, Z):
        B = Z.shape[0]; seed = s.seed_proj(Z).view(B, s.c0, s.seed_res, s.seed_res)
        feat = s.upsample(seed); return s.proj_out(feat) 

class SPMDecoder(nn.Module):
    def __init__(s, c):
        super().__init__()
        ctx_dim = c["h_ctx_dim"] + c["x_dim"]  
        in_dim_td = c["z_dim"] + ctx_dim + c["h_hw_dim"]
        s.d_classes, s.d_dim = c["d_classes"], c["d_dim"]; s.max_grid = c["max_grid"]

        s.z_in_proj = nn.Linear(c["z_dim"], 256)
        s.z_deep_mlp = nn.Sequential(ResMLPBlock(256), ResMLPBlock(256), ResMLPBlock(256))
        s.z_out_proj = nn.Linear(256, c["z_dim"])

        s.t_net = nn.Sequential(
            nn.Linear(in_dim_td, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, c["t_dim"]))
            
        s.d_net = nn.Sequential(
            nn.Linear(in_dim_td, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, c["d_dim"] * c["d_classes"]))

        s.spatial_dec_P = SpatialDecoderP(c)
        s.p_layer_embed = nn.Sequential(
            nn.Linear(ctx_dim + c["h_hw_dim"] + 2, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Linear(64, c["p_d_emb"]))

    def forward(s, Z, H_ctx, X, h_hw, layer_mask=None, nc_sides=None, tau=1.0, training=True):
        Z = s.z_in_proj(Z); Z = s.z_deep_mlp(Z); Z = s.z_out_proj(Z)
        
        B, NL, _ = H_ctx.shape; ctx = torch.cat([H_ctx, X], dim=-1)               
        ZL = Z.unsqueeze(1).expand(-1, NL, -1); h_hw_L = h_hw.unsqueeze(1).expand(-1, NL, -1)
        inp_L = torch.cat([ZL, ctx, h_hw_L], -1)             

        raw_T = torch.sigmoid(s.t_net(inp_L))               
        prod = torch.prod(raw_T.clamp(min=1e-6), dim=-1)
        if layer_mask is not None: prod = prod.masked_fill(~layer_mask, float("-inf"))
        nc_actual = (nc_sides.float()**2).unsqueeze(-1) if nc_sides is not None else NL  
        alpha = F.softmax(prod, dim=-1) * nc_actual
        logits_D = s.d_net(inp_L).view(B, NL, s.d_dim, s.d_classes)

        feat = s.spatial_dec_P(Z)                            

        with torch.no_grad():
            if layer_mask is not None: nl_real = layer_mask.float().sum(1, keepdim=True)
            else: nl_real = torch.full((B, 1), float(NL), device=Z.device)
            l_idx = torch.arange(NL, device=Z.device, dtype=torch.float32)
            layer_idx_norm = (l_idx.unsqueeze(0) / (nl_real - 1).clamp(min=1)).unsqueeze(-1)
        alpha_norm = (alpha / nc_actual).unsqueeze(-1).detach()

        layer_inp = torch.cat([ctx, h_hw_L, layer_idx_norm, alpha_norm], dim=-1)
        e_l = s.p_layer_embed(layer_inp)                     

        logits_grid = torch.einsum("bdxy,bld->blxy", feat, e_l)  
        if layer_mask is not None: logits_grid = logits_grid.masked_fill(~layer_mask.view(B, NL, 1, 1), float("-inf"))

        MAX_NC = s.max_grid * s.max_grid
        logits_P = torch.zeros(B, MAX_NC, NL, device=Z.device)
        if nc_sides is None: nc_sides = torch.full((B,), s.max_grid, dtype=torch.long, device=Z.device)
        for b in range(B):
            ns = int(nc_sides[b].item()); g = logits_grid[b:b+1]
            g_finite = torch.nan_to_num(g, neginf=-1e4)  
            down = F.adaptive_avg_pool2d(g_finite, output_size=(ns, ns))
            flat = down.squeeze(0).permute(1, 2, 0).reshape(ns*ns, NL)
            logits_P[b, :ns*ns] = flat

        if layer_mask is not None: logits_P = logits_P.masked_fill(~layer_mask.unsqueeze(1), float("-inf"))
        P_soft = F.gumbel_softmax(logits_P, tau=tau, hard=False, dim=-1) if training else logits_P
        return raw_T, alpha, logits_D, logits_P, P_soft

class Predictor(nn.Module):
    def __init__(s, c):
        super().__init__()
        ind = c["z_dim"] + c["h_ctx_dim"] + c["h_hw_dim"]
        s.backbone = nn.Sequential(
            nn.Linear(ind, 256), nn.LayerNorm(256), nn.GELU(), 
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU())
        s.head_e = nn.Linear(64, 1); s.head_d = nn.Linear(64, 1)
    def forward(s, Z, h_seg, h_hw):
        h = s.backbone(torch.cat([Z, h_seg, h_hw], -1))
        return s.head_e(h).squeeze(-1), s.head_d(h).squeeze(-1)

class SPMVAE(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.hw_mlp = HW_MLP(c); s.cond_gnn = CondGNN(c)
        s.encoder = SPMEncoder(c); s.decoder = SPMDecoder(c); s.predictor = Predictor(c)

    def forward(s, batch, tau=1.0, training=True):
        h_hw = s.hw_mlp(batch["x_hw"])
        H, hs = s.cond_gnn(batch["X"], batch["A"], batch.get("layer_mask"))
        Z, mu, lv = s.encoder(batch["T"], batch["D"], batch["P_grid"], H, h_hw, batch.get("layer_mask"), sample=training)
        nc_sides = batch.get("nc_side")
        rT, al, lD, lP, Ps = s.decoder(Z, H, batch["X"], h_hw, batch.get("layer_mask"), nc_sides=nc_sides, tau=tau, training=training)
        
        # FIX 1: Detach Z to stop the Predictor from destroying the Latent Space!
        eh, dh = s.predictor(Z.detach(), hs, h_hw)
        
        return {"mu": mu, "logvar": lv, "Z": Z, "raw_T": rT, "alpha": al,
                "logits_D": lD, "logits_P": lP, "P_soft": Ps, "e_hat": eh, "d_hat": dh}

# ── Loss ───────────────────────────────────────────────────────────────────
class SPMLoss(nn.Module):
    # FIX 2: Rebalance Lambda_D to 5.0 and Lambda_P to 1.0
    def __init__(s, total_epochs, free_bits=0.05,
                 lambda_T=1.0, lambda_D=5.0, lambda_P=1.0, lambda_pred=1.0,
                 pred_warmup_epochs=20):
        super().__init__()
        s.total_epochs = total_epochs; s.free_bits = free_bits
        s.lT, s.lD, s.lP, s.lPred = lambda_T, lambda_D, lambda_P, lambda_pred
        s.pred_warmup_epochs = pred_warmup_epochs

    def forward(s, out, tgt, epoch, layer_mask=None, core_mask=None, d_free_mask=None):
        B, NL, _ = out["raw_T"].shape; _, NC, _ = out["logits_P"].shape

        L_T = s._mm((out["raw_T"] - tgt["T_norm"]).pow(2).mean(-1), layer_mask)
        Dc = (tgt["D_raw_int"] + 2).long()
        ce_D = F.cross_entropy(out["logits_D"].reshape(-1, 6), Dc.reshape(-1), reduction="none").reshape(B, NL, 3)
        mD = d_free_mask if d_free_mask is not None else torch.ones_like(ce_D, dtype=torch.bool)
        if layer_mask is not None: mD = mD & layer_mask.unsqueeze(-1)
        L_D = (ce_D * mD.float()).sum() / mD.float().sum().clamp(1)

        ce_P = F.cross_entropy(out["logits_P"].reshape(-1, NL), tgt["layerno_gt"].reshape(-1).long(), reduction="none").reshape(B, NC)
        L_P = s._mm(ce_P, core_mask)

        L_pred = (out["e_hat"] - tgt["e_norm"]).pow(2).mean() + (out["d_hat"] - tgt["d_norm"]).pow(2).mean()

        mu, lv = out["mu"], out["logvar"]
        kl_per_dim = -0.5 * (1 + lv - mu.pow(2) - lv.exp())         
        kl_free = torch.clamp(kl_per_dim - s.free_bits, min=0.0)
        L_KLD_freebits = kl_free.sum(dim=-1).mean()
        L_KLD_raw = kl_per_dim.sum(dim=-1).mean()  

        pw = min(epoch / max(s.pred_warmup_epochs, 1), 1.0) * s.lPred
        total = s.lT*L_T + s.lD*L_D + s.lP*L_P + pw*L_pred + L_KLD_freebits

        return {"total": total, "L_T": L_T.item(), "L_D": L_D.item(), "L_P": L_P.item(), "L_pred": L_pred.item(),
                "L_KLD": L_KLD_raw.item(), "L_KLD_freebits": L_KLD_freebits.item(), "pred_w": pw}

    @staticmethod
    def _mm(x, mask):
        if mask is None: return x.mean()
        return (x * mask.float()).sum() / mask.float().sum().clamp(1)

# ── Normaliser & Dataset Boilerplate (Unchanged) ───────────────────────────
class Normaliser:
    C_MAX = 4096; SPATIAL_MAX = 224; MAC_MAX = 5e10; BYTES_MAX = 1e9
    XHW_LOG_IDX = {2:512, 3:1024, 7:64, 8:128}; XHW_LIN_MAX = {0:8,1:4,4:1024,5:64,6:16}
    def __init__(s): s.mu_e=0.; s.sigma_e=1.; s.mu_d=0.; s.sigma_d=1.
    def fit(s, e, d):
        le=np.log1p(np.array(e,np.float64)); ld=np.log1p(np.array(d,np.float64))
        s.mu_e=float(le.mean()); s.sigma_e=float(le.std()) or 1.
        s.mu_d=float(ld.mean()); s.sigma_d=float(ld.std()) or 1.
    def norm_X(s, X):
        X=X.copy().astype(np.float32)
        for i,mx in [(7,s.C_MAX),(8,s.SPATIAL_MAX),(9,s.SPATIAL_MAX),(10,s.C_MAX),(11,s.SPATIAL_MAX),(12,s.SPATIAL_MAX)]:
            X[:,i]=np.log1p(X[:,i])/np.log1p(mx)
        X[:,13]=(X[:,13]-1)/6; X[:,14]=(X[:,14]-1)/6; X[:,15]=(X[:,15]-1)/3
        X[:,16]=np.log1p(X[:,16])/np.log1p(s.MAC_MAX)
        for i in [17,18,19]: X[:,i]=np.log1p(X[:,i])/np.log1p(s.BYTES_MAX)
        return np.clip(X,0,1)
    def norm_xhw(s, xhw):
        out=np.zeros(9,np.float32)
        for i,v in enumerate(xhw): out[i]=math.log1p(v)/math.log1p(s.XHW_LOG_IDX[i]) if i in s.XHW_LOG_IDX else v/s.XHW_LIN_MAX[i]
        return out
    @staticmethod
    def norm_T(T,Co,Ho,Wo,bs):
        T=T.astype(np.float32); T[:,0]/=max(bs,1); T[:,1]/=np.maximum(Co,1); T[:,2]/=np.maximum(Ho,1); T[:,3]/=np.maximum(Wo,1)
        return np.clip(T,0,1)
    @staticmethod
    def norm_P(P,NL,siz):
        P=P.astype(np.float32); P[:,0]/=max(NL-1,1)
        for i in range(len(P)): P[i,1]=P[i,1]/max(int(siz[int(P[i,0])])-1,1)
        return np.clip(P,0,1)
    def norm_labels(s,e,d): return (math.log1p(e)-s.mu_e)/s.sigma_e,(math.log1p(d)-s.mu_d)/s.sigma_d

MAX_NL=32; MAX_NC=64; MAX_GRID=8
def _strip(s): return s.strip().strip("[]")
def parse_P(s):
    r=[]
    for e in _strip(s).split(";"):
        if not e: continue
        _,v=e.split("->"); ln,pn=v.split(":"); r.append([int(ln),int(pn)])
    return np.array(r,np.int32)
def parse_T(s):
    r=[]
    for e in _strip(s).split(";"):
        if not e: continue
        _,v=e.split("->"); b,c,h,w=v.split(":"); r.append([int(b),int(c),int(h),int(w)])
    return np.array(r,np.int32)
def parse_D(s):
    r=[]
    for e in _strip(s).split(";"):
        if not e: continue
        _,v=e.split("->"); r.append([int(x) for x in v.split(":")])
    return np.array(r,np.int32)
def parse_X(s):
    r=[]
    for e in _strip(s).split(";"):
        if not e: continue
        _,v=e.split("->"); r.append([float(x) for x in v.split(":")])
    return np.array(r,np.float32)
def parse_A(s):
    r=[]
    for e in _strip(s).split(";"):
        if not e: continue
        a,b=e.split("->"); r.append((int(a),int(b)))
    return r
def parse_xhw(s): return [float(v) for v in _strip(s).split(";")]
def build_d_free_mask(D,X):
    NL=D.shape[0]; m=np.ones((NL,3),bool)
    for l in range(NL):
        if int(X[l,20])==0: m[l,1]=False
        if int(X[l,21])==0: m[l,0]=False
    return m

def nn_resize_2d(arr, out_size):
    H, W = arr.shape[-2], arr.shape[-1]
    idx_h = (np.arange(out_size) * H / out_size).astype(int).clip(0, H-1)
    idx_w = (np.arange(out_size) * W / out_size).astype(int).clip(0, W-1)
    return arr[..., idx_h, :][..., :, idx_w]

def save_cache(arrays,d):
    os.makedirs(d,exist_ok=True)
    for k,v in arrays.items(): np.save(os.path.join(d,f"{k}.npy"),v)

def load_cache(d,mmap=True):
    mode="r" if mmap else None
    def _a(arr):
        if mmap and hasattr(arr,"_mmap") and arr._mmap:
            try: arr._mmap.madvise(mmap_module.MADV_RANDOM)
            except: pass
        return arr
    dp=os.path.join(d,"data.npy")
    if os.path.exists(dp): return {"_record":_a(np.load(dp,mmap_mode=mode))}
    return {f[:-4]:_a(np.load(os.path.join(d,f),mmap_mode=mode)) for f in os.listdir(d) if f.endswith(".npy")}

class ArrayDataset(Dataset):
    def __init__(s, arrays, max_NL=None, max_NC=None):
        s.a=arrays; s.structured="_record" in arrays
        if s.structured:
            r=arrays["_record"]; s.max_NL=max_NL or r.dtype["X"].shape[0]
            s.max_NC=max_NC or r.dtype["P"].shape[0]; s.n=len(r)
        else:
            s.max_NL=max_NL or arrays["X"].shape[1]
            s.max_NC=max_NC or arrays["P"].shape[1]; s.n=len(arrays["N_L"])

    def __len__(s): return s.n

    def _build_p_grid(s, layerno_valid, NC):
        ns = max(int(math.isqrt(NC)), 1)
        layer_grid = layerno_valid[:ns*ns].reshape(ns, ns).astype(np.float32)
        layer_grid_norm = layer_grid / max(layer_grid.max(), 1.0)
        rank_grid = (np.arange(ns*ns).reshape(ns, ns) % ns).astype(np.float32) / max(ns-1, 1)
        grid2 = np.stack([layer_grid_norm, rank_grid], axis=0)  
        return nn_resize_2d(grid2, MAX_GRID).astype(np.float32)  

    def __getitem__(s, idx):
        nc_s = lambda NC: max(int(math.isqrt(NC)), 1)
        if s.structured:
            r=s.a["_record"][idx]; NL,NC=int(r["N_L"]),int(r["N_C"]); ns=nc_s(NC)
            pos=np.zeros((s.max_NC,2),np.float32); ar=np.arange(NC)
            pos[:NC,0]=(ar%ns)/ns; pos[:NC,1]=(ar//ns)/ns
            layerno = np.array(r["layerno"], np.int64)
            P_grid = s._build_p_grid(layerno[:NC], NC)
            return {"X":np.array(r["X"],np.float32),"A":np.array(r["A"],np.float32),
                    "x_hw":np.array(r["xhw"],np.float32),"T":np.array(r["T"],np.float32),
                    "D":((np.array(r["D_raw"],np.float32)+2)/5).clip(0,1),
                    "D_raw_int":np.array(r["D_raw"],np.int64),
                    "P":np.array(r["P"],np.float32),"layerno_gt":layerno,
                    "pos_i":pos,"d_free":np.array(r["dfree"],bool),
                    "layer_mask":(np.arange(s.max_NL)<NL),"core_mask":(np.arange(s.max_NC)<NC),
                    "e_norm":np.float32(r["e_norm"]),"d_norm":np.float32(r["d_norm"]),
                    "P_grid": P_grid, "nc_side": np.int64(ns)}
        a=s.a; NL,NC=int(a["N_L"][idx]),int(a["N_C"][idx]); ns=nc_s(NC)
        pos=np.zeros((s.max_NC,2),np.float32); ar=np.arange(NC)
        pos[:NC,0]=(ar%ns)/ns; pos[:NC,1]=(ar//ns)/ns
        layerno = a["layerno"][idx].astype(np.int64)
        P_grid = s._build_p_grid(layerno[:NC], NC)
        return {"X":a["X"][idx].astype(np.float32),"A":a["A"][idx].astype(np.float32),
                "x_hw":a["xhw"][idx].astype(np.float32),"T":a["T"][idx].astype(np.float32),
                "D":((a["D_raw"][idx].astype(np.float32)+2)/5).clip(0,1),
                "D_raw_int":a["D_raw"][idx].astype(np.int64),
                "P":a["P"][idx].astype(np.float32),"layerno_gt":layerno,
                "pos_i":pos,"d_free":a["dfree"][idx].astype(bool),
                "layer_mask":(np.arange(s.max_NL)<NL),"core_mask":(np.arange(s.max_NC)<NC),
                "e_norm":np.float32(a["e_norm"][idx]),"d_norm":np.float32(a["d_norm"][idx]),
                "P_grid": P_grid, "nc_side": np.int64(ns)}

def array_collate_fn(batch):
    out={}
    for k in batch[0]:
        arr=np.stack([s[k] for s in batch])
        if arr.dtype==np.bool_: dt=torch.bool
        elif k=="nc_side" or arr.dtype==np.int64: dt=torch.long
        else: dt=torch.float32
        out[k]=torch.as_tensor(arr,dtype=dt)
    return out

def build_balanced_subset(cache_root, subset_cache_dir, split_sizes, nl1_cap_frac=0.5, seed=42, verbose=True):
    rng = np.random.default_rng(seed)
    datasets = {}
    marker = os.path.join(subset_cache_dir, "train", "N_L.npy")
    marker_rec = os.path.join(subset_cache_dir, "train", "_record.npy")
    
    if os.path.exists(marker) or os.path.exists(marker_rec):
        if verbose: print(f"\nLoading existing balanced subset from disk: {subset_cache_dir}")
        for sp in split_sizes.keys():
            sd = os.path.join(subset_cache_dir, sp)
            datasets[sp] = ArrayDataset(load_cache(sd, mmap=True))
            if verbose: print(f"  [{sp}] {len(datasets[sp]):,} samples loaded instantly.")
        return datasets

    if verbose: print(f"\nBuilding and saving balanced subset to {subset_cache_dir} (One-time I/O cost)...")
    for sp, target_total in split_sizes.items():
        sd_in = os.path.join(cache_root, sp); sd_out = os.path.join(subset_cache_dir, sp)
        if not os.path.exists(sd_in): raise FileNotFoundError(f"Raw cache directory not found: {sd_in}")
            
        arrays = load_cache(sd_in, mmap=True); structured = "_record" in arrays
        nl_arr = np.array(arrays["_record"]["N_L"]) if structured else np.array(arrays["N_L"])
        n_total = len(nl_arr); nl_values = sorted(int(v) for v in np.unique(nl_arr))
        buckets = {v: np.where(nl_arr == v)[0] for v in nl_values}
        n_nl1_target = int(target_total * nl1_cap_frac) if 1 in buckets else 0
        nl_rest = [v for v in nl_values if v != 1]
        per_bucket_target = (target_total - n_nl1_target) // max(len(nl_rest), 1)

        selected_idx = []; achieved = {}; nl1_used_idx = None
        for v in nl_values:
            target = n_nl1_target if v == 1 else per_bucket_target
            avail = len(buckets[v]); take = min(target, avail); achieved[v] = take
            if take > 0:
                chosen = rng.choice(buckets[v], size=take, replace=False); selected_idx.append(chosen)
                if v == 1: nl1_used_idx = set(int(i) for i in chosen)

        selected_idx_concat = np.concatenate(selected_idx) if selected_idx else np.array([], dtype=np.int64)
        shortfall = target_total - len(selected_idx_concat)
        if shortfall > 0 and 1 in buckets:
            used = nl1_used_idx or set(); remaining_nl1 = np.array([i for i in buckets[1] if int(i) not in used])
            extra_take = min(shortfall, len(remaining_nl1))
            if extra_take > 0:
                extra = rng.choice(remaining_nl1, size=extra_take, replace=False)
                selected_idx_concat = np.concatenate([selected_idx_concat, extra])
                achieved[1] = achieved.get(1, 0) + extra_take

        selected_idx_concat = np.sort(selected_idx_concat)
        if structured: sub = {"_record": np.array(arrays["_record"][selected_idx_concat])}
        else: sub = {k: np.array(v[selected_idx_concat]) for k, v in arrays.items()}
            
        save_cache(sub, sd_out); datasets[sp] = ArrayDataset(sub)
    return datasets

# ── Training ───────────────────────────────────────────────────────────────
class EarlyStopper:
    def __init__(s,patience=30,min_delta=1e-4): s.patience=patience;s.min_delta=min_delta;s.best=float("inf");s.counter=0;s.should_stop=False
    def step(s,v):
        if v<s.best-s.min_delta: s.best=v;s.counter=0
        else:
            s.counter+=1
            if s.counter>=s.patience: s.should_stop=True
        return s.should_stop

def _fmt(sec):
    if sec<3600: return f"{int(sec)//60:02d}:{int(sec)%60:02d}"
    return f"{int(sec)//3600}:{(int(sec)%3600)//60:02d}:{int(sec)%60:02d}"

def _run_epoch(model,loader,loss_fn,optimiser,epoch,device,training,tau):
    model.train(training)
    totals={"total":0,"L_T":0,"L_D":0,"L_P":0,"L_pred":0,"L_KLD":0,"L_KLD_freebits":0}
    n=0;nb=len(loader);ms={int(nb*f) for f in (.25,.5,.75)};ms.add(nb-1);t0=time.time()
    tag="train" if training else "val"; ctx=torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for bi,b in enumerate(loader):
            b={k:v.to(device,non_blocking=True) for k,v in b.items()}
            inp={k:b[k] for k in ("X","A","x_hw","T","D","P_grid","layer_mask","core_mask","nc_side")}
            tgt={"T_norm":b["T"],"D_raw_int":b["D_raw_int"],"layerno_gt":b["layerno_gt"],
                 "e_norm":b["e_norm"],"d_norm":b["d_norm"]}
            out=model(inp,tau=tau,training=training)
            L=loss_fn(out,tgt,epoch,b["layer_mask"],b["core_mask"],b["d_free"])
            if training:
                optimiser.zero_grad(); L["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.); optimiser.step()
            totals["total"]+=L["total"].item()
            for k in ("L_T","L_D","L_P","L_pred","L_KLD","L_KLD_freebits"): totals[k]+=L[k]
            n+=1
            if bi in ms:
                el=time.time()-t0; eta=el/(bi+1)*(nb-bi-1); a={k:v/n for k,v in totals.items()}
                print(f"  [{tag}] {100*(bi+1)/nb:3.0f}%  {bi+1}/{nb}  T={a['L_T']:.4f} D={a['L_D']:.4f} "
                      f"P={a['L_P']:.4f} pred={a['L_pred']:.4f} kld={a['L_KLD']:.3f} "
                      f"kld_fb={a['L_KLD_freebits']:.3f}  total={a['total']:.4f}  "
                      f"{_fmt(el)}<{_fmt(eta)}",flush=True)
    return {k:v/max(n,1) for k,v in totals.items()}

def train(model,train_loader,val_loader,*,total_epochs=400,lr=1e-3,weight_decay=1e-5,
          patience=30,tau_start=1.,tau_end=.1,checkpoint_dir="training_checkpoints_v4",
          log_dir="runs/spm_vae_v4",verbose=True,device="cpu",resume_from=None):
    cd=Path(checkpoint_dir); cd.mkdir(parents=True,exist_ok=True)
    writer=SummaryWriter(log_dir=log_dir); stopper=EarlyStopper(patience=patience)
    loss_fn=SPMLoss(total_epochs=total_epochs)
    opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=weight_decay)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=.5,patience=10,min_lr=1e-6)
    model.to(device); best_val=float("inf"); history=[]; se=1
    if resume_from and os.path.exists(resume_from):
        if verbose: print(f"Resuming from {resume_from}")
        ck=torch.load(resume_from,map_location=device,weights_only=False)
        if ck.get("config")!=CONFIG: print("  [WARNING] CONFIG mismatch")
        model.load_state_dict(ck["model_state"]); opt.load_state_dict(ck["optim_state"])
        if "scheduler_state" in ck: sched.load_state_dict(ck["scheduler_state"])
        se=ck["epoch"]+1; hp=cd/"history.json"
        if hp.exists():
            with open(hp) as f: history=json.load(f)
        if history:
            bi=min(range(len(history)),key=lambda i:history[i]["val"]["total"])
            best_val=history[bi]["val"]["total"]; stopper.best=best_val; stopper.counter=(len(history)-1)-bi
        else: best_val=ck.get("val_loss",float("inf")); stopper.best=best_val
        if verbose: print(f"  start={se} best_val={best_val:.4f} counter={stopper.counter}/{patience}")
        if se>total_epochs: writer.close(); return history
    elif resume_from and verbose: print(f"  {resume_from} not found — fresh.")
    for epoch in range(se,total_epochs+1):
        frac=(epoch-1)/max(total_epochs-1,1); tau=tau_start+frac*(tau_end-tau_start)
        pw=min(epoch/max(loss_fn.pred_warmup_epochs,1),1.)*loss_fn.lPred
        lr_now=opt.param_groups[0]["lr"]; t0=time.time()
        if verbose: print(f"\n{'='*80}\nEpoch {epoch}/{total_epochs}  tau={tau:.3f}  pred_w={pw:.3f}  lr={lr_now:.2e}")
        tr=_run_epoch(model,train_loader,loss_fn,opt,epoch,device,True,tau)
        va=_run_epoch(model,val_loader,loss_fn,opt,epoch,device,False,tau)
        el=time.time()-t0
        for t,v in tr.items(): writer.add_scalar(f"train/{t}",v,epoch)
        for t,v in va.items(): writer.add_scalar(f"val/{t}",v,epoch)
        ib=va["total"]<best_val; flag=" *NEW BEST*" if ib else ""
        if verbose:
            print(f"\n  Epoch {epoch} ({_fmt(el)}){flag}\n  {'':>10} {'total':>8} {'L_T':>8} {'L_D':>8} "
                  f"{'L_P':>8} {'L_pred':>8} {'L_KLD':>8} {'kld_fb':>8}")
            print(f"  {'train':>10} {tr['total']:>8.4f} {tr['L_T']:>8.4f} {tr['L_D']:>8.4f} "
                  f"{tr['L_P']:>8.4f} {tr['L_pred']:>8.4f} {tr['L_KLD']:>8.4f} {tr['L_KLD_freebits']:>8.4f}")
            print(f"  {'val':>10} {va['total']:>8.4f} {va['L_T']:>8.4f} {va['L_D']:>8.4f} "
                  f"{va['L_P']:>8.4f} {va['L_pred']:>8.4f} {va['L_KLD']:>8.4f} {va['L_KLD_freebits']:>8.4f}")
        st={"epoch":epoch,"model_state":model.state_dict(),"optim_state":opt.state_dict(),
            "scheduler_state":sched.state_dict(),"val_loss":va["total"],"config":CONFIG}
        if ib: best_val=va["total"]; torch.save(st,cd/"best.pth")
        torch.save(st,cd/"latest.pth"); sched.step(va["total"])
        history.append({"epoch":epoch,"tau":tau,"lr":lr_now,"train":tr,"val":va})
        with open(cd/"history.json","w") as f: json.dump(history,f,indent=2)
        if stopper.step(va["total"]): print(f"\nEarly stop at epoch {epoch}. Best val: {best_val:.4f}"); break
    writer.close()
    if verbose: print(f"\nDone. Best val={best_val:.4f} -> {cd}/")
    return history

def save_plots(history,out_dir):
    os.makedirs(out_dir,exist_ok=True); epochs=[h["epoch"] for h in history]
    metrics=["total","L_T","L_D","L_P","L_pred","L_KLD","L_KLD_freebits"]
    fig,axes=plt.subplots(2,4,figsize=(18,8))
    for ax,m in zip(axes.flat,metrics):
        ax.plot(epochs,[h["train"][m] for h in history],label="train")
        ax.plot(epochs,[h["val"][m] for h in history],label="val")
        ax.set_title(m); ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=.3)
    plt.tight_layout(); fig.savefig(os.path.join(out_dir,"all_losses.png"),dpi=120); plt.close(fig)
    print(f"Plots saved to {out_dir}/")

# ── Main ───────────────────────────────────────────────────────────────────
if __name__=='__main__':
    CACHE_ROOT=os.environ.get("SPM_CACHE_ROOT","spm_cache"); BATCH_SIZE=128
    norm_stats_path=os.path.join(CACHE_ROOT,"norm_stats.json"); norm=Normaliser()
    if os.path.exists(norm_stats_path):
        with open(norm_stats_path) as f: st=json.load(f)
        norm.mu_e,norm.sigma_e=st["mu_e"],st["sigma_e"]; norm.mu_d,norm.sigma_d=st["mu_d"],st["sigma_d"]
    else:
        print("ERROR: norm_stats.json not found."); sys.exit(1)

    SUBSET_CACHE_DIR = os.path.join(CACHE_ROOT, "v4_balanced_250k")
    SUBSET_SIZES = {"train": 200_000, "val": 25_000, "test": 25_000}
    NL1_CAP_FRAC = 0.5
    
    datasets = build_balanced_subset(CACHE_ROOT, SUBSET_CACHE_DIR, SUBSET_SIZES, nl1_cap_frac=NL1_CAP_FRAC)
    
    # 1-BATCH OVERFIT TEST (Left in to prove L_D works this time)
    datasets["train"] = torch.utils.data.Subset(datasets["train"], range(128))

    train_ds,val_ds=datasets["train"],datasets["val"]
    train_loader=DataLoader(train_ds,batch_size=BATCH_SIZE,shuffle=True,collate_fn=array_collate_fn,
                            num_workers=8,pin_memory=True,persistent_workers=True)
    val_loader=DataLoader(val_ds,batch_size=BATCH_SIZE,shuffle=False,collate_fn=array_collate_fn,
                          num_workers=4,pin_memory=True,persistent_workers=True)

    model=SPMVAE(CONFIG); np_=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nParams: {np_:,}  Device: {device}")
    
    CKPT="training_checkpoints_v4"; latest=os.path.join(CKPT,"latest.pth")
    resume=latest if os.path.exists(latest) else None
    
    history=train(model,train_loader,val_loader,total_epochs=400,lr=1e-3,weight_decay=1e-5,
                  patience=30,tau_start=1.,tau_end=.1,checkpoint_dir=CKPT,log_dir="runs/spm_vae_v4",
                  verbose=True,device=str(device),resume_from=resume)
    if history:
        save_plots(history,f"{CKPT}/plots")
        best=min(history,key=lambda r:r["val"]["total"])
        for k in ("total","L_T","L_D","L_P","L_pred","L_KLD","L_KLD_freebits"): print(f"  val {k:>14}: {best['val'][k]:.4f}")