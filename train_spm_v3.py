#!/usr/bin/env python3
"""
train_spm.py (v3) — L_T sigmoid fix, all-CSV row-level split, 20K epoch cap,
MSE loss for D and P, pred warmup, stronger KLD, factored P-head with Z+layer_idx+alpha.
Checkpoints: training_checkpoints_v3/
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, math, csv, os, time, json, glob, random
import mmap as mmap_module
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

CONFIG = {"z_dim":128,"h_ctx_dim":256,"h_hw_dim":32,"x_dim":24,"x_hw_dim":9,
          "t_dim":4,"d_dim":3,"p_dim":2,"gnn_heads":4,"gnn_steps":4,
          "d_classes":6,"enc_pool_dim":64,"z_proj_dim":32,"p_feat_dim":32}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)
if torch.cuda.is_available(): print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

# ── Model ──────────────────────────────────────────────────────────────────
class HW_MLP(nn.Module):
    def __init__(s,c): super().__init__(); s.net=nn.Sequential(nn.Linear(c["x_hw_dim"],c["h_hw_dim"]),nn.ReLU())
    def forward(s,x): return s.net(x)

class CondGNN(nn.Module):
    def __init__(s,c):
        super().__init__(); s.h=c["h_ctx_dim"]; s.nh=c["gnn_heads"]; s.steps=c["gnn_steps"]
        s.init_linear=nn.Linear(c["x_dim"],s.h)
        s.mha_steps=nn.ModuleList([nn.MultiheadAttention(s.h,s.nh,batch_first=True) for _ in range(s.steps)])
        s.update_linears=nn.ModuleList([nn.Linear(s.h*2,s.h) for _ in range(s.steps)])
    def forward(s,X,A,layer_mask=None):
        B,NL,_=X.shape; H=F.relu(s.init_linear(X))
        block=(A.transpose(-2,-1)==0); hp=(~block).any(-1)
        eye=torch.eye(NL,dtype=torch.bool,device=X.device).unsqueeze(0)
        block=block&~((~hp).unsqueeze(-1)&eye)
        am=block.repeat_interleave(s.nh,dim=0); hpc=hp.unsqueeze(-1).float()
        for mha,upd in zip(s.mha_steps,s.update_linears):
            agg,_=mha(H,H,H,attn_mask=am,need_weights=False); H=F.relu(upd(torch.cat([H,agg*hpc],-1)))
        if layer_mask is not None:
            m=layer_mask.unsqueeze(-1).float(); h_seg=(H*m).sum(1)/m.sum(1).clamp(min=1.)
        else: h_seg=H.mean(1)
        return H, h_seg

class ComponentAttentionPool(nn.Module):
    def __init__(s,in_dim,embed_dim=64):
        super().__init__(); s.embed=nn.Sequential(nn.Linear(in_dim,embed_dim),nn.ReLU()); s.attn_score=nn.Linear(embed_dim,1)
    def forward(s,x,mask=None):
        f=s.embed(x); sc=s.attn_score(f)
        if mask is not None: sc=sc.masked_fill(~mask.unsqueeze(-1),float("-inf"))
        return torch.sum(F.softmax(sc,dim=1)*f,dim=1)

class SPMEncoder(nn.Module):
    def __init__(s,c):
        super().__init__(); e=c["enc_pool_dim"]
        s.pool_T=ComponentAttentionPool(c["t_dim"],e); s.pool_D=ComponentAttentionPool(c["d_dim"],e)
        s.pool_P=ComponentAttentionPool(c["p_dim"]+2,e)
        s.fc_mu=nn.Linear(e*3,c["z_dim"]); s.fc_logvar=nn.Linear(e*3,c["z_dim"])
        
    def forward(s,T,D,P,pos_i,lm=None,cm=None,sample=True):
        P_spatial = torch.cat([P, pos_i], -1)
        g=torch.cat([s.pool_T(T,lm),s.pool_D(D,lm),s.pool_P(P_spatial,cm)],-1)
        mu,lv=s.fc_mu(g),s.fc_logvar(g)
        Z=mu+torch.randn_like(mu)*torch.exp(.5*lv) if sample else mu
        return Z,mu,lv

class SPMDecoder(nn.Module):
    def __init__(s,c):
        super().__init__()
        ind=c["z_dim"]+c["h_ctx_dim"]+c["h_hw_dim"]; s.dc=c["d_classes"]; s.dd=c["d_dim"]
        zp,pf=c["z_proj_dim"],c["p_feat_dim"]
        s.t_net=nn.Sequential(nn.Linear(ind,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,c["t_dim"]))
        s.d_net=nn.Sequential(nn.Linear(ind,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,c["d_dim"]*c["d_classes"]))
        s.z_proj_p=nn.Sequential(nn.Linear(c["z_dim"],zp),nn.ReLU())
        s.p_core_net=nn.Sequential(nn.Linear(zp+2,64),nn.ReLU(),nn.Linear(64,pf),nn.ReLU())
        s.p_layer_net=nn.Sequential(nn.Linear(zp+2,64),nn.ReLU(),nn.Linear(64,pf),nn.ReLU())
    def forward(s,Z,H_ctx,h_hw,pos_i,layer_mask=None,tau=1.,training=True):
        B,NL,_=H_ctx.shape; _,NC,_=pos_i.shape
        ZL=Z.unsqueeze(1).expand(-1,NL,-1)
        inp_L=torch.cat([ZL,H_ctx,h_hw.unsqueeze(1).expand(-1,NL,-1)],-1)
        raw_T=torch.sigmoid(s.t_net(inp_L))
        prod=torch.prod(raw_T.clamp(min=1e-6),dim=-1)
        if layer_mask is not None: prod=prod.masked_fill(~layer_mask,float("-inf"))
        alpha=F.softmax(prod,dim=-1)*NC
        logits_D=s.d_net(inp_L).view(B,NL,s.dd,s.dc)
        zp=s.z_proj_p(Z)
        zpC=zp.unsqueeze(1).expand(-1,NC,-1)
        core_feat=s.p_core_net(torch.cat([zpC,pos_i],-1))
        with torch.no_grad():
            nlr=layer_mask.float().sum(1,keepdim=True) if layer_mask is not None else torch.full((B,1),float(NL),device=Z.device)
            li=torch.arange(NL,device=Z.device,dtype=torch.float32)
            lin=(li.unsqueeze(0)/(nlr-1).clamp(min=1)).unsqueeze(-1)
        an=(alpha/NC).unsqueeze(-1).detach()
        zpL=zp.unsqueeze(1).expand(-1,NL,-1)
        layer_feat=s.p_layer_net(torch.cat([zpL,lin,an],-1))
        logits_P=torch.einsum("bci,bli->bcl",core_feat,layer_feat)
        if layer_mask is not None: logits_P=logits_P.masked_fill(~layer_mask.unsqueeze(1),float("-inf"))
        P_soft=F.gumbel_softmax(logits_P,tau=tau,hard=False,dim=-1) if training else logits_P
        return raw_T,alpha,logits_D,logits_P,P_soft

class Predictor(nn.Module):
    def __init__(s,c):
        super().__init__(); ind=c["z_dim"]+c["h_ctx_dim"]+c["h_hw_dim"]
        s.backbone=nn.Sequential(nn.Linear(ind,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU())
        s.head_e=nn.Linear(64,1); s.head_d=nn.Linear(64,1)
    def forward(s,Z,h_seg,h_hw):
        h=s.backbone(torch.cat([Z,h_seg,h_hw],-1)); return s.head_e(h).squeeze(-1),s.head_d(h).squeeze(-1)

class SPMVAE(nn.Module):
    def __init__(s,c):
        super().__init__(); s.hw_mlp=HW_MLP(c); s.cond_gnn=CondGNN(c)
        s.encoder=SPMEncoder(c); s.decoder=SPMDecoder(c); s.predictor=Predictor(c)
        
    def forward(s,batch,tau=1.,training=True):
        h_hw=s.hw_mlp(batch["x_hw"]); H,hs=s.cond_gnn(batch["X"],batch["A"],batch.get("layer_mask"))
        Z,mu,lv=s.encoder(batch["T"],batch["D"],batch["P"],batch["pos_i"],batch.get("layer_mask"),batch.get("core_mask"),sample=training)
        rT,al,lD,lP,Ps=s.decoder(Z,H,h_hw,batch["pos_i"],batch.get("layer_mask"),tau=tau,training=training)
        eh,dh=s.predictor(Z,hs,h_hw)
        return {"mu":mu,"logvar":lv,"Z":Z,"raw_T":rT,"alpha":al,"logits_D":lD,"logits_P":lP,"P_soft":Ps,"e_hat":eh,"d_hat":dh}

# ── Loss ───────────────────────────────────────────────────────────────────
class SPMLoss(nn.Module):
    def __init__(s,total_epochs,kld_warmup_frac=.1,kld_max=.5,
                 lambda_T=1.,lambda_D=1.,lambda_P=3.,lambda_pred=1.,pred_warmup_epochs=20):
        super().__init__(); s.total_epochs=total_epochs
        s.kld_warmup_epochs=max(int(total_epochs*kld_warmup_frac),1); s.kld_max=kld_max
        s.lT=lambda_T;s.lD=lambda_D;s.lP=lambda_P;s.lPred=lambda_pred;s.pred_warmup_epochs=pred_warmup_epochs
    def beta(s,ep): return min(ep/s.kld_warmup_epochs,1.)*s.kld_max
    def forward(s,out,tgt,epoch,layer_mask=None,core_mask=None,d_free_mask=None):
        B,NL,_=out["raw_T"].shape; _,NC,_=out["logits_P"].shape
        
        # L_T: MSE
        L_T=s._mm((out["raw_T"]-tgt["T_norm"]).pow(2).mean(-1),layer_mask)
        
        # L_D: MSE (Probabilities vs One-Hot)
        Dc=(tgt["D_raw_int"]+2).long()
        D_probs = F.softmax(out["logits_D"], dim=-1) # [B, NL, 3, 6]
        D_onehot = F.one_hot(Dc, num_classes=6).float()
        mse_D = (D_probs - D_onehot).pow(2).mean(-1) # [B, NL, 3]
        
        mD=d_free_mask if d_free_mask is not None else torch.ones_like(mse_D,dtype=torch.bool)
        if layer_mask is not None: mD=mD&layer_mask.unsqueeze(-1)
        L_D=(mse_D*mD.float()).sum()/mD.float().sum().clamp(1)
        
        # L_P: MSE (Probabilities vs One-Hot)
        P_probs = F.softmax(out["logits_P"], dim=-1) # [B, NC, NL]
        P_onehot = F.one_hot(tgt["layerno_gt"].long(), num_classes=NL).float()
        mse_P = (P_probs - P_onehot).pow(2).mean(-1) # [B, NC]
        L_P=s._mm(mse_P,core_mask)
        
        # L_pred & L_KLD
        L_pred=(out["e_hat"]-tgt["e_norm"]).pow(2).mean()+(out["d_hat"]-tgt["d_norm"]).pow(2).mean()
        mu,lv=out["mu"],out["logvar"]; L_KLD=(-.5*(1+lv-mu.pow(2)-lv.exp())).mean()
        
        b=s.beta(epoch); pw=min(epoch/max(s.pred_warmup_epochs,1),1.)*s.lPred
        total=s.lT*L_T+s.lD*L_D+s.lP*L_P+pw*L_pred+b*L_KLD
        
        return {"total":total,"L_T":L_T.item(),"L_D":L_D.item(),"L_P":L_P.item(),
                "L_pred":L_pred.item(),"L_KLD":L_KLD.item(),"beta":b,"pred_w":pw}
    @staticmethod
    def _mm(x,mask):
        if mask is None: return x.mean()
        return (x*mask.float()).sum()/mask.float().sum().clamp(1)

# ── Normaliser ─────────────────────────────────────────────────────────────
class Normaliser:
    C_MAX=4096;SPATIAL_MAX=224;MAC_MAX=5e10;BYTES_MAX=1e9
    XHW_LOG_IDX={2:512,3:1024,7:64,8:128}; XHW_LIN_MAX={0:8,1:4,4:1024,5:64,6:16}
    def __init__(s): s.mu_e=0.;s.sigma_e=1.;s.mu_d=0.;s.sigma_d=1.
    def fit(s,e,d):
        le=np.log1p(np.array(e,np.float64));ld=np.log1p(np.array(d,np.float64))
        s.mu_e=float(le.mean());s.sigma_e=float(le.std()) or 1.;s.mu_d=float(ld.mean());s.sigma_d=float(ld.std()) or 1.
    def norm_X(s,X):
        X=X.copy().astype(np.float32)
        for i,mx in [(7,s.C_MAX),(8,s.SPATIAL_MAX),(9,s.SPATIAL_MAX),(10,s.C_MAX),(11,s.SPATIAL_MAX),(12,s.SPATIAL_MAX)]:
            X[:,i]=np.log1p(X[:,i])/np.log1p(mx)
        X[:,13]=(X[:,13]-1)/6;X[:,14]=(X[:,14]-1)/6;X[:,15]=(X[:,15]-1)/3
        X[:,16]=np.log1p(X[:,16])/np.log1p(s.MAC_MAX)
        for i in [17,18,19]: X[:,i]=np.log1p(X[:,i])/np.log1p(s.BYTES_MAX)
        return np.clip(X,0,1)
    def norm_xhw(s,xhw):
        out=np.zeros(9,np.float32)
        for i,v in enumerate(xhw): out[i]=math.log1p(v)/math.log1p(s.XHW_LOG_IDX[i]) if i in s.XHW_LOG_IDX else v/s.XHW_LIN_MAX[i]
        return out
    @staticmethod
    def norm_T(T,Co,Ho,Wo,bs):
        T=T.astype(np.float32);T[:,0]/=max(bs,1);T[:,1]/=np.maximum(Co,1);T[:,2]/=np.maximum(Ho,1);T[:,3]/=np.maximum(Wo,1)
        return np.clip(T,0,1)
    @staticmethod
    def norm_P(P,NL,siz):
        P=P.astype(np.float32);P[:,0]/=max(NL-1,1)
        for i in range(len(P)): P[i,1]=P[i,1]/max(int(siz[int(P[i,0])])-1,1)
        return np.clip(P,0,1)
    def norm_labels(s,e,d): return (math.log1p(e)-s.mu_e)/s.sigma_e,(math.log1p(d)-s.mu_d)/s.sigma_d

# ── Dataset ────────────────────────────────────────────────────────────────
MAX_NL=32;MAX_NC=64
def _strip(s): return s.strip().strip("[]")
def parse_P(s):
    r=[]
    for e in _strip(s).split(";"): 
        if not e: continue
        _,v=e.split("->");ln,pn=v.split(":");r.append([int(ln),int(pn)])
    return np.array(r,np.int32)
def parse_T(s):
    r=[]
    for e in _strip(s).split(";"):
        if not e: continue
        _,v=e.split("->");b,c,h,w=v.split(":");r.append([int(b),int(c),int(h),int(w)])
    return np.array(r,np.int32)
def parse_D(s):
    r=[]
    for e in _strip(s).split(";"):
        if not e: continue
        _,v=e.split("->");r.append([int(x) for x in v.split(":")])
    return np.array(r,np.int32)
def parse_X(s):
    r=[]
    for e in _strip(s).split(";"):
        if not e: continue
        _,v=e.split("->");r.append([float(x) for x in v.split(":")])
    return np.array(r,np.float32)
def parse_A(s):
    r=[]
    for e in _strip(s).split(";"):
        if not e: continue
        a,b=e.split("->");r.append((int(a),int(b)))
    return r
def parse_xhw(s): return [float(v) for v in _strip(s).split(";")]
def build_d_free_mask(D,X):
    NL=D.shape[0];m=np.ones((NL,3),bool)
    for l in range(NL):
        if int(X[l,20])==0: m[l,1]=False
        if int(X[l,21])==0: m[l,0]=False
    return m

def build_packed_arrays(csv_paths,norm,max_NL=MAX_NL,max_NC=MAX_NC,verbose=True):
    Xs,As,xhws,Ts,Drs,Pns,lyns,dfs,eN,dN,NLs,NCs=[],[],[],[],[],[],[],[],[],[],[],[]
    sk=0
    for path in csv_paths:
        t0=time.time();n0=len(Xs)
        with open(path,newline="") as f:
            for row in csv.DictReader(f):
                try:
                    Pr=parse_P(row["P"]);Tr=parse_T(row["T"]);Dr=parse_D(row["D"])
                    Xr=parse_X(row["X"]);xr=parse_xhw(row["x_hw"])
                    NL,NC=Tr.shape[0],Pr.shape[0]
                    if NL>max_NL or NC>max_NC: sk+=1; continue
                    Co,Ho,Wo=Xr[:,10],Xr[:,11],Xr[:,12];bi=max(int(Tr[:,0].max()),1)
                    siz=np.bincount(Pr[:,0],minlength=NL).astype(np.int32)
                    Xn=norm.norm_X(Xr);Tn=Normaliser.norm_T(Tr,Co,Ho,Wo,bi)
                    Pn=Normaliser.norm_P(Pr,NL,siz);en,dn=norm.norm_labels(float(row["energy_pJ"]),float(row["latency_cycles"]))
                    df=build_d_free_mask(Dr,Xr)
                    Xp=np.zeros((max_NL,24),np.float16);Xp[:NL]=Xn
                    Ap=np.zeros((max_NL,max_NL),np.int8)
                    for s,d in parse_A(row["A"]):
                        if s<NL and d<NL: Ap[s,d]=1
                    Tp=np.zeros((max_NL,4),np.float16);Tp[:NL]=Tn
                    Dp=np.full((max_NL,3),-1,np.int8);Dp[:NL]=Dr
                    Pp=np.zeros((max_NC,2),np.float16);Pp[:NC]=Pn
                    lp=np.zeros((max_NC,),np.int8);lp[:NC]=Pr[:,0]
                    fp=np.zeros((max_NL,3),np.int8);fp[:NL]=df
                    xp=np.array(norm.norm_xhw(xr),np.float16)
                    Xs.append(Xp);As.append(Ap);xhws.append(xp);Ts.append(Tp);Drs.append(Dp)
                    Pns.append(Pp);lyns.append(lp);dfs.append(fp);eN.append(en);dN.append(dn)
                    NLs.append(NL);NCs.append(NC)
                except: sk+=1; continue
        if verbose: print(f"  {os.path.basename(path):<30} +{len(Xs)-n0:>9,} rows ({time.time()-t0:.1f}s)")
    if verbose: print(f"  Skipped: {sk:,}  Total: {len(Xs):,}")
    return dict(X=np.stack(Xs),A=np.stack(As),xhw=np.stack(xhws),T=np.stack(Ts),
                D_raw=np.stack(Drs),P=np.stack(Pns),layerno=np.stack(lyns),
                dfree=np.stack(dfs),e_norm=np.array(eN,np.float32),d_norm=np.array(dN,np.float32),
                N_L=np.array(NLs,np.int8),N_C=np.array(NCs,np.int8))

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
def cache_size_gb(d):
    if not os.path.exists(d): return 0.
    return sum(os.path.getsize(os.path.join(d,f)) for f in os.listdir(d) if f.endswith(".npy"))/1e9

class ArrayDataset(Dataset):
    def __init__(s,arrays,max_NL=None,max_NC=None):
        s.a=arrays;s.structured="_record" in arrays
        if s.structured:
            r=arrays["_record"];s.max_NL=max_NL or r.dtype["X"].shape[0];s.max_NC=max_NC or r.dtype["P"].shape[0];s.n=len(r)
        else: s.max_NL=max_NL or arrays["X"].shape[1];s.max_NC=max_NC or arrays["P"].shape[1];s.n=len(arrays["N_L"])
    def __len__(s): return s.n
    def __getitem__(s,idx):
        nc_s=lambda NC:max(int(math.isqrt(NC)),1)
        if s.structured:
            r=s.a["_record"][idx];NL,NC=int(r["N_L"]),int(r["N_C"]);ns=nc_s(NC)
            pos=np.zeros((s.max_NC,2),np.float32);ar=np.arange(NC);pos[:NC,0]=(ar%ns)/ns;pos[:NC,1]=(ar//ns)/ns
            return {"X":np.array(r["X"],np.float32),"A":np.array(r["A"],np.float32),
                    "x_hw":np.array(r["xhw"],np.float32),"T":np.array(r["T"],np.float32),
                    "D":((np.array(r["D_raw"],np.float32)+2)/5).clip(0,1),"D_raw_int":np.array(r["D_raw"],np.int64),
                    "P":np.array(r["P"],np.float32),"layerno_gt":np.array(r["layerno"],np.int64),
                    "pos_i":pos,"d_free":np.array(r["dfree"],bool),
                    "layer_mask":(np.arange(s.max_NL)<NL),"core_mask":(np.arange(s.max_NC)<NC),
                    "e_norm":np.float32(r["e_norm"]),"d_norm":np.float32(r["d_norm"])}
        a=s.a;NL,NC=int(a["N_L"][idx]),int(a["N_C"][idx]);ns=nc_s(NC)
        pos=np.zeros((s.max_NC,2),np.float32);ar=np.arange(NC);pos[:NC,0]=(ar%ns)/ns;pos[:NC,1]=(ar//ns)/ns
        return {"X":a["X"][idx].astype(np.float32),"A":a["A"][idx].astype(np.float32),
                "x_hw":a["xhw"][idx].astype(np.float32),"T":a["T"][idx].astype(np.float32),
                "D":((a["D_raw"][idx].astype(np.float32)+2)/5).clip(0,1),"D_raw_int":a["D_raw"][idx].astype(np.int64),
                "P":a["P"][idx].astype(np.float32),"layerno_gt":a["layerno"][idx].astype(np.int64),
                "pos_i":pos,"d_free":a["dfree"][idx].astype(bool),
                "layer_mask":(np.arange(s.max_NL)<NL),"core_mask":(np.arange(s.max_NC)<NC),
                "e_norm":np.float32(a["e_norm"][idx]),"d_norm":np.float32(a["d_norm"][idx])}

def array_collate_fn(batch):
    out={}
    for k in batch[0]:
        arr=np.stack([s[k] for s in batch])
        out[k]=torch.as_tensor(arr,dtype=torch.bool if arr.dtype==np.bool_ else torch.long if arr.dtype==np.int64 else torch.float32)
    return out
def build_sampler(nl_array,nl_weight_ratio=4.,epoch_size=200_000):
    w=np.where(nl_array>=2,nl_weight_ratio,1.).astype(np.float64)
    return WeightedRandomSampler(w,num_samples=epoch_size,replacement=True)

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
    model.train(training);totals={"total":0,"L_T":0,"L_D":0,"L_P":0,"L_pred":0,"L_KLD":0}
    n=0;nb=len(loader);ms={int(nb*f) for f in (.25,.5,.75)};ms.add(nb-1);t0=time.time()
    tag="train" if training else "val";ctx=torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for bi,b in enumerate(loader):
            b={k:v.to(device,non_blocking=True) for k,v in b.items()}
            inp={k:b[k] for k in ("X","A","x_hw","T","D","P","pos_i","layer_mask","core_mask")}
            tgt={"T_norm":b["T"],"D_raw_int":b["D_raw_int"],"layerno_gt":b["layerno_gt"],"e_norm":b["e_norm"],"d_norm":b["d_norm"]}
            out=model(inp,tau=tau,training=training)
            L=loss_fn(out,tgt,epoch,b["layer_mask"],b["core_mask"],b["d_free"])
            if training:
                optimiser.zero_grad();L["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimiser.step()
            totals["total"]+=L["total"].item()
            for k in ("L_T","L_D","L_P","L_pred","L_KLD"): totals[k]+=L[k]
            n+=1
            if bi in ms:
                el=time.time()-t0;eta=el/(bi+1)*(nb-bi-1);a={k:v/n for k,v in totals.items()}
                print(f"  [{tag}] {100*(bi+1)/nb:3.0f}%  {bi+1}/{nb}  T={a['L_T']:.4f} D={a['L_D']:.4f} P={a['L_P']:.4f} pred={a['L_pred']:.4f} kld={a['L_KLD']:.3f}  total={a['total']:.4f}  {_fmt(el)}<{_fmt(eta)}",flush=True)
    return {k:v/max(n,1) for k,v in totals.items()}

def train(model,train_loader,val_loader,*,total_epochs=400,lr=1e-3,weight_decay=1e-5,
          patience=30,tau_start=1.,tau_end=.1,checkpoint_dir="training_checkpoints_v3",
          log_dir="runs/spm_vae_v3",verbose=True,device="cpu",resume_from=None):
    cd=Path(checkpoint_dir);cd.mkdir(parents=True,exist_ok=True)
    writer=SummaryWriter(log_dir=log_dir);stopper=EarlyStopper(patience=patience)
    loss_fn=SPMLoss(total_epochs=total_epochs)
    opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=weight_decay)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=.5,patience=10,min_lr=1e-6)
    model.to(device);best_val=float("inf");history=[];se=1
    if resume_from and os.path.exists(resume_from):
        if verbose: print(f"Resuming from {resume_from}")
        ck=torch.load(resume_from,map_location=device,weights_only=False)
        if ck.get("config")!=CONFIG: print("  [WARNING] CONFIG mismatch")
        model.load_state_dict(ck["model_state"]);opt.load_state_dict(ck["optim_state"])
        if "scheduler_state" in ck: sched.load_state_dict(ck["scheduler_state"])
        se=ck["epoch"]+1;hp=cd/"history.json"
        if hp.exists():
            with open(hp) as f: history=json.load(f)
        if history:
            bi=min(range(len(history)),key=lambda i:history[i]["val"]["total"])
            best_val=history[bi]["val"]["total"];stopper.best=best_val;stopper.counter=(len(history)-1)-bi
        else: best_val=ck.get("val_loss",float("inf"));stopper.best=best_val
        if verbose: print(f"  start={se} best_val={best_val:.4f} counter={stopper.counter}/{patience}")
        if se>total_epochs: writer.close();return history
    elif resume_from and verbose: print(f"  {resume_from} not found — fresh.")
    for epoch in range(se,total_epochs+1):
        frac=(epoch-1)/max(total_epochs-1,1);tau=tau_start+frac*(tau_end-tau_start)
        beta=loss_fn.beta(epoch);pw=min(epoch/max(loss_fn.pred_warmup_epochs,1),1.)*loss_fn.lPred
        lr_now=opt.param_groups[0]["lr"];t0=time.time()
        if verbose: print(f"\n{'='*80}\nEpoch {epoch}/{total_epochs}  tau={tau:.3f}  beta={beta:.5f}  pred_w={pw:.3f}  lr={lr_now:.2e}")
        tr=_run_epoch(model,train_loader,loss_fn,opt,epoch,device,True,tau)
        va=_run_epoch(model,val_loader,loss_fn,opt,epoch,device,False,tau)
        el=time.time()-t0
        for t,v in tr.items(): writer.add_scalar(f"train/{t}",v,epoch)
        for t,v in va.items(): writer.add_scalar(f"val/{t}",v,epoch)
        ib=va["total"]<best_val;flag=" *NEW BEST*" if ib else ""
        if verbose:
            print(f"\n  Epoch {epoch} ({_fmt(el)}){flag}\n  {'':>10} {'total':>8} {'L_T':>8} {'L_D':>8} {'L_P':>8} {'L_pred':>8} {'L_KLD':>8}")
            print(f"  {'train':>10} {tr['total']:>8.4f} {tr['L_T']:>8.4f} {tr['L_D']:>8.4f} {tr['L_P']:>8.4f} {tr['L_pred']:>8.4f} {tr['L_KLD']:>8.4f}")
            print(f"  {'val':>10} {va['total']:>8.4f} {va['L_T']:>8.4f} {va['L_D']:>8.4f} {va['L_P']:>8.4f} {va['L_pred']:>8.4f} {va['L_KLD']:>8.4f}")
        st={"epoch":epoch,"model_state":model.state_dict(),"optim_state":opt.state_dict(),"scheduler_state":sched.state_dict(),"val_loss":va["total"],"config":CONFIG}
        if ib: best_val=va["total"];torch.save(st,cd/"best.pth")
        torch.save(st,cd/"latest.pth");sched.step(va["total"])
        history.append({"epoch":epoch,"tau":tau,"beta":beta,"lr":lr_now,"train":tr,"val":va})
        with open(cd/"history.json","w") as f: json.dump(history,f,indent=2)
        if stopper.step(va["total"]): print(f"\nEarly stop at epoch {epoch}. Best val: {best_val:.4f}");break
    writer.close()
    if verbose: print(f"\nDone. Best val={best_val:.4f} -> {cd}/")
    return history

def save_plots(history,out_dir):
    os.makedirs(out_dir,exist_ok=True);epochs=[h["epoch"] for h in history]
    metrics=["total","L_T","L_D","L_P","L_pred","L_KLD"]
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,m in zip(axes.flat,metrics):
        ax.plot(epochs,[h["train"][m] for h in history],label="train")
        ax.plot(epochs,[h["val"][m] for h in history],label="val")
        ax.set_title(m);ax.set_xlabel("epoch");ax.legend();ax.grid(alpha=.3)
    plt.tight_layout();fig.savefig(os.path.join(out_dir,"all_losses.png"),dpi=120);plt.close(fig)
    for m in metrics:
        fig,ax=plt.subplots(figsize=(6,4))
        ax.plot(epochs,[h["train"][m] for h in history],label="train")
        ax.plot(epochs,[h["val"][m] for h in history],label="val")
        ax.set_title(m);ax.legend();ax.grid(alpha=.3);fig.savefig(os.path.join(out_dir,f"{m}.png"),dpi=120);plt.close(fig)
    print(f"Plots saved to {out_dir}/")

# ── Main ───────────────────────────────────────────────────────────────────
if __name__=='__main__':
    CACHE_ROOT=os.environ.get("SPM_CACHE_ROOT","spm_cache"); BATCH_SIZE=128; EPOCH_SIZE=200_000
    all_csvs=sorted(glob.glob("vae_segment_data/**/CONFIG_*.csv",recursive=True))
    if not all_csvs: raise FileNotFoundError("No CSVs")
    print(f"\nFound {len(all_csvs)} CSV files.")

    norm_stats_path=os.path.join(CACHE_ROOT,"norm_stats.json"); norm=Normaliser()
    if os.path.exists(norm_stats_path):
        with open(norm_stats_path) as f: st=json.load(f)
        norm.mu_e,norm.sigma_e=st["mu_e"],st["sigma_e"];norm.mu_d,norm.sigma_d=st["mu_d"],st["sigma_d"]
        print(f"Loaded normaliser from {norm_stats_path}")
    else:
        print("Fitting normaliser...");es,ls=[],[]
        for p in all_csvs:
            with open(p,newline="") as f:
                for r in csv.DictReader(f):
                    try: es.append(float(r["energy_pJ"]));ls.append(float(r["latency_cycles"]))
                    except: pass
        norm.fit(es,ls);os.makedirs(CACHE_ROOT,exist_ok=True)
        with open(norm_stats_path,"w") as f: json.dump({"mu_e":norm.mu_e,"sigma_e":norm.sigma_e,"mu_d":norm.mu_d,"sigma_d":norm.sigma_d},f,indent=2)
    print(f"  mu_e={norm.mu_e:.4f} sigma_e={norm.sigma_e:.4f} mu_d={norm.mu_d:.4f} sigma_d={norm.sigma_d:.4f}")

    SPLIT_CACHE=os.path.join(CACHE_ROOT,"v3_balanced")
    marker=os.path.join(SPLIT_CACHE,"train","N_L.npy")
    
    # Target capped at 20,000 for the MSE experiment
    TARGET_TOTAL = 20_000
    MAX_FRAC_NL1 = 0.30

    if os.path.exists(marker):
        print("\nLoading cached balanced v3 splits...")
        datasets={}
        for sp in ["train","val","test"]:
            sd=os.path.join(SPLIT_CACHE,sp);datasets[sp]=ArrayDataset(load_cache(sd,mmap=True))
            print(f"  [{sp}] {len(datasets[sp]):,} samples")
    else:
        print("\nBuilding N_L-balanced subset from EXISTING per-file caches "
              "(spm_cache/train,val,test/), which together already cover all "
              f"{len(all_csvs)} source CSVs via the original file-level split.")
        print("(Skipping raw-CSV reparsing -- the original file-level cache was")
        print(" already built correctly via build_cache.py's column reconstruction.)")

        buckets = {}
        existing_splits = ["train", "val", "test"]
        for sp in existing_splits:
            sd = os.path.join(CACHE_ROOT, sp)
            nl_path = os.path.join(sd, "N_L.npy")
            if not os.path.exists(nl_path):
                print(f"  [WARNING] {nl_path} not found, skipping split '{sp}'")
                continue
            nl_arr = np.load(nl_path)
            print(f"  [{sp}] {len(nl_arr):,} rows indexed")
            for nl_val in np.unique(nl_arr):
                idxs = np.where(nl_arr == nl_val)[0]
                buckets.setdefault(int(nl_val), []).append((sp, idxs))

        nl_values = sorted(buckets.keys())
        print(f"  N_L values present: {nl_values}")

        rng = np.random.default_rng(42)
        n_nl1_target = int(TARGET_TOTAL * MAX_FRAC_NL1)
        nl_ge2_values = [v for v in nl_values if v >= 2]
        remaining = TARGET_TOTAL - n_nl1_target
        per_bucket_target = remaining // max(len(nl_ge2_values), 1)

        selected = []
        achieved_counts = {}
        for nl_val in nl_values:
            target = n_nl1_target if nl_val == 1 else per_bucket_target
            parts = buckets[nl_val]
            avail = sum(len(idxs) for _, idxs in parts)
            take = min(target, avail)
            achieved_counts[nl_val] = take

            taken = 0
            for sp, idxs in parts:
                if taken >= take: break
                frac = len(idxs) / avail
                n_here = min(len(idxs), max(1, int(round(take * frac))))
                n_here = min(n_here, take - taken)
                chosen = rng.choice(idxs, size=n_here, replace=False)
                selected.extend((sp, int(i)) for i in chosen)
                taken += n_here

        shortfall = TARGET_TOTAL - len(selected)
        if shortfall > 0 and 1 in buckets:
            sp1_parts = buckets[1]
            already_n1 = achieved_counts.get(1, 0)
            extra_avail = sum(len(idxs) for _, idxs in sp1_parts) - already_n1
            extra_take = min(shortfall, max(extra_avail, 0))
            taken = 0
            for sp, idxs in sp1_parts:
                if taken >= extra_take: break
                remaining_idxs = idxs
                n_here = min(len(remaining_idxs), extra_take - taken)
                chosen = rng.choice(remaining_idxs, size=n_here, replace=False)
                selected.extend((sp, int(i)) for i in chosen)
                taken += n_here

        print(f"\n  Curated pool size: {len(selected):,} (target {TARGET_TOTAL:,})")
        print(f"  Per-N_L achieved counts (pre-shortfall-topup):")
        for nl_val in nl_values:
            print(f"    N_L={nl_val:3d}: {achieved_counts[nl_val]:>8,}")

        by_split = {}
        for sp, idx in selected:
            by_split.setdefault(sp, []).append(idx)

        field_keys = None
        pooled_parts = []
        for sp, idxs in by_split.items():
            idxs_sorted = np.sort(np.array(idxs, dtype=np.int64))
            sd = os.path.join(CACHE_ROOT, sp)
            arrays = load_cache(sd, mmap=True)
            if "_record" in arrays:
                rec = arrays["_record"]
                pooled_parts.append(np.array(rec[idxs_sorted]))
            else:
                if field_keys is None:
                    field_keys = list(arrays.keys())
                part = {k: np.array(arrays[k][idxs_sorted]) for k in field_keys}
                pooled_parts.append(part)
            print(f"  Pulled {len(idxs_sorted):,} rows from [{sp}]")

        if isinstance(pooled_parts[0], dict):
            keys = pooled_parts[0].keys()
            pooled = {k: np.concatenate([p[k] for p in pooled_parts], axis=0) for k in keys}
        else:
            pooled_record = np.concatenate(pooled_parts, axis=0)
            pooled = {"_record": pooled_record}

        total = len(pooled["_record"]) if "_record" in pooled else len(pooled["N_L"])
        print(f"\n  Pooled curated dataset: {total:,} rows")

        print("Shuffling and splitting 80/10/10...")
        idx = rng.permutation(total)
        ntr = int(.8*total); nva = int(.1*total)
        sp_idx = {"train": idx[:ntr], "val": idx[ntr:ntr+nva], "test": idx[ntr+nva:]}

        datasets = {}
        for sp, si in sp_idx.items():
            sd = os.path.join(SPLIT_CACHE, sp)
            if "_record" in pooled:
                sa = {"_record": pooled["_record"][si]}
            else:
                sa = {k: v[si] for k, v in pooled.items()}
            save_cache(sa, sd)
            datasets[sp] = ArrayDataset(sa)
            print(f"  [{sp}] {len(si):,} ({cache_size_gb(sd):.2f} GB)")
        del pooled

    train_ds,val_ds=datasets["train"],datasets["val"]
    nl_path=os.path.join(SPLIT_CACHE,"train","N_L.npy")
    nl=np.load(nl_path).astype(np.int32) if os.path.exists(nl_path) else np.ones(len(train_ds),np.int32)

    train_loader=DataLoader(train_ds,batch_size=BATCH_SIZE,shuffle=True,collate_fn=array_collate_fn,num_workers=8,pin_memory=True,persistent_workers=True)
    val_loader=DataLoader(val_ds,batch_size=BATCH_SIZE,shuffle=False,collate_fn=array_collate_fn,num_workers=4,pin_memory=True,persistent_workers=True)

    vals,counts=np.unique(nl,return_counts=True)
    print(f"\nDataLoaders (BS={BATCH_SIZE})")
    print(f"  train: {len(train_loader)} batches/epoch ({len(train_ds):,} samples, full shuffle)")
    print(f"  val:   {len(val_loader)} batches")
    print(f"  N_L distribution in curated train set:")
    for v,c in zip(vals,counts):
        print(f"    N_L={v:3d}: {c:>8,} ({100*c/len(nl):.1f}%)")

    model=SPMVAE(CONFIG); np_=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nParams: {np_:,}  Device: {device}")
    print(f"Loss: λ_T=1 λ_D=1 λ_P=3 λ_pred=1(warmup 20ep) kld_max=0.5")
    print(f"L_T: sigmoid per-dim (FIXED)")
    print(f"L_D/L_P: MSE (Experimental configuration)")

    CKPT="training_checkpoints_v3";latest=os.path.join(CKPT,"latest.pth")
    resume=latest if os.path.exists(latest) else None
    if resume: print(f"\nResuming from {latest}\n  (delete {CKPT}/ for fresh)")
    else: print(f"\nFresh start.")
    print(f"\nTraining...\n")
    history=train(model,train_loader,val_loader,total_epochs=400,lr=1e-3,weight_decay=1e-5,
                  patience=30,tau_start=1.,tau_end=.1,checkpoint_dir=CKPT,log_dir="runs/spm_vae_v3",
                  verbose=True,device=str(device),resume_from=resume)
    if history:
        save_plots(history,f"{CKPT}/plots")
        best=min(history,key=lambda r:r["val"]["total"])
        print(f"\nBest epoch: {best['epoch']}")
        for k in ("total","L_T","L_D","L_P","L_pred","L_KLD"): print(f"  val {k:>6}: {best['val'][k]:.4f}")