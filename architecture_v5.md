# SPM Model v5 — Architecture Specification

## Prediction targets

| Head | Shape | Type | Meaning |
|---|---|---|---|
| T | [NL, 4] | float | Per-layer partition shape: (batch/BS, C_out/Co, H/Ho, W/Wo), normalized ∈ [0,1] |
| D | [NL, 3] | int ∈ {−2..3} | Per-layer DRAM routing for (ifmap, weights, ofmap); 6 discrete classes |
| P | [NC, NL] | logits | Per-core layer assignment; CE over NL classes |

---

## Shared backbone

### HW_MLP
```
x_hw [9] → Linear(9, 32) → ReLU → h_hw [32]
```

### CondGNN
```
(X [NL, 24], A [NL, NL]) → H_ctx [NL, 256]

Init:  Linear(24, 256) → ReLU
×4:    MaskedMHA(256, 4 heads) over DAG neighbors → cat → Linear(512, 256) → ReLU
Out:   H_ctx [NL, 256]
```
Attention mask follows A (predecessor aggregation); entry nodes self-attend.

### LayerPosEmb
```
H_ctx [NL, 256] → H_ctx + Embedding(pos)[NL, 256] → H_ctx_pos [NL, 256]
```
Learnable table: 32 entries × 256-d, indexed by layer schedule position (0…NL−1).  
**Purpose**: GNN message-passing can produce near-identical H_ctx across layers in a segment. The positional embedding guarantees each layer position has a unique component, which is necessary for both the P head (layer discrimination) and per-layer T/D predictions.

---

## Encoder

**Symmetry principle**: whatever the decoder predicts, the encoder must see the ground-truth version of. All three heads (T, D, P) are present on both sides with matching vocabulary.

| Pool | Ground-truth input | Mask | Dim |
|---|---|---|---|
| pool_T | T_norm [NL, 4] | layer_mask | 64 |
| pool_D | D_norm = (D_raw+2)/5 [NL, 3] | layer_mask | 64 |
| pool_P | cat(pos_i [NC,2], layerno_gt/NL [NC,1]) = [NC, 3] | core_mask | 64 |
| pool_H | H_ctx_pos [NL, 256] | layer_mask | 64 |

Each pool is a `ComponentAttentionPool`: `Linear(in,64)→ReLU` + learned attention score, masked softmax-weighted sum.

`pool_P` encodes per-core spatial position + normalized ground-truth assignment. This matches the decoder P head vocabulary (which also operates per-core using pos_i).

```
cat(pool_T, pool_D, pool_P, pool_H, h_hw) [288]
→ Linear(288, 256)
→ 2× ResMLPBlock(256)          # residual: Linear→LN→GELU→Linear→LN + skip
→ fc_mu(256, 128)  →  mu [128]
→ fc_logvar(256, 128) → logvar [128]  (clamped to [−10, 5])
→ Z = mu + ε·exp(0.5·logvar)  during stochastic phase
→ Z = mu                       during deterministic warmup
```

---

## Decoder

### T head — per-layer regression
```
inp_L = cat(H_ctx_pos[l], Z_broadcast, h_hw) [NL, 416]
→ Linear(416,256) → LN → GELU
→ Linear(256,128) → LN → GELU
→ Linear(128, 4)
→ sigmoid
→ raw_T [NL, 4]
```
Loss: MSE(raw_T, T_norm), masked by layer_mask.

### D head — per-layer classification
```
inp_L [NL, 416]   (same as T head)
→ Linear(416,256) → LN → GELU
→ Linear(256,128) → LN → GELU
→ Linear(128, 18) → reshape [NL, 3, 6]
→ logits_D [NL, 3, 6]
```
Loss: CE over 6 classes, masked by `d_free_mask & layer_mask`.

### P head — bilinear core-layer matching
```
# Core features
core_inp = cat(pos_i [NC,2], h_hw_broadcast [NC,32], Z_broadcast [NC,128]) [NC, 162]
→ Linear(162, 256) → ReLU → Linear(256, 64)
→ core_feat [NC, 64]

# Layer features
layer_inp = cat(H_ctx_pos [NL,256], raw_T.detach() [NL,4], Z_broadcast [NL,128]) [NL, 388]
→ Linear(388, 256) → ReLU → Linear(256, 64)
→ layer_feat [NL, 64]

# Bilinear matching
logits_P = einsum("bcd, bld → bcl", core_feat, layer_feat) / sqrt(64)   [NC, NL]
```
Padding layers masked to −inf before CE loss.  
Loss: CE over NL classes, masked by core_mask.

**Why Z in both sub-networks**: Z encodes the per-sample spatial assignment style. Two samples with identical layer features can have different P assignments (SA randomness); Z disambiguates them. Without Z, the head learns a confused average.

**Why raw_T.detach() in layer features**: T encodes the spatial allocation size per layer (how many cores each layer claims). Without it, H_ctx_pos only encodes computation characteristics, not how much of the grid each layer occupies. Detached so P's gradient does not flow back through the T head.

### Predictor — energy/latency
```
cat(Z.detach(), h_seg, h_hw) [128+256+32]
→ Linear→LN→GELU → Linear→LN→GELU → Linear→LN→GELU
→ [64]
→ head_e → e_hat [scalar]
→ head_d → d_hat [scalar]
```
h_seg = masked mean of H_ctx_pos over valid layers.  
Loss: MSE(e_hat, e_norm) + MSE(d_hat, d_norm), warmed up 0→1 over first 20 epochs.

---

## Loss

```
total = λ_T·L_T  +  λ_D·L_D  +  λ_P·L_P  +  pred_w·L_pred  +  β_kld·L_KLD_freebits
```

| Term | Weight | Notes |
|---|---|---|
| L_T | λ_T = 1.0 | MSE per valid layer |
| L_D | λ_D = 2.0 | CE over 6 classes, free slots only |
| L_P | λ_P = 2.0 | CE over NL classes, valid cores only |
| L_pred | pred_w 0→1 | MSE on log-zscore energy + latency |
| L_KLD_freebits | β_kld 0→1 | free-bits = 0.05/dim; clamp(KL_d − 0.05, min=0) |

---

## Training schedule (400 epochs)

| Phase | Epochs | Z sampling | β_kld |
|---|---|---|---|
| Det warmup | 1 – 100 | Z = mu (no noise) | 0 |
| KLD ramp | 101 – 140 | Z = mu + ε·σ | 0 → 1 |
| Full VAE | 141 – 400 | Z = mu + ε·σ | 1 |

**Why deterministic warmup**: during det warmup the encoder is a plain autoencoder. It learns to compress all three targets (T, D, P) into mu. The P head can then use clean, informative Z. Without this, T and D are satisfied through H_ctx_pos alone so Z stays near N(0,1) (prior), and the P head receives noise instead of signal.

Validation always uses Z = mu (deterministic) regardless of phase.

---

## Parameter count

| Module | Params |
|---|---|
| HW_MLP | ~0.3 K |
| CondGNN | ~1.6 M |
| LayerPosEmb | ~8 K |
| SPMEncoder | ~0.5 M |
| SPMDecoder (T+D+P) | ~0.4 M |
| Predictor | ~0.1 M |
| **Total** | **~2.6 M** |
