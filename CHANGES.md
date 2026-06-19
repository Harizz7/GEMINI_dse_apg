# SPM Model — Required Changes

Verified against C++ simulator source in `src/`. Each item traces directly to
code evidence. No assumptions.

---

## 1. D semantics are wrong (Critical)

**Source:** `src/schnode.cpp` lines 70–72, `src/spatial_mapping/light_placement.cpp`
`change_DRAM()`, `src/noc.cpp` `unicast_dram()` / `unicast_to_dram()` /
`multicast_dram()`.

**What D actually means:**

| Raw value | Meaning | Free to predict? |
|-----------|---------|-----------------|
| `-1` | Fixed — slot is structurally determined. Ifmap comes from predecessor output, weight is reused, or ofmap stays on-chip. SA (`change_DRAM`) explicitly skips slots where `layer_DRAM == -1`. | **No — never predict** |
| `-2` | Interleave — tensor is split evenly across all DRAM chips. `noc.cpp` handles this as a loop over all `DRAM_num` chips, each receiving `size / DRAM_num`. | **Yes — predict as binary flag** |
| `0,1,2,3` | Specific DRAM chip ID to route this tensor to/from. `noc.cpp` routes via that chip's `dram_list[dram_id]` positions. | **Yes — predict which DRAM** |

**What is wrong in the current model:**

- The loss uses 6-class CE over `{-2,-1,0,1,2,3}`. `-1` is never a valid
  prediction target — it is a mask. Including it as a class is structurally
  wrong.
- The normalization `(D_raw + 2) / 5` maps `-1` to 0.2 and treats it as a
  continuous value, which is meaningless.

**Required fix:**

Replace the 6-class CE head with a **5-class head**:
`{interleave(-2), DRAM0, DRAM1, DRAM2, DRAM3}` applied only on free slots.

Alternatively, split into:
- A **binary interleave flag** per slot: is this tensor interleaved?
- A **4-class DRAM ID** per slot (only when not interleaved): which DRAM?

The dfree mask (see item 2) must gate all D prediction — `-1` slots are never
targets.

---

## 2. D dfree mask is incomplete (High)

**Source:** `build_cache.py` `build_d_free_mask()`, `src/schnode.cpp` lines 70–72.

**What schnode.cpp sets:**

```cpp
place.layer_DRAM[layer_id][0] = layerT.get_external_C() == 0 ? -1 : -2;  // ifmap
place.layer_DRAM[layer_id][1] = layerT.hasWgtPrevs()          ? -1 : -2;  // weight
place.layer_DRAM[layer_id][2] = lnp->get_to_dram()            ? -2 : -1;  // ofmap
```

A slot is free if and only if its initial value is **not** `-1` — meaning the
SA is allowed to mutate it.

**What `build_d_free_mask` currently does:**

```python
mask[:, 1] = has_weights.astype(bool)    # weight free iff layer has weights
mask[:, 0] = external_ifmap.astype(bool) # ifmap free iff external ifmap
mask[:, 2] = True                        # ofmap ALWAYS marked free — WRONG
```

`ofmap` is `-1` (fixed, on-chip) when `!get_to_dram()`. The current mask
always marks it free, causing the model to predict DRAM routing for ofmaps that
are never sent to DRAM.

**Required fix:**

Replace the inferred mask with a **direct check on the raw data**:

```python
dfree = (D_raw != -1)   # shape [N_L, 3]
```

This is exact, requires no inference from layer structure, and handles all
three columns correctly.

---

## 3. D class imbalance from fixed slots polluting loss (Medium)

**Source:** spread stats from `inspect_dataset.py` on 200k training samples.

`D[ifmap_src]` is `-1` (fixed) in 93% of slots. The model learns to always
predict class `-1` for ifmap and achieves low loss without learning anything.

This is resolved automatically by fixing item 2 (dfree mask) — once `-1` slots
are excluded, the model only sees slots with genuine DRAM routing decisions.

---

## 4. P loss is trivially zero for 50% of data (High)

**Source:** balanced subset NL distribution — 100,014 / 200,000 samples have
`NL=1`.

For `NL=1`, all cores are assigned to layer 0 by definition. CE loss is 0
for every core in every `NL=1` sample. The model gets free credit without
learning any core assignment. The P head never sees a hard example half the
time.

**Required fix:**

Exclude `NL=1` samples from the P loss entirely, or **rebuild the balanced
subset with `nl1_cap_frac=0`** so NL=1 samples are not included at all in P
training. NL=1 samples are still useful for T and D training but should not
count toward L_P.

In the loss function:

```python
# Only compute P loss on multi-layer samples
nl_per_sample = layer_mask.sum(1)  # [B]
p_valid_mask = core_mask & (nl_per_sample > 1).unsqueeze(1)
L_P = masked_mean(ce_P, p_valid_mask)
```

---

## 5. P class imbalance — 65% of layerno_norm in [0, 0.10) bucket (High)

**Source:** `inspect_dataset.py` spread stats.

Even after excluding NL=1, the normalized layerno fed to the PEncoder is
dominated by low values because early layers (layer 0, 1) claim more cores on
average. The P decoder learns to predict layer 0 for everything.

**Required fix:**

Use **per-sample weighted CE** on the P head: weight each core's loss by the
inverse frequency of its assigned layer within that sample.

```python
# For each sample, compute per-layer weights = NC / (NL * count_for_layer)
```

This is computed per-sample at loss time, not globally, because layer
assignments differ across samples.

---

## 6. NoC hop cost IS affected by core spatial placement (Verified)

**Source:** `src/noc.cpp` `unicastCalc()` line 293:

```cpp
return static_cast<hop_t>(abs(src.x - dst.x) + abs(src.y - dst.y)) * size;
```

`betweenLayout()` computes the cost of sending output tiles from producing
cores to consuming cores using Manhattan distance on the 2D grid. The
`fromEntry.tile` and `toEntry.tiles` are physical grid positions `(x, y)`.

`partno` determines **which output tile** a core is responsible for
(decoded as `w = partno % W`, `h = (partno/W) % H`, etc. in
`layerengine.cpp` lines 709–715). The tile a core produces must be sent to
whichever core in the next layer needs that tile. If cores with adjacent
`partno` values are placed adjacently on the grid, the inter-layer transfer
hops are minimized.

**Current model gap:** `pos_i` in the model is a synthetic 2D position
`(core_id % sqrt(NC) / sqrt(NC), core_id // sqrt(NC) / sqrt(NC))` — it
assumes cores are laid out in a square grid by ID order. This is a
**reasonable approximation** of physical layout but does not encode
`partno`. The model currently has no way to predict whether spatially adjacent
cores hold adjacent partition tiles.

**This is a future improvement, not a current blocker.** Fixing T, D, and P
layer assignment first is prerequisite.

---

## 7. Variable-length sequences — zero padding waste (Low / Future)

T is `[NL, 4]` and D is `[NL, 3]`, padded to `[32, 4]` and `[32, 3]`. For
samples with NL=2 or NL=3 (which are common), 90%+ of the matrix is padding
zeros with a mask.

**Option (recommended):** Flatten valid rows across a batch before the T/D
MLP heads and scatter results back. No padding, no masked loss, no wasted
computation. The GNN upstream still needs padding since it processes the full
graph, but the decoder heads don't.

This is not a correctness bug — it is a compute efficiency improvement.
Address after the D and P correctness fixes are in.

---

## Summary table

| # | Component | File(s) to change | Severity |
|---|-----------|-------------------|----------|
| 1 | D head — 6-class → 5-class + interleave flag | `train_spm_v7.py` | Critical |
| 2 | dfree mask — use `D_raw != -1` directly | `build_cache.py`, rebuild cache | High |
| 3 | D imbalance | Resolved by fix 2 | — |
| 4 | P loss — exclude NL=1 from L_P | `train_spm_v7.py` loss | High |
| 5 | P imbalance — per-sample weighted CE | `train_spm_v7.py` loss | High |
| 6 | NoC/partno spatial encoding | Future work | Low |
| 7 | Zero padding elimination | Future work | Low |

**Order of implementation:** Fix 2 first (rebuild cache), then fix 1 (D head
in model), then fixes 4+5 together (P loss). Items 6 and 7 are deferred.
