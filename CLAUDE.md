# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

GEMINI (HPCA 2024) is a C++ simulator for **design space exploration (DSE) of chiplet-based DNN accelerators**. Given a hardware configuration and a DNN model, it uses simulated annealing to find the optimal inter-layer scheduling and spatial mapping that minimizes energy × latency (or another cost function), then outputs cost/area/energy breakdowns for that configuration. The DSE shell scripts sweep thousands of configurations in parallel.

## Build

```bash
make           # debug build (default)
make release   # optimized (-O2)
make debug     # with -DDEBUG
make perf      # profiling build (-O2 -pg)
make clean
```

The binary is `./build/stschedule`.

## Running a single experiment

The binary reads all parameters from **stdin** and optionally takes an output file as `argv[1]`:

```bash
echo "<tech> <mm> <nn> <xx> <yy> <ss> <bb> <rr> <ff> <xcut> <ycut> <pkg> <IO> <NoP_bw> <DDR> <DRAM_bw> <NoC_bw> <mac_dim> <ul3> 0" \
  | ./build/stschedule [output_file]
```

The trailing `0` is an unused placeholder. `run_gemini.sh` is a pre-configured example with documented parameters. Edit its `CONFIGURATION` section and run `./run_gemini.sh`.

### Key input parameters

| Param | Meaning | Options |
|---|---|---|
| `tech` | Process node (nm) | `7`, `12` |
| `mm` | Core microarch | `0`=PolarCore, `1`=Eyeriss |
| `nn` | Network index | 0–65 (see `main.cpp` switch) |
| `xx`, `yy` | Core grid dimensions | integers |
| `ss` | Stride | typically `xx/2` |
| `bb` | Batch size | power of 2 |
| `rr` | SA rounds | e.g. 50–200 |
| `ff` | Cost function | `1`=E×T, `0`=T only, `-1`=E only |
| `xcut`, `ycut` | Chiplet partition | must divide `xx`, `yy` |
| `pkg` | Package type | `OS`, `FO`, `SI` |
| `IO` | D2D interface | `XSR`, `USR`, `UCIe` |
| `NoP_bw` | Network-on-Package bandwidth (GB/s) | integer |
| `DDR` | DDR memory type | e.g. `4` (DDR4) |
| `DRAM_bw` | DRAM bandwidth (GB/s) | integer |
| `NoC_bw` | On-chip NoC bandwidth (GB/s) | integer |
| `mac_dim` | MAC array dimension | `512`, `1024`, `2048`, `4096`, `8192` |
| `ul3` | Shared buffer per core (KB) | integer |

## Running a DSE sweep

```bash
./72tops_dse13.sh [output_dir]    # 72 TOPS, network 13 (resnext50)
./72tops_dse16.sh [output_dir]    # 72 TOPS, network 16 (GPT2 prefill)
./512tops_dse16.sh [output_dir]   # 512 TOPS, network 16
# etc.
```

DSE scripts spawn up to 75 parallel `stschedule` processes and write results under a timestamped directory in `dse_log/`. At completion they call `summary.sh` to collect results and `pyscripts/best_arch.py` to identify the best configuration.

### Post-processing

```bash
./summary.sh <dse_output_dir> [max_depth]  # collect result.log → result.csv + result.xlsx
python3 pyscripts/best_arch.py result.csv [best_arch.txt]
python3 pyscripts/log2csv.py result.log result.csv
python3 pyscripts/csv2xlsx.py result.csv result.xlsx
```

Python dependencies: `pip install -r requirements.txt` (pandas, openpyxl).

## Output format

`FORMAT_OUTPUT` is `true` (set in `include/debug.h`). Results append to the output file in a fixed-width space-delimited format with these columns (in order): all input parameters, `cost_overall`, energy, cycle count, EDP, cost, search index, energy breakdown (ubuf/buf/bus/mac/NoC/NoP/DRAM), area breakdown (compute die, IO die, total, chip cost, package cost, system cost, SoC cost).

`OUTPUT_DETAIL` (also in `include/debug.h`, default `false`) enables verbose per-layer logging during search.

`summary.sh` adds the CSV header row that matches `pyscripts/log2csv.py` output.

## Architecture overview

### Core scheduling representation

The inter-layer schedule is encoded as an **LTree** (`LTreeNode`):
- **S-Cut** nodes (`NodeType::S`): spatial partitioning — child subtrees execute in parallel across different cores.
- **T-Cut** nodes (`NodeType::T`): temporal partitioning — child subtrees pipeline across time.
- **L** (leaf) nodes: single DNN layers mapped to a core group.

`SchNode` (and subclass `Cut`) evaluates the energy/latency cost of an LTree on a `Cluster`. `LNode` is the leaf counterpart for a single layer.

### Search (three-stage pipeline)

1. **`LP_search`** (`main.cpp`): DP-based linear search that generates the initial LTree seed passed to SA.
2. **`SAEngine`** (`main.cpp`): Simulated annealing over the LTree space using seven mutation operators (swap adjacent layers, add/remove grouping cuts, redistribute batch). Runs for `rr` rounds; switches to the best-found solution at 90% completion.
3. **`DP_search`** / **`Segment_scheme`** (`src/spatial_mapping/`): Inner loop called for every SA candidate — searches spatial mapping (tiling, dataflow, core allocation) for each schedule node via DP over layer segmentations. `Segment_scheme` exposes `flip`, `move`, `swap` mutations for its own SA sub-search.

**`StdLayerEngine`** / **`FastLayerEngine`** (`src/layerengine.cpp`): Map individual DNN layers to a core group, computing tiling and dataflow. `FastLayerEngine` is used for incremental re-evaluation during SA to avoid recomputing unchanged subtrees.

### Hardware model

- **`Cluster`** (`src/cluster.cpp`): `xlen × ylen` mesh of cores. `stride` controls spatial partitioning granularity.
- **`NoC`** / **`NoP`** (`src/noc.cpp`): On-chip mesh NoC and Network-on-Package (chiplet interconnect). Bandwidth, hop energy cost, and DRAM access cost are global statics set at startup.
- **`PolarCore`** / **`EyerissCore`** (`src/core.cpp`): Two core microarchitectures with L1 buffers (al1/wl1/ol1), L2 accumulation buffer (ol2), and shared L3 (ul3).
- **`cost.cpp`** (`src/cost.cpp`): Chiplet packaging cost model (silicon cost, yield, packaging overhead) for OS/FO/SI packages. Process-node parameters (wafer cost, defect density, bonding yield) are set via `spec.initialize()`.

### Networks

DNN model definitions live in `src/nns/`. Classic CNNs (VGG, ResNet variants, DenseNet, etc.) and LLM building blocks (GPT-2, BERT, Llama-2 7B/13B, Llama-3 3B/8B/70B, OPT-6.7B — both prefill and decode, at various sequence lengths).

### Adding a new network

Define the network in `src/nns/` following existing patterns, add it to `src/nns/nns.cpp`, declare it in `include/nns/nns.h`, and add a `case` in `main.cpp`'s `nn` switch.
