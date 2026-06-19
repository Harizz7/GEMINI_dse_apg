#!/usr/bin/env python3
"""
convert_cache.py
Converts the existing per-field .npy cache (12 files/split) into a single
structured-dtype .npy per split (1 file/split). Each sample becomes ONE
contiguous record -> ONE read per __getitem__ instead of 12 scattered reads.

This does NOT re-parse the CSVs -- it just repacks the already-built
spm_cache/{train,val,test}/*.npy files. Should take well under a minute
even for 8.66M rows (pure array copies, chunked).

Usage: python convert_cache.py
"""
import numpy as np, os, time, glob

MAX_NL = 32
MAX_NC = 64

RECORD_DTYPE = np.dtype([
    ("X",       np.float16, (MAX_NL, 24)),
    ("A",       np.int8,    (MAX_NL, MAX_NL)),
    ("xhw",     np.float16, (9,)),
    ("T",       np.float16, (MAX_NL, 4)),
    ("D_raw",   np.int8,    (MAX_NL, 3)),
    ("P",       np.float16, (MAX_NC, 2)),
    ("layerno", np.int8,    (MAX_NC,)),
    ("dfree",   np.int8,    (MAX_NL, 3)),
    ("e_norm",  np.float32),
    ("d_norm",  np.float32),
    ("N_L",     np.int8),
    ("N_C",     np.int8),
])

FIELDS = ["X","A","xhw","T","D_raw","P","layerno","dfree","e_norm","d_norm","N_L","N_C"]


def convert_split(src_dir, chunk=200_000):
    field_paths = {f: os.path.join(src_dir, f"{f}.npy") for f in FIELDS}
    for f, p in field_paths.items():
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} not found -- is {src_dir} a built cache dir?")

    arrays = {f: np.load(p, mmap_mode="r") for f, p in field_paths.items()}
    n = len(arrays["N_L"])

    # Detect actual MAX_NL/MAX_NC from the existing cache (in case it differs)
    src_max_NL = arrays["X"].shape[1]
    src_max_NC = arrays["P"].shape[1]
    if src_max_NL != MAX_NL or src_max_NC != MAX_NC:
        raise ValueError(f"Cache has MAX_NL={src_max_NL}, MAX_NC={src_max_NC} "
                        f"but RECORD_DTYPE expects {MAX_NL},{MAX_NC}. "
                        f"Edit MAX_NL/MAX_NC at the top of this script to match.")

    dst_path = os.path.join(src_dir, "data.npy")
    out = np.lib.format.open_memmap(dst_path, mode="w+", dtype=RECORD_DTYPE, shape=(n,))

    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        for f in FIELDS:
            out[f][start:end] = arrays[f][start:end]
        print(f"    {end:,}/{n:,}", end="\r")
    out.flush()
    print()
    return n, dst_path


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        src_dir = os.path.join("spm_cache", split)
        if not os.path.isdir(src_dir):
            print(f"[{split}] {src_dir} not found, skipping")
            continue
        if os.path.exists(os.path.join(src_dir, "data.npy")):
            print(f"[{split}] data.npy already exists, skipping")
            continue

        print(f"[{split}] converting {src_dir} ...")
        t0 = time.time()
        n, dst = convert_split(src_dir)
        size_gb = os.path.getsize(dst) / 1e9
        print(f"[{split}] {n:,} rows -> {dst} ({size_gb:.2f} GB) "
              f"in {time.time()-t0:.1f}s")

    print("\nDone. Old per-field .npy files can be removed once verified:")
    print("  rm spm_cache/{train,val,test}/{X,A,xhw,T,D_raw,P,layerno,dfree,e_norm,d_norm,N_L,N_C}.npy")
