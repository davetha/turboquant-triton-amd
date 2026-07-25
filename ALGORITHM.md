# TurboQuant Algorithm — GEMM-based WHT on gfx90a

This documents the math behind the Triton implementation in
[`test_turboquant_triton.py`](test_turboquant_triton.py), and **why it avoids
the wave64 corruption** that plagues the CUDA/HIP TurboQuant kernels.

## The problem it solves

TurboQuant rotates each key/value vector by a Walsh–Hadamard Transform (WHT)
before scalar quantization. The rotation "spreads" outlier energy evenly across
coordinates, so a single scalar quantizer (Lloyd-Max) per coordinate achieves
near-lossless compression at 3–4 bits.

The original llama.cpp HIP implementation computes the WHT with **warp shuffle
butterfly operations** (`__shfl_sync`, `__ballot_sync`). On NVIDIA and RDNA GPUs
these run in 32-lane warps. On AMD **CDNA2 (gfx90a / MI210)** the wavefront is
**64 lanes**. The shuffle/ballot calls were never adapted:

- `__shfl_sync(mask, var, src)` without an explicit `width` parameter defaults
  to the full 64-lane wavefront → two 32-thread blocks sharing a wavefront
  contaminate each other.
- `__ballot_sync(...)` was truncated to `uint32_t`, silently dropping lanes
  32–63.

The result: TurboQuant runs at full GPU speed on the MI210 but produces
**garbage output**. Patching individual call sites improves it (garbage →
semi-coherent) but the pattern is pervasive across ~5 kernels, so a full port
is needed. See [`davetha/llama.cpp-mi210`](https://github.com/davetha/llama.cpp-mi210).

## The solution: WHT as a GEMM

The Walsh–Hadamard Transform is a linear operation: `y = x · H`. So instead of
butterfly shuffles, **precompute the Hadamard matrix `H` and do a matrix
multiply**. A GEMM is handled by rocBLAS / Triton at the block level — there are
no wave-level intrinsics for us to get wrong. The wave64 mapping is the
compiler's job, and it's already correct for GEMMs.

### Step 1 — Hadamard matrix (Sylvester construction)

For dimension `D` (a power of two, e.g. 128 for `head_dim=128`):

```
H_1 = [1]
H_{2k} = [ H_k   H_k ]
         [ H_k  -H_k ]
```

then normalize: `H = H_sylvester / sqrt(D)`.

Properties: `H` is **orthonormal** (`H^T H = I`) and **symmetric** (`H = H^T`).
Therefore `H^{-1} = H` — the **inverse rotation equals the forward rotation**.

### Step 2 — Lloyd-Max optimal scalar quantizer

After rotating a unit-norm `d`-dimensional vector by a random orthogonal matrix,
each coordinate is approximately `N(0, 1/d)` for `d ≥ 64`. The Lloyd-Max
quantizer finds the optimal reconstruction levels `c_0 < c_1 < … < c_{2^b−1}`
and decision boundaries `b_i = (c_i + c_{i+1})/2` that minimize mean-squared
error for that distribution.

The solver (pure Python, no scipy — uses a hand-rolled trapezoidal integrator
for the Gaussian CDF moments):

```
centroids ← evenly spaced init over [-3.5σ, 3.5σ]
repeat:
    boundaries ← midpoints of adjacent centroids
    centroids  ← conditional means ∫ x·pdf(x) dx / ∫ pdf(x) dx over each region
until converged
```

- **3-bit:** 8 centroids, threshold cosine 0.95.
- **4-bit:** 16 centroids, threshold cosine 0.99.

### Step 3 — Quantize (store path)

For each key/value vector `x` (a row):

```
d  = ||x||₂                    # L2 norm
x̂ = x / d                      # normalize to unit length
y  = x̂ @ H                     # rotate (GEMM)
idx = binary_search(boundaries, y)   # nearest centroid per coordinate
pack idx + store d (fp16)
```

3-bit: 8 indices packed into 3 bytes. 4-bit: 2 indices per byte.

### Step 4 — Dequantize (attention path)

```
unpack idx → y = centroids[idx]       # gather
x̂ = y @ H                             # inverse rotation (H is its own inverse)
x  = x̂ · d                            # restore norm
```

## Why this is correct on gfx90a

| Operation | CUDA/HIP TurboQuant | This Triton impl |
|-----------|--------------------|--------------------|
| WHT rotation | warp shuffle butterfly ❌ (wave64 bug) | `x @ H` GEMM ✅ |
| Centroid lookup | `__ballot_sync` (truncated) ❌ | scalar binary search ✅ |
| Index packing | `__shfl_sync` (width-less) ❌ | scalar bit ops ✅ |

The only wave-level operations in the original are in the WHT butterfly and the
packing. Both are replaced here with operations that have no wave-level
semantics. Triton compiles each kernel to wave64-native code automatically.

## Quality

Round-trip cosine similarity (quantize → dequantize, GPU Triton vs CPU PyTorch
reference), `head_dim = 128`:

| Bits | Compression vs fp16 | Cosine | Status |
|------|--------------------:|-------:|--------|
| 3 | ~5.3× | 0.9838 | PASS |
| 4 | ~4.0× | 0.9955 | PASS |
