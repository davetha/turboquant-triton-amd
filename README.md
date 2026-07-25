# turboquant-triton-amd

> **TurboQuant KV-cache quantization in pure Triton** — platform-agnostic, **wave64-safe**, runs on AMD MI210 (gfx90a / CDNA2) where the CUDA/HIP TurboQuant kernels produce garbage.

## Why this exists

[Google's TurboQuant](https://arxiv.org/abs/2504.19874) (WHT rotation + Lloyd-Max scalar quantization) claims ~5.2× near-lossless KV compression. The llama.cpp HIP implementation compiles and runs at full GPU speed (~108 t/s) on the MI210 **but produces garbage output** — the kernels use `__shfl_sync` / `__ballot_sync` calls that assume 32-lane warps and break on the MI210's 64-lane wavefronts. It's a pervasive multi-kernel wave64 gap. See [`davetha/llama.cpp-mi210`](https://github.com/davetha/llama.cpp-mi210) for the (incomplete) wave64 patch attempt and root-cause analysis.

**The fix: re-implement the Walsh–Hadamard Transform (WHT) rotation as a GEMM.** Instead of butterfly shuffle/ballot operations inside wavefronts, we precompute the Hadamard matrix `H` and compute the rotation `y = x @ H` as a single rocBLAS matrix multiply. This is platform-agnostic by construction — there are no wave-level intrinsics to get wrong. The quantize/dequantize kernels are written in **Triton 3.7.1**, which handles the wave64 mapping automatically.

## Results

| Bits | Cosine similarity (GPU vs CPU reference) | Threshold | Verdict |
|------|------------------------------------------|-----------|---------|
| 3-bit | **0.9838** | 0.95 | ✅ PASS |
| 4-bit | **0.9955** | 0.99 | ✅ PASS |

The GPU (Triton on gfx90a) and CPU (PyTorch reference) results match to `max_diff < 0.01`.

## How to run

You need a ROCm container with **torch + triton**. On the `big` host we use the
`sglang-gfx90a:test` image (torch 2.11, triton 3.7.1):

```bash
# 1. Requirements
pip install torch triton

# 2. Run the test (picks up the first MI210 automatically)
python3 test_turboquant_triton.py
```

Expected output:

```
  3-bit Triton: Cosine = 0.983800  PASS
  4-bit Triton: Cosine = 0.995500  PASS

  Overall: ALL PASS
```

The script tests both 3-bit (8 centroids) and 4-bit (16 centroids) quantize →
dequantize round-trips at `head_dim=128`, comparing GPU Triton kernels against a
pure-PyTorch CPU reference implementation.

## Algorithm

See [`ALGORITHM.md`](ALGORITHM.md) for the math. In short:

1. **Lloyd-Max centroid solver** — solve the optimal scalar quantizer for `N(0, 1/d)` (the per-coordinate distribution after random rotation of a unit `d`-vector). Pure Python, no scipy.
2. **WHT rotation via GEMM** — precompute the normalized Hadamard matrix `H` (Sylvester construction, `1/sqrt(D)`), then `y = x @ H`. Orthonormal + symmetric ⇒ inverse = forward.
3. **Quantize** — normalize by L2 norm, rotate, binary-search the Lloyd-Max boundaries, pack indices.
4. **Dequantize** — unpack indices → gather centroids → scale by norm → `@ H` (inverse rotation).

No warp shuffle operations anywhere. The GEMM-based WHT avoids wave64 issues entirely.

## Requirements

```
torch
triton
```

No other dependencies (the Gaussian quadrature in the Lloyd-Max solver uses a
hand-rolled trapezoidal integrator, not scipy).

## Related

- **Hub repo:** [`davetha/mi210-llm-stack`](https://github.com/davetha/mi210-llm-stack) — full write-up of the wave64 TurboQuant failure and this Triton alternative.
- **llama.cpp fork:** [`davetha/llama.cpp-mi210`](https://github.com/davetha/llama.cpp-mi210) — the CUDA/HIP wave64 patch attempt (proves the corruption is in the shuffle/ballot path, not the WHT math).

## License

MIT.
