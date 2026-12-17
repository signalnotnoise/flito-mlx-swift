# 04 — Memory & Metal Performance

## Bounded Graph Evaluation & Cache Management

`Sources/FLiToRuntime/FLiToModel.swift#FLiToModel.generate` executes in bounded stages and releases temporary GPU allocations between heavy phases:

1. **Per-step ODE Materialization**: `Sources/FLiToRuntime/ODESolvers.swift#FLiToSampler.sampleIMF`, `Sources/FLiToRuntime/ODESolvers.swift#FLiToSampler.integrateEuler`, and `Sources/FLiToRuntime/ODESolvers.swift#FLiToSampler.integrateHeun` call `eval(x)` at the end of every solver step so multi-step trajectories (`4` or `50` steps) do not accumulate deep lazy graphs.
2. **Inter-Stage Cache Eviction**: After latent generation and sparse-structure voxel decoding complete, `FLiToModel.generate` invokes `Memory.clearCache()` before entering `GaussianDecoderXv` (`64` Gaussians per occupied `64^3` voxel).
3. **Checkpoint Loading Stream**: `FLiToModel.load` reads `.safetensors` weight dictionaries on `.cpu` first, updates each module strictly, and evaluates parameters cleanly.

## Vectorized Localized Voxel Attention

Naive per-cell slicing inside Metal loops creates thousands of small kernels and scalar-indexing sync points (`262k` voxel resolution with `0.25` / shifted `0.5` cells). `Sources/FLiToRuntime/GaussianDecoder.swift#VoxelPartition.buildPlan` eliminates per-cell Swift loops inside attention layers:

- Sorts points once per `(cellWidth, shiftRatio)` by `[b, k, j, i]` lexicographic cell keys (`ppoint.get_bijk_info` parity).
- Splits cells into chunks of up to `maxCellsPerChunk` (`30000`) and builds static `gatherIndices`, `unpadIndices`, and `Bool` `attentionMask` tensors.
- `Sources/FLiToRuntime/GaussianDecoder.swift#SPointSelfAttentionLayer.runLocalizedVoxel` packs all cells in one `.take` against a trailing zero row, runs batched `MLXFast.scaledDotProductAttention`, and unpacks in one `.take`.

## Precision & Metal Validation

- Generator weights can run in `.bfloat16`, `.float16`, or `.float32` via `Sources/FLiToRuntime/FLiToModel.swift#FLiToModel.castGenerator`, while `FLiToRMSNorm`, `Norm3d`, ODE integration, and camera Plucker geometry remain in `.float32`.
- Verify Metal command buffer / shader correctness locally using:
  ```bash
  MTL_DEBUG_LAYER=1 METAL_DEVICE_WRAPPER_TYPE=1 /path/to/FLiToCLI --synthetic-smoke
  ```

See [Engineering Standards](../engineering_standards.md) for invariants checked on every commit.
