# Engineering Standards (`flito-mlx-swift`)

All code in `Sources/FLiToRuntime/` (`FLiToRuntime`), `Sources/FLiToCLI/` (`FLiToCLI`), and `Tests/FLiToRuntimeTests/` (`FLiToRuntimeTests`) follows these verified invariants:

## 1. Zero Scalar Tensor Indexing

Scalar subscripting (`tensor[0]`, `tensor[i, j]`) creates scalar graph nodes and device synchronization hazards in MLX Swift. All indexing in runtime modules uses range slices, `split(parts:axis:)`, `take(_:axis:)`, or `MLX.which(_:_:)`:

- DINOv2 token slicing: `Sources/FLiToRuntime/SpatialDINOv2.swift#SpatialDINOv2.callAsFunction`
- Conditional DiT dropout replacement: `Sources/FLiToRuntime/DiffusionTransformer.swift#ConditionEmbedder.callAsFunction`
- Vectorized localized voxel gather/unpad: `Sources/FLiToRuntime/GaussianDecoder.swift#VoxelPartition.buildPlan` and `Sources/FLiToRuntime/GaussianDecoder.swift#SPointSelfAttentionLayer.runLocalizedVoxel`

## 2. Numerical Precision Boundaries

Mixed precision is confined to the diffusion/flow transformer backbone (`Sources/FLiToRuntime/FLiToModel.swift#FLiToModel.castGenerator`):

- `Sources/FLiToRuntime/FLiToLayers.swift#FLiToRMSNorm` and `Sources/FLiToRuntime/FLiToLayers.swift#BlockNorm` compute squared means and `scale` multiplication in `.float32` so Float16 activations above 256 cannot overflow.
- `Sources/FLiToRuntime/SparseStructureDecoder.swift#Norm3d` executes `ChannelLayerNorm32` in `.float32`.
- `Sources/FLiToRuntime/ODESolvers.swift#FLiToSampler.sampleIMF` and `Sources/FLiToRuntime/ODESolvers.swift#FLiToSampler.integrateHeun` cast step states and velocities to `.float32` and invoke `eval(x)` each iteration.
- `Sources/FLiToRuntime/SpatialDINOv2.swift#SpatialDINOv2.generatePatchCenterCameraRays` and `Sources/FLiToRuntime/SpatialDINOv2.swift#SpatialDINOv2.pluckerCoordinates` run exclusively in `.float32`.

## 3. Exact Checkpoint & Tensor Layout Parity

- `Conv2d` (`Sources/FLiToRuntime/SpatialDINOv2.swift#DINOv2PatchEmbed` and `learnable_model`) expects NHWC layout (`(O, kH, kW, I)`).
- `Conv3d` (`Sources/FLiToRuntime/SparseStructureDecoder.swift#SparseStructureDecoder`) expects NDHWC layout (`(O, kD, kH, kW, I)`), paired with NDHWC 3D pixel shuffle `Sources/FLiToRuntime/SparseStructureDecoder.swift#pixelShuffle3d`.
- Voxel occupancy coordinate extraction (`Sources/FLiToRuntime/SparseStructureDecoder.swift#SparseStructureDecoder.extractOccupiedCoordinates`) transposes `[B, D(z), H(y), W(x), 1]` to `(B, x, y, z, 1)` before `(i, j, k)` traversal.
- `GaussianExport` (`Sources/FLiToRuntime/GaussianExport.swift#GaussianExport.writePLY`) writes standard channel-major `f_dc` / `f_rest`, logit opacities, log scales, and normalized quaternions in little-endian Float32.

## 4. Strict Weight Loading & Subprocess Hygiene

- Every converted archive loads via `Sources/FLiToRuntime/FLiToModel.swift#FLiToModel.load` with `verify: [.shapeMismatch, .noUnusedKeys, .allModelKeysSet]`.
- Subprocess tests (`Tests/FLiToRuntimeTests/FLiToCLIExitTests.swift#FLiToCLIExitTests.runCLI`) always write stdout/stderr to temporary files instead of `Pipe()` before `waitUntilExit()`, preventing deadlocks when Metal JIT logs warnings to stderr.
