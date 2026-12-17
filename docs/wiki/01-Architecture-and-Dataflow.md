# 01 — Architecture & Dataflow

`flito-mlx-swift` implements the complete FLiTo image-to-3D-Gaussian inference pipeline natively in Swift + MLX, orchestrated by `Sources/FLiToRuntime/FLiToModel.swift#FLiToModel.generate`.

## Stage Overview

1. **RGBA Image Preprocessing** (`Sources/FLiToRuntime/FLiToImageProcessor.swift#FLiToImageProcessor`)
   - Decodes PNG/JPEG inputs via CoreGraphics into an NHWC `518x518` canvas (`kCGImageAlphaPremultipliedLast`).
   - Emits `[1, 518, 518, 3]` premultiplied RGB and `[1, 518, 518, 1]` alpha (`Sources/FLiToRuntime/FLiToImageProcessor.swift#FLiToImageInputs`).
   - Supports `.aspectFit` transparent canvas centering and `.stretch`.

2. **Conditioning Encoder** (`Sources/FLiToRuntime/SpatialDINOv2.swift#SpatialDINOv2`)
   - Runs frozen ImageNet-normalized DINOv2 (`ViT-L/14+reg`, exact erf GELU `Sources/FLiToRuntime/FLiToLayers.swift#FLiToActivations.geluExact`, LayerScale `Sources/FLiToRuntime/FLiToLayers.swift#LayerScale`) and captures layers `[4, 11, 17, 23]`.
   - Concatenates `[CLS, 4 registers, 1369 patches]` across captured layers along axis `-1` (`4096` dims) and applies non-affine LayerNorm.
   - Runs the learnable Conv2d branch (`learnable_model`: ImageNet-normalized RGB + raw alpha `4 -> 1024`, stride `14`), prepends `learnable_paddings`, and concatenates -> `[B, 1374, 5120]`.

3. **Latent Flow / Mean-Flow Generator** (`Sources/FLiToRuntime/ODESolvers.swift#FLiToSampler`)
   - **`dit_imf`** (`flito_1step`, `flito_4step_mfinit`): `Sources/FLiToRuntime/MultiHeadFullSelfDiT.swift#MultiHeadFullSelfDiffusionTransformer` concatenates `[latent(8192), cond(1374), time_start(32), time_end(32), time_delta(32)]` through joint self-attention blocks and produces `[1, 8192, 32]` velocity via `Sources/FLiToRuntime/FLiToLayers.swift#FLiToFinalLayerWithRMSNorm`.
   - **`dit`** (`flito_4step_dmdinit`, `flito_teacher_fm`): `Sources/FLiToRuntime/DiffusionTransformer.swift#DiffusionTransformer` uses Fourier timestep modulation (`t_proj_linear1`, `t_proj_linear2`, `t0_proj_linear`), `z_proj_ln`, AdaLN self-attention + cross-attention blocks, and `Sources/FLiToRuntime/FLiToLayers.swift#FLiToFinalLayer`.
   - `Sources/FLiToRuntime/ODESolvers.swift#FLiToSampler.unnormalizeLatents` restores decoder space via `x * 1.6464 + 0.0661`.

4. **Occupancy & Sparse Structure Decoding**
   - `Sources/FLiToRuntime/VoxelDecoder.swift#SSLatentDecoder` projects latents via `VectorDecoder` (`learned_randn+poszyx`) onto a `[1, 16, 16, 16, 8]` NDHWC volume.
   - `Sources/FLiToRuntime/SparseStructureDecoder.swift#SparseStructureDecoder` upsamples `16^3 -> 64^3` via Float32 `Norm3d`, NDHWC `Conv3d`, and `pixelShuffle3d`.
   - `Sources/FLiToRuntime/SparseStructureDecoder.swift#SparseStructureDecoder.extractOccupiedCoordinates` transposes `[B, D(z), H(y), W(x), 1]` to `(B, x, y, z, 1)` and converts voxels above `occThreshold` into `[-1, 1]^3` centers.

5. **Gaussian Decoding & Export**
   - `Sources/FLiToRuntime/GaussianDecoder.swift#GaussianDecoderXv` runs a Perceiver stack with global cross-attention and vectorized Swin-shifted `localized_voxel` self-attention (`shiftRatio = 0.0` / `0.5`, chunked by `30000` cells) using `Sources/FLiToRuntime/GaussianDecoder.swift#VoxelPartition`.
   - Each occupied voxel emits `gsExpansionRatio = 64` Gaussians decoded into `(xyz, scaling, quaternion, opacity, rgbSH)` (`Sources/FLiToRuntime/GaussianDecoder.swift#GaussianDecoderXv.decodeGaussians`), and `Sources/FLiToRuntime/GaussianDecoder.swift#FLiToGaussians.snapshot` materializes a `Sendable` CPU `Sources/FLiToRuntime/GaussianDecoder.swift#FLiToGaussianArrays` buffer.
   - `Sources/FLiToRuntime/GaussianExport.swift#GaussianExport.writePLY` and `Sources/FLiToRuntime/GaussianExport.swift#GaussianExport.encodePLYData` write or encode standard binary little-endian `.ply` payloads, while `Sources/FLiToRuntime/FLiToModel.swift#FLiToModel` enforces precision locking (`Sources/FLiToRuntime/FLiToConfiguration.swift#FLiToError.precisionMismatch`) and emits `Sources/FLiToRuntime/FLiToRuntime.swift#FLiToProgressEvent` callbacks (`conditioning`, `sampling`, `voxel_decoding`, `gaussian_decoding`).

See also [Weights & Bundle Format](02-Weights-and-Bundle.md) and [Engineering Standards](../engineering_standards.md).
