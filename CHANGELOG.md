# Changelog

All notable changes to `flito-mlx-swift` are documented in this file.

## [0.1.1] - 2026-12-20

### Documentation
- Added a pinned download and SHA-256 verification instructions for the [one-step MLX research bundle](https://huggingface.co/signalNotNoise/flito-mlx), including licensing guidance and a bfloat16 CLI example.
- Updated the reported version to 0.1.1. Inference behavior and public APIs are unchanged.

### Tests
- Fixed intermittent classifier-free guidance test failures by using deterministic biases and a stronger synthetic output projection. The original assertions remain in place.

## [0.1.0] - 2026-12-17

### Added
- Native Swift 6 + MLX 0.33.1 (`FLiToRuntime`) port of Apple FLiTo image-to-3D-Gaussian Splatting (`flito_1step`, `flito_4step_mfinit`, `flito_4step_dmdinit`, `flito_teacher_fm`).
- `FLiToImageProcessor` for CoreGraphics RGBA / premultiplied RGB + alpha preprocessing at `518x518` (`aspectFit` and `stretch`).
- `SpatialDINOv2` conditioning encoder with multi-layer pre-norm ViT-L/14+reg feature concatenation (`[4, 11, 17, 23]`), non-affine concat normalization, learnable `rgba_conv`, `learnable_paddings`, and Float32 camera ray / Plucker coordinate helpers.
- Latent flow generators: `MultiHeadFullSelfDiffusionTransformer` (`dit_imf`) and `DiffusionTransformer` (`dit`) paired with `FLiToSampler` (`euler`, `heun`, `heun_<alpha>`, Improved Mean Flow interval Euler, and CFG).
- Decoders and export: `SSLatentDecoder`, upstream TRELLIS `SparseStructureDecoder` (`pixelShuffle3d`, NDHWC `Conv3d`), `GaussianDecoderXv` (vectorized `localized_voxel` and `global` attention, `kv_linear`), parameter-free `FourierEmbed`, `FLiToGaussianArrays` / `snapshot()`, and binary little-endian 3DGS `.ply` exporter (`GaussianExport.writePLY`, `GaussianExport.encodePLYData`).
- Pipeline contract: `FLiToModel.load(..., precision:)` with `.precisionMismatch` guards, per-call `FLiToGenerationOptions.fitMode` overrides, and synchronous `FLiToProgressEvent` callbacks.
- `FLiToCLI` (`--synthetic-smoke`, `--generate`, `--parity`, `--help`, `--version`) and pure-Python + `numpy` checkpoint conversion suite (`scripts/convert_weights.py`, `scripts/test_convert_weights.py`).
- Full XCTest suite (`FLiToLayersTests`, `FLiToModelsTests`, `FLiToGPUValidationTests`, `FLiToIntegrationContractTests`, `FLiToCLIExitTests`) and zero-drift documentation checker (`scripts/verify_docs.py`).
