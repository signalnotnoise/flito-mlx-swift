# AGENTS.md

Strict engineering guide for AI agents and contributors working in `flito-mlx-swift`.

## 1. Mandatory `xcodebuild` Rule (Never `swift build` or `swift test`)

Always build and run tests with `xcodebuild` via `run_tests.sh:1-45`:

```bash
./run_tests.sh
xcodebuild build -scheme FLiToCLI -destination 'platform=macOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO
xcodebuild test -scheme FLiTo-Package -destination 'platform=macOS' -skipPackagePluginValidation -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO
```

Plain `swift build` and `swift test` omit MLX's compiled Metal shader library (`default.metallib`). Cross-platform library checks target `FLiToRuntime` (`generic/platform=iOS` and `generic/platform=visionOS`) matching `Package.swift#package`.

## 2. Architecture Layout

Every runtime stage lives in `Sources/FLiToRuntime/`:

- Image preprocessing (`518x518` NHWC premultiplied RGB + alpha): `Sources/FLiToRuntime/FLiToImageProcessor.swift#FLiToImageProcessor`
- Image conditioning backbone (`ViT-L/14+reg`, `[4, 11, 17, 23]` concat, `learnable_model`): `Sources/FLiToRuntime/SpatialDINOv2.swift#SpatialDINOv2`
- Generators (`dit_imf` and `dit`) & ODE sampler: `Sources/FLiToRuntime/MultiHeadFullSelfDiT.swift#MultiHeadFullSelfDiffusionTransformer`, `Sources/FLiToRuntime/DiffusionTransformer.swift#DiffusionTransformer`, `Sources/FLiToRuntime/ODESolvers.swift#FLiToSampler`
- Occupancy decoders: `Sources/FLiToRuntime/VoxelDecoder.swift#SSLatentDecoder` and `Sources/FLiToRuntime/SparseStructureDecoder.swift#SparseStructureDecoder`
- 3D Gaussian decoder & binary little-endian `.ply` exporter: `Sources/FLiToRuntime/GaussianDecoder.swift#GaussianDecoderXv` and `Sources/FLiToRuntime/GaussianExport.swift#GaussianExport`
- End-to-end model loader & runner: `Sources/FLiToRuntime/FLiToModel.swift#FLiToModel`
- CLI executable: `Sources/FLiToCLI/main.swift#mainEntry`

## 3. Metal Safety & Numerical Parity Rules

1. **Zero scalar indexing on `MLXArray`**: Never write `tensor[i]` inside model forward passes. Use range slices (`x[0..., 0..<1]`), `split(parts:axis:)`, `take(_:axis:)`, or `MLX.which`.
2. **Float32 promotion where required**:
   - `Sources/FLiToRuntime/FLiToLayers.swift#FLiToRMSNorm` and `Sources/FLiToRuntime/FLiToLayers.swift#BlockNorm` compute RMS variance and scale multiplication in `.float32`.
   - `Sources/FLiToRuntime/SparseStructureDecoder.swift#Norm3d` executes `ChannelLayerNorm32` in `.float32`.
   - `Sources/FLiToRuntime/ODESolvers.swift#FLiToSampler` accumulates ODE updates in `.float32` and calls `eval(x)` at every step.
   - `Sources/FLiToRuntime/SpatialDINOv2.swift#SpatialDINOv2.generatePatchCenterCameraRays` and `Sources/FLiToRuntime/SpatialDINOv2.swift#SpatialDINOv2.pluckerCoordinates` run in `.float32`.
3. **Strict checkpoint verification**: `Sources/FLiToRuntime/FLiToModel.swift#FLiToModel.load` always enforces `[.shapeMismatch, .noUnusedKeys, .allModelKeysSet]`.
4. **Converter & docs checks**: Run `python3 -m unittest scripts/test_convert_weights.py` and `python3 scripts/verify_docs.py` (using Python 3.10+) before finishing any change.
