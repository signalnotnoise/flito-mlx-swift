# 03 — Build, CI & Testing

## Building and Running Tests

All Swift builds and tests run through `xcodebuild` (`run_tests.sh:1-45`) so MLX compiles and bundles `default.metallib`:

```bash
./run_tests.sh
```

Direct macOS CLI build & package tests matching `.github/workflows/ci.yml:42-61`:

```bash
xcodebuild build -scheme FLiToCLI -destination 'platform=macOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO
xcodebuild test -scheme FLiTo-Package -destination 'platform=macOS' -skipPackagePluginValidation -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO
```

Cross-platform runtime library checks (iOS 17+ / visionOS 1+ per `Package.swift:8-12`):

```bash
xcodebuild build -scheme FLiToRuntime -destination 'generic/platform=iOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO
xcodebuild build -scheme FLiToRuntime -destination 'generic/platform=visionOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO
```

## Swift Test Suites (`Tests/FLiToRuntimeTests/`)

- `Tests/FLiToRuntimeTests/FLiToLayersTests.swift#FLiToLayersTests`: `FLiToRMSNorm` `.scale` key & Float16 stability, `BlockNorm`, `FourierEmbed` channel ordering, `SinusoidalEmbedder`, self/cross-attention keys, `FLiToFinalLayer`, `FLiToFinalLayerWithRMSNorm`, and `FLiToImageProcessor` CoreGraphics resize modes.
- `Tests/FLiToRuntimeTests/FLiToModelsTests.swift#FLiToModelsTests`: `SpatialDINOv2` interpolation & Plucker rays, `DiffusionTransformer` & `MultiHeadFullSelfDiffusionTransformer`, `FLiToSampler`, `pixelShuffle3d` & coordinate ordering, `localized_voxel` vs `global` attention parity & multi-chunk splitting, binary `.ply` round-trip, and strict bundle/unified `.safetensors` load validation.
- `Tests/FLiToRuntimeTests/FLiToGPUValidationTests.swift#FLiToGPUValidationTests`: Deterministic GPU end-to-end synthetic execution across `.oneStep` (`float32`/`bfloat16`) and `.teacherFM` (`heun_0.25`).
- `Tests/FLiToRuntimeTests/FLiToIntegrationContractTests.swift#FLiToIntegrationContractTests`: `FLiToGaussians.snapshot()` degree 0/3/empty/invalid-shape checks, `GaussianExport.encodePLYData` parity, precision lock/mismatch transitions, `fitMode` overrides, and synchronous ordered `FLiToProgressEvent` verification.
- `Tests/FLiToRuntimeTests/FLiToCLIExitTests.swift#FLiToCLIExitTests`: Subprocess checks (`--help`, `--version`, `--synthetic-smoke`, exit code `2` usage errors, exit code `1` runtime errors) using file-backed stdout/stderr redirection.

## Python & Documentation Checks

```bash
python3 -m unittest scripts/test_convert_weights.py
python3 scripts/verify_docs.py
```

Both checks are enforced in `.github/workflows/ci.yml:62-80`.
