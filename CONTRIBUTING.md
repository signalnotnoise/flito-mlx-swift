# Contributing to `flito-mlx-swift`

## Build and Test Workflow

Always build and test with `xcodebuild` (never `swift build` or `swift test`, which do not bundle `default.metallib` for `mlx-swift`):

```bash
./run_tests.sh
```

Or invoke `xcodebuild` directly:

```bash
xcodebuild build -scheme FLiToCLI -destination 'platform=macOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO
xcodebuild test -scheme FLiTo-Package -destination 'platform=macOS' -skipPackagePluginValidation -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO
```

## Coding Rules

1. **Zero scalar indexing on `MLXArray`**: Use range slices (`x[0..., 0..<1]`), `split(parts:axis:)`, `take(_:axis:)`, or `MLX.which(_:_:_:)` in `Sources/FLiToRuntime/`.
2. **Float32 numerical safety**: Keep `FLiToRMSNorm`, `Norm3d`, `FLiToSampler`, and Plucker geometry accumulation in `.float32`.
3. **Strict weight loading**: Always verify checkpoints using `Sources/FLiToRuntime/FLiToModel.swift#FLiToModel.load` (`[.shapeMismatch, .noUnusedKeys, .allModelKeysSet]`).
4. **Tests without pipe deadlocks**: Spawn CLI subprocesses with file-backed output redirection (see `Tests/FLiToRuntimeTests/FLiToCLIExitTests.swift#FLiToCLIExitTests.runCLI`).
5. **Documentation sync**: Run `~/.asdf/installs/python/3.12.0/bin/python3 scripts/verify_docs.py` (or `python3 scripts/verify_docs.py`) and `python3 -m unittest scripts/test_convert_weights.py` after changes.
