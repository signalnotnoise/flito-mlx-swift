# flito-mlx-swift

Native Swift 6 + MLX implementation of **Apple FLiTo** (Fast High-Fidelity 3D Generation via Image Supervision), converting single RGBA images into 3D Gaussian Splats (`.ply`) directly on Apple Silicon.

## Supported Models

- `flito_1step` (`dit_imf`, 1-step Improved Mean Flow)
- `flito_4step_mfinit` (`dit_imf`, 4-step Mean Flow initialization)
- `flito_4step_dmdinit` (`dit`, 4-step DMD initialization)
- `flito_teacher_fm` (`dit`, 50-step Flow Matching with `heun_0.25` schedule & CFG)

All model metadata and presets are defined in `Sources/FLiToRuntime/FLiToConfiguration.swift#FLiToVariant` and `Sources/FLiToRuntime/FLiToConfiguration.swift#FLiToConfiguration`.

## Scope (v0.1.0)

- **Included**: End-to-end single-image RGBA (`518x518`) -> `SpatialDINOv2` -> `MultiHeadFullSelfDiffusionTransformer` / `DiffusionTransformer` -> `SSLatentDecoder` -> TRELLIS `SparseStructureDecoder` (`64^3`) -> `GaussianDecoderXv` (`localized_voxel` & `global`) -> binary little-endian `.ply` export.
- **Out of scope for v0.1.0**: Foreground segmentation (pass RGBA images or transparent background cutouts), training/distillation judges, SDF FlexiCubes mesh extraction, and PBR O-Voxel heads.

## Requirements

- macOS 14+, Xcode with Metal Toolchain (or iOS 17+ / visionOS 1+ for `FLiToRuntime`)
- Swift tools `6.3` (`Package.swift:1-52`), `mlx-swift` `0.33.1..<0.34.0`
- Python 3.10+ (`numpy` / `torch` when running `scripts/convert_weights.py` on real `.ckpt` files; stdlib-only for `scripts/test_convert_weights.py` and `scripts/verify_docs.py`)

## Quickstart

### Swift Package Manager

Add `flito-mlx-swift` to `Package.swift`:

```swift
.package(url: "https://github.com/signalnotnoise/flito-mlx-swift.git", from: "0.1.0")
```

Then add `.product(name: "FLiToRuntime", package: "flito-mlx-swift")` to your target dependencies.

### Build and Test

```bash
./run_tests.sh
```

Always build and test with `xcodebuild` (plain `swift build` / `swift test` omit MLX's Metal shader bundle):

```bash
xcodebuild build -scheme FLiToCLI -destination 'platform=macOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO
xcodebuild test -scheme FLiTo-Package -destination 'platform=macOS' -skipPackagePluginValidation -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO
```

### Download the one-step research weights

The [FLiTo MLX bundle](https://huggingface.co/signalNotNoise/flito-mlx) is an independent conversion of the one-step model. SwiftPM installs the runtime separately. The complete bundle takes about 5 GB and includes the image encoder and decoders.

**Non-commercial scientific research and academic development only.** The [Apple model license](LICENSES/FLiTo-Model.txt) excludes product development and commercial use. The bundle includes the separate DINOv2 and TRELLIS licenses.

With the Hugging Face CLI installed, run the following from the package checkout. The pinned revision contains the weights tested with FLiToRuntime 0.1.0.

```bash
hf download signalNotNoise/flito-mlx \
  --revision dc4841fca79dfea4784e8bdd593f6136f004be81 \
  --local-dir flito_weights/flito_1step_bundle
(cd flito_weights/flito_1step_bundle && shasum -a 256 -c checksums.sha256)
```

Use the verified directory as the bundle URL in Swift or pass it to the CLI.

```bash
FLiToCLI --image input.png --weights flito_weights/flito_1step_bundle --precision bfloat16 --output out.ply
```

### Convert Checkpoints

Use `scripts/convert_weights.py` (pure Python + `numpy`, no PyTorch installation required for ZIP `.ckpt`/`.pth` or `.safetensors` inputs):

```bash
python3 scripts/convert_weights.py \
  --generator-ckpt path/to/flito_1step.ckpt \
  --tokenizer-ckpt path/to/lito_new_ft_voxel.ckpt \
  --ss-decoder-ckpt path/to/ss_dec_conv3d_16l8_fp16.safetensors \
  --dino-ckpt path/to/dinov2_vitl14_reg4_pretrain.pth \
  --variant flito_1step \
  --output ./flito_bundle
```

### CLI Usage

Run synthetic end-to-end validation without external weights:

```bash
FLiToCLI --synthetic-smoke
```

Generate a 3D Gaussian `.ply` from an RGBA PNG and converted bundle:

```bash
FLiToCLI --image input.png --weights ./flito_bundle --output out.ply
```

Verify parity against reference `.safetensors` tensors:

```bash
FLiToCLI --parity ./parity_dir --atol 1e-3
```

### Swift API

```swift
import FLiToRuntime

let model = try FLiToModel.load(from: bundleURL, precision: .bfloat16)
let options = FLiToGenerationOptions(precision: .bfloat16)
let result = try model.generate(from: imageURL, options: options) { event in
    print("\(event.phase): \(event.step)/\(event.totalSteps)")
}
let snapshot = try result.gaussians.snapshot()
try GaussianExport.writePLY(snapshot, to: outputURL)
```

## Documentation & Verification

- [Architecture & Dataflow](docs/wiki/01-Architecture-and-Dataflow.md)
- [Weights & Bundle Format](docs/wiki/02-Weights-and-Bundle.md)
- [Build, CI & Testing](docs/wiki/03-Build-CI-and-Testing.md)
- [Memory & Metal Performance](docs/wiki/04-Memory-and-Performance.md)
- [Engineering Standards](docs/engineering_standards.md)
- [Knowledge Graph](docs/knowledge-graph.md)

## Licensing & Attribution

This package (`LICENSE`) builds on:
- **Apple FLiTo (`ml-flito`)**: code (`LICENSES/FLiTo-Code.txt`) and model terms (`LICENSES/FLiTo-Model.txt`)
- **TRELLIS**: `SparseStructureDecoder` architecture (`LICENSES/TRELLIS.txt`)

See `NOTICE` for full third-party attribution.
