# Knowledge Graph

Readable index of verified Swift modules, runtime entry points, and test anchors backed by `docs/knowledge-graph.json`.

## Runtime Pipeline (`FLiToRuntime`)

- Configuration & Errors: `Sources/FLiToRuntime/FLiToConfiguration.swift#FLiToVariant`, `Sources/FLiToRuntime/FLiToConfiguration.swift#FLiToConfiguration`, `Sources/FLiToRuntime/FLiToConfiguration.swift#FLiToError`
- Shared Layers: `Sources/FLiToRuntime/FLiToLayers.swift#FLiToRMSNorm`, `Sources/FLiToRuntime/FLiToLayers.swift#BlockNorm`, `Sources/FLiToRuntime/FLiToLayers.swift#FourierEmbed`, `Sources/FLiToRuntime/FLiToLayers.swift#SinusoidalEmbedder`, `Sources/FLiToRuntime/FLiToLayers.swift#FLiToFinalLayer`, `Sources/FLiToRuntime/FLiToLayers.swift#FLiToFinalLayerWithRMSNorm`
- Image Preprocessing: `Sources/FLiToRuntime/FLiToImageProcessor.swift#FLiToImageProcessor`
- Conditioning Backbone: `Sources/FLiToRuntime/SpatialDINOv2.swift#SpatialDINOv2`
- Generators & Sampler: `Sources/FLiToRuntime/MultiHeadFullSelfDiT.swift#MultiHeadFullSelfDiffusionTransformer`, `Sources/FLiToRuntime/DiffusionTransformer.swift#DiffusionTransformer`, `Sources/FLiToRuntime/ODESolvers.swift#FLiToSampler`
- Occupancy & Gaussian Decoders: `Sources/FLiToRuntime/VoxelDecoder.swift#SSLatentDecoder`, `Sources/FLiToRuntime/SparseStructureDecoder.swift#SparseStructureDecoder`, `Sources/FLiToRuntime/GaussianDecoder.swift#VoxelPartition`, `Sources/FLiToRuntime/GaussianDecoder.swift#GaussianDecoderXv`, `Sources/FLiToRuntime/GaussianDecoder.swift#FLiToGaussianArrays`, `Sources/FLiToRuntime/GaussianDecoder.swift#FLiToGaussians`
- Export & Pipeline Wrapper: `Sources/FLiToRuntime/GaussianExport.swift#GaussianExport`, `Sources/FLiToRuntime/FLiToModel.swift#FLiToModel`, `Sources/FLiToRuntime/FLiToRuntime.swift#FLiToGenerationOptions`, `Sources/FLiToRuntime/FLiToRuntime.swift#FLiToProgressEvent`

## CLI, Converter & Verification

- CLI Entry Point: `Sources/FLiToCLI/main.swift#mainEntry`
- Swift Tests: `Tests/FLiToRuntimeTests/FLiToLayersTests.swift#FLiToLayersTests`, `Tests/FLiToRuntimeTests/FLiToModelsTests.swift#FLiToModelsTests`, `Tests/FLiToRuntimeTests/FLiToGPUValidationTests.swift#FLiToGPUValidationTests`, `Tests/FLiToRuntimeTests/FLiToIntegrationContractTests.swift#FLiToIntegrationContractTests`, `Tests/FLiToRuntimeTests/FLiToCLIExitTests.swift#FLiToCLIExitTests`
- Build & CI: `Package.swift:1-52`, `run_tests.sh:1-45`, `.github/workflows/ci.yml:1-80`
