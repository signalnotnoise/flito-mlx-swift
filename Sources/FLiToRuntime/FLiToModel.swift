import CoreGraphics
import Dispatch
import Foundation
import MLX
import MLXNN

/// Complete native MLX inference pipeline for Apple FLiTo (`Image -> SpatialDINOv2 -> DiT/DiT-IMF -> Decoders -> 3D Gaussians`).
public final class FLiToModel {
    public let config: FLiToConfiguration
    public let imageProcessor: FLiToImageProcessor
    public let spatialDINO: SpatialDINOv2
    public let ditIMF: MultiHeadFullSelfDiffusionTransformer?
    public let dit: DiffusionTransformer?
    public let voxelDecoder: SSLatentDecoder
    public let sparseStructureDecoder: SparseStructureDecoder
    public let gaussianDecoder: GaussianDecoderXv
    public private(set) var loadedPrecision: FLiToPrecision = .float32
    private var isPrecisionLocked: Bool = false

    public init(
        config: FLiToConfiguration = FLiToConfiguration(),
        fitMode: FLiToImageProcessor.FitMode = .aspectFit
    ) {
        self.config = config
        self.imageProcessor = FLiToImageProcessor(imageSize: config.imageSize, fitMode: fitMode)
        self.spatialDINO = SpatialDINOv2(config: config.spatialDINO)
        switch config.generator.architecture {
        case .ditIMF:
            self.ditIMF = MultiHeadFullSelfDiffusionTransformer(config: config.generator)
            self.dit = nil
        case .dit:
            self.ditIMF = nil
            self.dit = DiffusionTransformer(config: config.generator)
        }
        self.voxelDecoder = SSLatentDecoder(config: config.voxelDecoder)
        self.sparseStructureDecoder = SparseStructureDecoder(config: config.sparseStructureDecoder)
        self.gaussianDecoder = GaussianDecoderXv(config: config.gaussianDecoder)
    }

    /// Loads a converted FLiTo weight bundle directory (`config.json` + `.safetensors`) or single `.safetensors` file.
    ///
    /// Performs strict parameter verification (`[.shapeMismatch, .noUnusedKeys, .allModelKeysSet]`) on every sub-module.
    /// Generator precision locks on first generation (or explicit `castGenerator(to:)`).
    public static func load(
        from url: URL,
        config overrideConfig: FLiToConfiguration? = nil,
        fitMode: FLiToImageProcessor.FitMode = .aspectFit
    ) throws -> FLiToModel {
        try loadUnchecked(from: url, config: overrideConfig, fitMode: fitMode)
    }

    /// Loads a converted FLiTo weight bundle and locks generator precision up front.
    ///
    /// Repeated generation at `precision` performs no weight casting; requesting another precision throws
    /// `FLiToError.precisionMismatch`. Requesting `.float32` on pre-narrowed disk weights also throws `precisionMismatch`.
    public static func load(
        from url: URL,
        config overrideConfig: FLiToConfiguration? = nil,
        fitMode: FLiToImageProcessor.FitMode = .aspectFit,
        precision: FLiToPrecision
    ) throws -> FLiToModel {
        let model = try loadUnchecked(from: url, config: overrideConfig, fitMode: fitMode)
        try model.lockPrecision(precision)
        return model
    }

    private static func loadUnchecked(
        from url: URL,
        config overrideConfig: FLiToConfiguration?,
        fitMode: FLiToImageProcessor.FitMode
    ) throws -> FLiToModel {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &isDir) else {
            throw FLiToError.weightFileNotFound("Path does not exist: \(url.path)")
        }

        let model: FLiToModel
        if isDir.boolValue {
            let configURL = url.appendingPathComponent("config.json")
            let resolvedConfig: FLiToConfiguration
            if let overrideConfig {
                resolvedConfig = overrideConfig
            } else if fm.fileExists(atPath: configURL.path) {
                resolvedConfig = try FLiToConfiguration.load(from: configURL)
            } else {
                throw FLiToError.weightFileNotFound("Missing config.json in bundle directory \(url.path)")
            }

            model = FLiToModel(config: resolvedConfig, fitMode: fitMode)
            let unifiedURL = url.appendingPathComponent("model.safetensors")
            let dinoURL = url.appendingPathComponent("spatial_dino.safetensors")

            if fm.fileExists(atPath: dinoURL.path) {
                try model.loadSplitBundle(directory: url)
            } else if fm.fileExists(atPath: unifiedURL.path) {
                try model.loadUnifiedSafetensors(url: unifiedURL)
            } else {
                throw FLiToError.weightFileNotFound(
                    "Bundle directory \(url.path) must contain split *.safetensors files or model.safetensors"
                )
            }
        } else {
            let siblingConfigURL = url.deletingLastPathComponent().appendingPathComponent("config.json")
            let resolvedConfig: FLiToConfiguration
            if let overrideConfig {
                resolvedConfig = overrideConfig
            } else if fm.fileExists(atPath: siblingConfigURL.path) {
                resolvedConfig = try FLiToConfiguration.load(from: siblingConfigURL)
            } else {
                throw FLiToError.invalidConfiguration(
                    "Loading a single .safetensors file requires an explicit FLiToConfiguration or sibling config.json"
                )
            }

            model = FLiToModel(config: resolvedConfig, fitMode: fitMode)
            try model.loadUnifiedSafetensors(url: url)
        }

        model.loadedPrecision = model.detectGeneratorPrecision()
        model.isPrecisionLocked = false
        return model
    }

    /// Saves the model configuration and all component weights into a loadable bundle directory.
    public func saveBundle(to directoryURL: URL) throws {
        try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let configData = try encoder.encode(config)
        try configData.write(to: directoryURL.appendingPathComponent("config.json"), options: .atomic)

        try saveModule(spatialDINO, to: directoryURL.appendingPathComponent("spatial_dino.safetensors"))
        if let ditIMF {
            try saveModule(ditIMF, to: directoryURL.appendingPathComponent("generator.safetensors"))
        } else if let dit {
            try saveModule(dit, to: directoryURL.appendingPathComponent("generator.safetensors"))
        }
        try saveModule(voxelDecoder, to: directoryURL.appendingPathComponent("voxel_decoder.safetensors"))
        try saveModule(sparseStructureDecoder, to: directoryURL.appendingPathComponent("ss_decoder.safetensors"))
        try saveModule(gaussianDecoder, to: directoryURL.appendingPathComponent("gaussian_decoder.safetensors"))
    }

    /// Locks or verifies generator precision (`precision`), keeping repeated matching requests as no-ops
    /// and throwing `FLiToError.precisionMismatch` if precision would widen or diverge after lock.
    public func castGenerator(to precision: FLiToPrecision) throws {
        try ensureGeneratorPrecision(precision)
    }

    private func ensureGeneratorPrecision(_ requested: FLiToPrecision) throws {
        if isPrecisionLocked {
            guard requested == loadedPrecision else {
                throw FLiToError.precisionMismatch(loaded: loadedPrecision, requested: requested)
            }
            return
        }
        try lockPrecision(requested)
    }

    private func lockPrecision(_ requested: FLiToPrecision) throws {
        if requested == loadedPrecision {
            isPrecisionLocked = true
            return
        }
        guard loadedPrecision == .float32 else {
            throw FLiToError.precisionMismatch(loaded: loadedPrecision, requested: requested)
        }
        let dtype = requested.mlxDType
        if let ditIMF {
            try castModule(ditIMF, to: dtype)
        }
        if let dit {
            try castModule(dit, to: dtype)
        }
        loadedPrecision = requested
        isPrecisionLocked = true
    }

    private func detectGeneratorPrecision() -> FLiToPrecision {
        let dtype: DType? = ditIMF?.zProj.weight.dtype ?? dit?.zProj.weight.dtype
        switch dtype {
        case .bfloat16:
            return .bfloat16
        case .float16:
            return .float16
        default:
            return .float32
        }
    }

    /// Encodes preprocessed NHWC inputs through `SpatialDINOv2` -> `[1, nCond, dimCondToken]`.
    public func encodeConditioning(inputs: FLiToImageInputs) -> MLXArray {
        let cond = spatialDINO(inputs)
        eval(cond)
        return cond
    }

    /// Generates an unnormalized latent tensor `[1, numLatent, dimLatent]` from conditioning tokens and noise.
    public func sampleLatents(
        condTokens: MLXArray,
        noise x0: MLXArray,
        options: FLiToGenerationOptions = FLiToGenerationOptions(),
        progress: FLiToProgressHandler? = nil
    ) -> MLXArray {
        let sampledNorm: MLXArray
        if let ditIMF {
            let genDType = ditIMF.zProj.weight.dtype
            sampledNorm = FLiToSampler.sampleIMF(
                model: ditIMF,
                noise: x0,
                cond: condTokens.asType(genDType),
                numSteps: options.numSteps,
                guidanceScale: options.guidanceScale,
                progress: progress
            )
        } else if let dit {
            let genDType = dit.zProj.weight.dtype
            let method = options.odeMethod.map { FLiToSampler.Method.parse($0) }
            sampledNorm = FLiToSampler.sampleFM(
                model: dit,
                noise: x0,
                cond: condTokens.asType(genDType),
                numSteps: options.numSteps,
                guidanceScale: options.guidanceScale,
                method: method,
                progress: progress
            )
        } else {
            preconditionFailure("FLiToModel initialized without a generator")
        }

        let unnorm = FLiToSampler.unnormalizeLatents(
            sampledNorm,
            mean: config.generator.latentMean,
            std: config.generator.latentStd
        )
        eval(unnorm)
        return unnorm
    }

    /// Decodes an unnormalized latent `[1, numLatent, dimLatent]` into occupied `64^3` voxel center coordinates.
    public func decodeOccupiedCoordinates(
        unnormalizedLatent: MLXArray,
        occThreshold: Float? = nil,
        maxCells: Int? = nil
    ) throws -> (coordinates: [MLXArray], logitsNDHWC: MLXArray) {
        let ssLatent = voxelDecoder(unnormalizedLatent)
        let logits = sparseStructureDecoder(ssLatent)
        eval(logits)
        let threshold = occThreshold ?? config.voxelDecoder.occThreshold
        let cap = maxCells ?? config.voxelDecoder.maxCellsForGaussianDecoder
        let coords = try SparseStructureDecoder.extractOccupiedCoordinates(
            logitsNDHWC: logits,
            threshold: threshold,
            maxCells: cap
        )
        return (coords, logits)
    }

    /// Runs complete end-to-end 3D Gaussian generation from an image file on disk.
    public func generate(
        from imageURL: URL,
        options: FLiToGenerationOptions = FLiToGenerationOptions(),
        progress: FLiToProgressHandler? = nil
    ) throws -> FLiToGenerationResult {
        try ensureGeneratorPrecision(options.precision)
        let inputs = try imageProcessor.preprocess(imageURL: imageURL, fitMode: options.fitMode)
        return try generate(inputs: inputs, options: options, progress: progress)
    }

    /// Runs complete end-to-end 3D Gaussian generation from an in-memory `CGImage`.
    public func generate(
        cgImage: CGImage,
        options: FLiToGenerationOptions = FLiToGenerationOptions(),
        progress: FLiToProgressHandler? = nil
    ) throws -> FLiToGenerationResult {
        try ensureGeneratorPrecision(options.precision)
        let inputs = try imageProcessor.preprocess(cgImage: cgImage, fitMode: options.fitMode)
        return try generate(inputs: inputs, options: options, progress: progress)
    }

    /// Runs complete end-to-end 3D Gaussian generation from preprocessed `FLiToImageInputs`.
    public func generate(
        inputs: FLiToImageInputs,
        options: FLiToGenerationOptions = FLiToGenerationOptions(),
        progress: FLiToProgressHandler? = nil
    ) throws -> FLiToGenerationResult {
        try ensureGeneratorPrecision(options.precision)
        var timingsMs: [String: Double] = [:]

        let t0 = DispatchTime.now().uptimeNanoseconds
        let condTokens = encodeConditioning(inputs: inputs)
        let t1 = DispatchTime.now().uptimeNanoseconds
        timingsMs["spatial_dino_ms"] = Double(t1 - t0) / 1_000_000.0
        progress?(FLiToProgressEvent(phase: "conditioning", step: 1, totalSteps: 1))

        let rngKey = MLXRandom.key(options.seed)
        let noise = MLXRandom.normal(
            [1, config.generator.numLatent, config.generator.dimLatent],
            key: rngKey
        )
        let latent = sampleLatents(
            condTokens: condTokens,
            noise: noise,
            options: options,
            progress: progress
        )
        let t2 = DispatchTime.now().uptimeNanoseconds
        timingsMs["generator_ms"] = Double(t2 - t1) / 1_000_000.0
        Memory.clearCache()

        let (coordsPerSample, _) = try decodeOccupiedCoordinates(
            unnormalizedLatent: latent,
            occThreshold: options.occThreshold,
            maxCells: options.maxOccupiedVoxels
        )
        let t3 = DispatchTime.now().uptimeNanoseconds
        timingsMs["voxel_occupancy_ms"] = Double(t3 - t2) / 1_000_000.0
        progress?(FLiToProgressEvent(phase: "voxel_decoding", step: 1, totalSteps: 1))
        Memory.clearCache()

        let coords = coordsPerSample[0]
        let gaussians = gaussianDecoder.decode(
            latent: latent,
            regionCoords: coords,
            minOpacity: options.minOpacity
        )
        eval(gaussians.xyz, gaussians.scaling, gaussians.quaternion, gaussians.opacity, gaussians.rgbSH)
        let t4 = DispatchTime.now().uptimeNanoseconds
        timingsMs["gaussian_decoder_ms"] = Double(t4 - t3) / 1_000_000.0
        timingsMs["total_ms"] = Double(t4 - t0) / 1_000_000.0
        progress?(FLiToProgressEvent(phase: "gaussian_decoding", step: 1, totalSteps: 1))

        return FLiToGenerationResult(
            gaussians: gaussians,
            unnormalizedLatent: latent,
            occupiedVoxelCoords: coords,
            occupiedVoxelCount: coords.shape[0],
            timingsMs: timingsMs
        )
    }

    private func loadSplitBundle(directory url: URL) throws {
        let components: [(String, Module)] = try expectedComponents()
        for (name, module) in components {
            let fileURL = url.appendingPathComponent("\(name).safetensors")
            guard FileManager.default.fileExists(atPath: fileURL.path) else {
                throw FLiToError.weightFileNotFound("Missing component weight file \(fileURL.path)")
            }
            let weights = try loadArrays(url: fileURL, stream: .cpu)
            try updateStrict(module: module, weights: weights, label: name)
        }
    }

    private func loadUnifiedSafetensors(url: URL) throws {
        let flat = try loadArrays(url: url, stream: .cpu)
        let components = try expectedComponents()
        var partitioned: [String: [String: MLXArray]] = [:]
        for (prefix, _) in components {
            partitioned[prefix] = [:]
        }

        for (key, value) in flat {
            guard let dotIdx = key.firstIndex(of: ".") else {
                throw FLiToError.incompatibleWeights("Unprefixed weight key in unified archive: \(key)")
            }
            let prefix = String(key[..<dotIdx])
            let subKey = String(key[key.index(after: dotIdx)...])
            guard partitioned[prefix] != nil else {
                throw FLiToError.incompatibleWeights("Unknown component prefix '\(prefix)' for key \(key)")
            }
            partitioned[prefix]?[subKey] = value
        }

        for (name, module) in components {
            let subWeights = partitioned[name] ?? [:]
            try updateStrict(module: module, weights: subWeights, label: name)
        }
    }

    private func expectedComponents() throws -> [(String, Module)] {
        guard let generator: Module = ditIMF ?? dit else {
            throw FLiToError.invalidConfiguration("FLiToModel is missing generator module")
        }
        return [
            ("spatial_dino", spatialDINO),
            ("generator", generator),
            ("voxel_decoder", voxelDecoder),
            ("ss_decoder", sparseStructureDecoder),
            ("gaussian_decoder", gaussianDecoder),
        ]
    }

    private func updateStrict(module: Module, weights: [String: MLXArray], label: String) throws {
        do {
            try module.update(
                parameters: ModuleParameters.unflattened(weights),
                verify: [.shapeMismatch, .noUnusedKeys, .allModelKeysSet]
            )
            eval(module.parameters())
        } catch {
            throw FLiToError.incompatibleWeights("\(label): \(error.localizedDescription)")
        }
    }

    private func saveModule(_ module: Module, to url: URL) throws {
        let flat = Dictionary(uniqueKeysWithValues: module.parameters().flattened())
        eval(flat.values.map { $0 })
        try MLX.save(arrays: flat, url: url)
    }

    private func castModule(_ module: Module, to dtype: DType) throws {
        let castDict = Dictionary(uniqueKeysWithValues: module.parameters().flattened().map { ($0.0, $0.1.asType(dtype)) })
        try module.update(parameters: ModuleParameters.unflattened(castDict), verify: .none)
        eval(module.parameters())
    }
}
