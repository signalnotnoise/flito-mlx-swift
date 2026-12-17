import Foundation

/// Identifies one of the released FLiTo model configurations.
public enum FLiToVariant: String, Sendable, Codable, CaseIterable {
    case oneStep = "flito_1step"
    case fourStepMFInit = "flito_4step_mfinit"
    case fourStepDMDInit = "flito_4step_dmdinit"
    case teacherFM = "flito_teacher_fm"

    /// Default number of ODE integration steps for this variant.
    public var defaultNumSteps: Int {
        switch self {
        case .oneStep:
            return 1
        case .fourStepMFInit, .fourStepDMDInit:
            return 4
        case .teacherFM:
            return 50
        }
    }
}

/// Top-level configuration for a full FLiTo image-to-3D-Gaussians pipeline.
public struct FLiToConfiguration: Sendable, Codable, Equatable {
    public var variant: FLiToVariant
    public var imageSize: Int
    public var spatialDINO: SpatialDINOv2Configuration
    public var generator: DiTGeneratorConfiguration
    public var voxelDecoder: VoxelDecoderConfiguration
    public var sparseStructureDecoder: SparseStructureDecoderConfiguration
    public var gaussianDecoder: GaussianDecoderConfiguration

    public init(
        variant: FLiToVariant = .oneStep,
        imageSize: Int = 518,
        spatialDINO: SpatialDINOv2Configuration = SpatialDINOv2Configuration(),
        generator: DiTGeneratorConfiguration = DiTGeneratorConfiguration(variant: .oneStep),
        voxelDecoder: VoxelDecoderConfiguration = VoxelDecoderConfiguration(),
        sparseStructureDecoder: SparseStructureDecoderConfiguration = SparseStructureDecoderConfiguration(),
        gaussianDecoder: GaussianDecoderConfiguration = GaussianDecoderConfiguration()
    ) {
        self.variant = variant
        self.imageSize = imageSize
        self.spatialDINO = spatialDINO
        self.generator = generator
        self.voxelDecoder = voxelDecoder
        self.sparseStructureDecoder = sparseStructureDecoder
        self.gaussianDecoder = gaussianDecoder
    }

    public init(variant: FLiToVariant) {
        self.init(
            variant: variant,
            imageSize: 518,
            spatialDINO: SpatialDINOv2Configuration(),
            generator: DiTGeneratorConfiguration(variant: variant),
            voxelDecoder: VoxelDecoderConfiguration(),
            sparseStructureDecoder: SparseStructureDecoderConfiguration(),
            gaussianDecoder: GaussianDecoderConfiguration()
        )
    }

    /// Loads a JSON configuration file from a converted FLiTo bundle directory or file URL.
    public static func load(from url: URL) throws -> FLiToConfiguration {
        let data = try Data(contentsOf: url)
        let decoder = JSONDecoder()
        return try decoder.decode(FLiToConfiguration.self, from: data)
    }

    /// Compact valid configuration for fast synthetic smoke runs and integration tests.
    public static func syntheticTiny(
        variant: FLiToVariant = .oneStep
    ) -> FLiToConfiguration {
        let dino = SpatialDINOv2Configuration(
            condWidthPx: 56,
            patchSize: 14,
            embedDim: 32,
            depth: 2,
            numHeads: 4,
            mlpRatio: 2.0,
            numRegisterTokens: 4,
            outLayerIndices: [0, 1],
            dinoNormalizeTokens: false,
            dinoNormalizeConcatTokens: true,
            dinoUseCLS: true,
            dinoUseRegisters: true,
            learnableInputTypes: ["rgb", "alpha"],
            learnableModelFirstTransformsRGB: true,
            learnableAddLayerNorm: false,
            learnableAddJointLayerNorm: false,
            appendPatchCenterPinhole: false,
            appendPatchCenterPlucker: false,
            rgbaConvDim: 32,
            concatDim: 96,
            useCameraEmbedder: false,
            cameraMode: "none",
            cameraEmbedDim: 0,
            numPaddings: 0
        )
        let genArch: DiTGeneratorConfiguration.Architecture =
            (variant == .oneStep || variant == .fourStepMFInit) ? .ditIMF : .dit
        let generator = DiTGeneratorConfiguration(
            architecture: genArch,
            numLatent: 8,
            dimLatent: 4,
            dimCondToken: 96,
            patchSize: 1,
            hasPosProj: false,
            initPosEmbDim: nil,
            latentMean: 0.0661,
            latentStd: 1.6464,
            tEps: 0.0,
            samplerType: genArch == .ditIMF ? .imf : .fm,
            odeMethod: "euler",
            defaultNumSteps: variant == .oneStep ? 1 : 2,
            defaultGuidanceScale: 1.0,
            dimHidden: 64,
            numSelfHeads: 4,
            numCrossHeads: 4,
            mlpRatio: 2.0,
            mlpType: genArch == .ditIMF ? .swiglu : .gelu,
            normType: genArch == .ditIMF ? .rmsnorm : .layernorm,
            qkNorm: true,
            qkNormEps: 1e-8,
            rmsnormEps: 1e-6,
            numSharedBlocks: 2,
            numModalityBlocks: 0,
            numModalities: 1,
            numTimeStartTokens: 2,
            numTimeEndTokens: 2,
            numTimeDeltaTokens: 2,
            numCFGScaleTokens: 0,
            numCFGStartTimeTokens: 0,
            numCFGEndTimeTokens: 0,
            useAdaLNTimeStart: false,
            useAdaLNTimeEnd: false,
            useAdaLNTimeDelta: false,
            useAdaLNCFGScale: false,
            useAdaLNCFGStartTime: false,
            useAdaLNCFGEndTime: false,
            useAdaLN: genArch == .dit,
            useCondToken: true,
            hasCrossAttn: genArch == .dit,
            fourierEmbedNumFreqs: 8,
            fourierEmbedMinFreqLog2: 0.0,
            fourierEmbedMaxFreqLog2: 12.0
        )
        let voxel = VoxelDecoderConfiguration(
            dimLatent: 4,
            resSSLatent: 4,
            dimSSLatent: 4,
            numBlocks: 1,
            dimPerceiver: 32,
            dimQKV: 32,
            numSelfAttn: 1,
            numSelfHeads: 4,
            numCrossHeads: 4,
            useRMSNorm: true,
            mlpRatio: 2.0,
            addInputLinear: true,
            dimInputLinear: 32,
            occThreshold: -10.0,
            maxCellsForGaussianDecoder: 24
        )
        let ssDecoder = SparseStructureDecoderConfiguration(
            outChannels: 1,
            latentChannels: 4,
            numResBlocks: 1,
            numResBlocksMiddle: 1,
            channels: [16, 8, 4],
            normEps: 1e-5,
            voxelResolution: 16
        )
        let gsDecoder = GaussianDecoderConfiguration(
            dimLatent: 4,
            givenPointInputs: ["xyz", "xyz_encoded"],
            numGivenMLPLayers: 1,
            perceiverDim: 32,
            perceiverNumBlocks: 1,
            perceiverNumSelfAttn: 1,
            perceiverMLPRatio: 2.0,
            crossAttnType: "global",
            selfAttnType: "localized_voxel",
            selfCellWidths: [0.5],
            maxCellsPerChunk: 64,
            numHeads: 4,
            mlpType: .swiglu,
            linearInAttnAddBias: true,
            mlpAddBias: false,
            addKVLinear: true,
            gsExpansionRatio: 2,
            gsNumOutputMLPLayers: 1,
            gsShapeOutputs: ["xyz_w", "quaternion_prenorm", "scaling_logit"],
            gsColorOutputs: ["opacity_logit", "rgb_sh"],
            regionScaling: 0.05,
            rgbSHDegree: 1,
            boundOutputRGB: false,
            fixedBoundOutputRGBBug: true,
            useUnitOpacity: false,
            opacityLogitBias: 0.1,
            opacityLogitScale: 1.0,
            scalingActivation: .sigmoid,
            scalingScalar: 0.01,
            scalingLogitBias: 0.0,
            minScaling: 0.001,
            posEncMinFreqLog2: 0,
            posEncMaxFreqLog2: 4,
            posEncNumFreqs: 8,
            posEncIncludeInput: false,
            posEncLogSampling: true,
            clampSplatOpacityMin: 0.01
        )
        return FLiToConfiguration(
            variant: variant,
            imageSize: 56,
            spatialDINO: dino,
            generator: generator,
            voxelDecoder: voxel,
            sparseStructureDecoder: ssDecoder,
            gaussianDecoder: gsDecoder
        )
    }
}

/// Configuration for `SpatialDINOv2` conditioning encoder matching `MLXSpatialDinov2`.
public struct SpatialDINOv2Configuration: Sendable, Codable, Equatable {
    public var modelName: String
    public var condWidthPx: Int
    public var patchSize: Int
    public var embedDim: Int
    public var depth: Int
    public var numHeads: Int
    public var mlpRatio: Double
    public var numRegisterTokens: Int
    public var outLayerIndices: [Int]
    public var dinoNormalizeTokens: Bool
    public var dinoNormalizeConcatTokens: Bool
    public var dinoUseCLS: Bool
    public var dinoUseRegisters: Bool
    public var learnableInputTypes: [String]
    public var learnableModelFirstTransformsRGB: Bool
    public var learnableAddLayerNorm: Bool
    public var learnableAddJointLayerNorm: Bool
    public var appendPatchCenterPinhole: Bool
    public var appendPatchCenterPlucker: Bool
    public var rgbaConvDim: Int
    public var concatDim: Int
    public var useCameraEmbedder: Bool
    public var cameraMode: String
    public var cameraEmbedDim: Int
    public var numPaddings: Int

    public init(
        modelName: String = "dinov2_vitl14_reg_rgba_4_11_17_23",
        condWidthPx: Int = 518,
        patchSize: Int = 14,
        embedDim: Int = 1024,
        depth: Int = 24,
        numHeads: Int = 16,
        mlpRatio: Double = 4.0,
        numRegisterTokens: Int = 4,
        outLayerIndices: [Int] = [4, 11, 17, 23],
        dinoNormalizeTokens: Bool = false,
        dinoNormalizeConcatTokens: Bool = true,
        dinoUseCLS: Bool = true,
        dinoUseRegisters: Bool = true,
        learnableInputTypes: [String] = ["rgb", "alpha"],
        learnableModelFirstTransformsRGB: Bool = true,
        learnableAddLayerNorm: Bool = false,
        learnableAddJointLayerNorm: Bool = false,
        appendPatchCenterPinhole: Bool = false,
        appendPatchCenterPlucker: Bool = false,
        rgbaConvDim: Int = 1024,
        concatDim: Int = 5120,
        useCameraEmbedder: Bool = false,
        cameraMode: String = "ray",
        cameraEmbedDim: Int = 0,
        numPaddings: Int = 0
    ) {
        self.modelName = modelName
        self.condWidthPx = condWidthPx
        self.patchSize = patchSize
        self.embedDim = embedDim
        self.depth = depth
        self.numHeads = numHeads
        self.mlpRatio = mlpRatio
        self.numRegisterTokens = numRegisterTokens
        self.outLayerIndices = outLayerIndices
        self.dinoNormalizeTokens = dinoNormalizeTokens
        self.dinoNormalizeConcatTokens = dinoNormalizeConcatTokens
        self.dinoUseCLS = dinoUseCLS
        self.dinoUseRegisters = dinoUseRegisters
        self.learnableInputTypes = learnableInputTypes
        self.learnableModelFirstTransformsRGB = learnableModelFirstTransformsRGB
        self.learnableAddLayerNorm = learnableAddLayerNorm
        self.learnableAddJointLayerNorm = learnableAddJointLayerNorm
        self.appendPatchCenterPinhole = appendPatchCenterPinhole
        self.appendPatchCenterPlucker = appendPatchCenterPlucker
        self.rgbaConvDim = rgbaConvDim
        self.concatDim = concatDim
        self.useCameraEmbedder = useCameraEmbedder
        self.cameraMode = cameraMode
        self.cameraEmbedDim = cameraEmbedDim
        self.numPaddings = numPaddings
    }
}

/// Configuration for FLiTo latent diffusion / flow-matching transformers (`dit_imf` and `dit`).
public struct DiTGeneratorConfiguration: Sendable, Codable, Equatable {
    public enum Architecture: String, Sendable, Codable, Equatable {
        case ditIMF = "dit_imf"
        case dit = "dit"
    }

    public enum SamplerType: String, Sendable, Codable, Equatable {
        case imf
        case fm
    }

    public enum MLPType: String, Sendable, Codable, Equatable {
        case swiglu
        case gelu
    }

    public enum NormType: String, Sendable, Codable, Equatable {
        case rmsnorm
        case layernorm
    }

    public var architecture: Architecture
    public var numLatent: Int
    public var dimLatent: Int
    public var dimCondToken: Int
    public var patchSize: Int
    public var hasPosProj: Bool
    public var initPosEmbDim: Int?
    public var latentMean: Float
    public var latentStd: Float
    public var tEps: Float
    public var samplerType: SamplerType
    public var odeMethod: String
    public var defaultNumSteps: Int
    public var defaultGuidanceScale: Float
    public var dimHidden: Int
    public var numSelfHeads: Int
    public var numCrossHeads: Int
    public var mlpRatio: Double
    public var mlpType: MLPType
    public var normType: NormType
    public var qkNorm: Bool
    public var qkNormEps: Float
    public var rmsnormEps: Float
    public var numSharedBlocks: Int
    public var numModalityBlocks: Int
    public var numModalities: Int
    public var numTimeStartTokens: Int
    public var numTimeEndTokens: Int
    public var numTimeDeltaTokens: Int
    public var numCFGScaleTokens: Int
    public var numCFGStartTimeTokens: Int
    public var numCFGEndTimeTokens: Int
    public var useAdaLNTimeStart: Bool
    public var useAdaLNTimeEnd: Bool
    public var useAdaLNTimeDelta: Bool
    public var useAdaLNCFGScale: Bool
    public var useAdaLNCFGStartTime: Bool
    public var useAdaLNCFGEndTime: Bool
    public var useAdaLN: Bool
    public var useCondToken: Bool
    public var hasCrossAttn: Bool
    public var fourierEmbedNumFreqs: Int
    public var fourierEmbedMinFreqLog2: Float
    public var fourierEmbedMaxFreqLog2: Float

    public init(
        architecture: Architecture = .ditIMF,
        numLatent: Int = 8192,
        dimLatent: Int = 32,
        dimCondToken: Int = 5120,
        patchSize: Int = 1,
        hasPosProj: Bool = false,
        initPosEmbDim: Int? = nil,
        latentMean: Float = 0.0661,
        latentStd: Float = 1.6464,
        tEps: Float = 0.0,
        samplerType: SamplerType = .imf,
        odeMethod: String = "euler",
        defaultNumSteps: Int = 1,
        defaultGuidanceScale: Float = 1.0,
        dimHidden: Int = 1536,
        numSelfHeads: Int = 24,
        numCrossHeads: Int = 24,
        mlpRatio: Double = 3.0,
        mlpType: MLPType = .swiglu,
        normType: NormType = .rmsnorm,
        qkNorm: Bool = true,
        qkNormEps: Float = 1e-8,
        rmsnormEps: Float = 1e-6,
        numSharedBlocks: Int = 30,
        numModalityBlocks: Int = 0,
        numModalities: Int = 1,
        numTimeStartTokens: Int = 32,
        numTimeEndTokens: Int = 32,
        numTimeDeltaTokens: Int = 32,
        numCFGScaleTokens: Int = 0,
        numCFGStartTimeTokens: Int = 0,
        numCFGEndTimeTokens: Int = 0,
        useAdaLNTimeStart: Bool = false,
        useAdaLNTimeEnd: Bool = false,
        useAdaLNTimeDelta: Bool = false,
        useAdaLNCFGScale: Bool = false,
        useAdaLNCFGStartTime: Bool = false,
        useAdaLNCFGEndTime: Bool = false,
        useAdaLN: Bool = false,
        useCondToken: Bool = true,
        hasCrossAttn: Bool = false,
        fourierEmbedNumFreqs: Int = 32,
        fourierEmbedMinFreqLog2: Float = 0.0,
        fourierEmbedMaxFreqLog2: Float = 12.0
    ) {
        self.architecture = architecture
        self.numLatent = numLatent
        self.dimLatent = dimLatent
        self.dimCondToken = dimCondToken
        self.patchSize = patchSize
        self.hasPosProj = hasPosProj
        self.initPosEmbDim = initPosEmbDim
        self.latentMean = latentMean
        self.latentStd = latentStd
        self.tEps = tEps
        self.samplerType = samplerType
        self.odeMethod = odeMethod
        self.defaultNumSteps = defaultNumSteps
        self.defaultGuidanceScale = defaultGuidanceScale
        self.dimHidden = dimHidden
        self.numSelfHeads = numSelfHeads
        self.numCrossHeads = numCrossHeads
        self.mlpRatio = mlpRatio
        self.mlpType = mlpType
        self.normType = normType
        self.qkNorm = qkNorm
        self.qkNormEps = qkNormEps
        self.rmsnormEps = rmsnormEps
        self.numSharedBlocks = numSharedBlocks
        self.numModalityBlocks = numModalityBlocks
        self.numModalities = numModalities
        self.numTimeStartTokens = numTimeStartTokens
        self.numTimeEndTokens = numTimeEndTokens
        self.numTimeDeltaTokens = numTimeDeltaTokens
        self.numCFGScaleTokens = numCFGScaleTokens
        self.numCFGStartTimeTokens = numCFGStartTimeTokens
        self.numCFGEndTimeTokens = numCFGEndTimeTokens
        self.useAdaLNTimeStart = useAdaLNTimeStart
        self.useAdaLNTimeEnd = useAdaLNTimeEnd
        self.useAdaLNTimeDelta = useAdaLNTimeDelta
        self.useAdaLNCFGScale = useAdaLNCFGScale
        self.useAdaLNCFGStartTime = useAdaLNCFGStartTime
        self.useAdaLNCFGEndTime = useAdaLNCFGEndTime
        self.useAdaLN = useAdaLN
        self.useCondToken = useCondToken
        self.hasCrossAttn = hasCrossAttn
        self.fourierEmbedNumFreqs = fourierEmbedNumFreqs
        self.fourierEmbedMinFreqLog2 = fourierEmbedMinFreqLog2
        self.fourierEmbedMaxFreqLog2 = fourierEmbedMaxFreqLog2
    }

    public init(variant: FLiToVariant) {
        switch variant {
        case .oneStep:
            self.init(
                architecture: .ditIMF,
                numLatent: 8192,
                dimLatent: 32,
                dimCondToken: 5120,
                latentMean: 0.0661,
                latentStd: 1.6464,
                tEps: 0.0,
                samplerType: .imf,
                odeMethod: "euler",
                defaultNumSteps: 1,
                defaultGuidanceScale: 1.0,
                dimHidden: 1536,
                numSelfHeads: 24,
                numCrossHeads: 24,
                mlpRatio: 3.0,
                mlpType: .swiglu,
                normType: .rmsnorm,
                qkNorm: true,
                qkNormEps: 1e-8,
                rmsnormEps: 1e-6,
                numSharedBlocks: 30,
                numModalityBlocks: 0,
                numModalities: 1,
                numTimeStartTokens: 32,
                numTimeEndTokens: 32,
                numTimeDeltaTokens: 32,
                useAdaLN: false,
                useCondToken: true,
                hasCrossAttn: false
            )
        case .fourStepMFInit:
            self.init(
                architecture: .ditIMF,
                numLatent: 8192,
                dimLatent: 32,
                dimCondToken: 5120,
                latentMean: 0.0661,
                latentStd: 1.6464,
                tEps: 0.0,
                samplerType: .imf,
                odeMethod: "euler",
                defaultNumSteps: 4,
                defaultGuidanceScale: 1.0,
                dimHidden: 1536,
                numSelfHeads: 24,
                numCrossHeads: 24,
                mlpRatio: 3.0,
                mlpType: .swiglu,
                normType: .rmsnorm,
                qkNorm: true,
                qkNormEps: 1e-8,
                rmsnormEps: 1e-6,
                numSharedBlocks: 30,
                numModalityBlocks: 0,
                numModalities: 1,
                numTimeStartTokens: 32,
                numTimeEndTokens: 32,
                numTimeDeltaTokens: 32,
                useAdaLN: false,
                useCondToken: true,
                hasCrossAttn: false
            )
        case .fourStepDMDInit:
            self.init(
                architecture: .dit,
                numLatent: 8192,
                dimLatent: 32,
                dimCondToken: 5120,
                latentMean: 0.0661,
                latentStd: 1.6464,
                tEps: 0.0,
                samplerType: .fm,
                odeMethod: "euler",
                defaultNumSteps: 4,
                defaultGuidanceScale: 1.0,
                dimHidden: 1536,
                numSelfHeads: 24,
                numCrossHeads: 24,
                mlpRatio: 4.0,
                mlpType: .gelu,
                normType: .layernorm,
                qkNorm: true,
                qkNormEps: 1e-8,
                rmsnormEps: 1e-6,
                numSharedBlocks: 30,
                numModalityBlocks: 0,
                numModalities: 1,
                numTimeStartTokens: 0,
                numTimeEndTokens: 0,
                numTimeDeltaTokens: 0,
                useAdaLN: true,
                useCondToken: true,
                hasCrossAttn: true
            )
        case .teacherFM:
            self.init(
                architecture: .dit,
                numLatent: 8192,
                dimLatent: 32,
                dimCondToken: 5120,
                latentMean: 0.0661,
                latentStd: 1.6464,
                tEps: 0.0,
                samplerType: .fm,
                odeMethod: "heun_0.25",
                defaultNumSteps: 50,
                defaultGuidanceScale: 7.0,
                dimHidden: 1536,
                numSelfHeads: 24,
                numCrossHeads: 24,
                mlpRatio: 4.0,
                mlpType: .gelu,
                normType: .layernorm,
                qkNorm: true,
                qkNormEps: 1e-8,
                rmsnormEps: 1e-6,
                numSharedBlocks: 30,
                numModalityBlocks: 0,
                numModalities: 1,
                numTimeStartTokens: 0,
                numTimeEndTokens: 0,
                numTimeDeltaTokens: 0,
                useAdaLN: true,
                useCondToken: true,
                hasCrossAttn: true
            )
        }
    }
}

/// Configuration for `SSLatentDecoder` predicting a 16x16x16x8 TRELLIS sparse-structure latent.
public struct VoxelDecoderConfiguration: Sendable, Codable, Equatable {
    public var dimLatent: Int
    public var resSSLatent: Int
    public var dimSSLatent: Int
    public var numBlocks: Int
    public var dimPerceiver: Int
    public var dimQKV: Int
    public var numSelfAttn: Int
    public var numSelfHeads: Int
    public var numCrossHeads: Int
    public var useRMSNorm: Bool
    public var mlpRatio: Double
    public var addInputLinear: Bool
    public var dimInputLinear: Int
    public var occThreshold: Float
    public var maxCellsForGaussianDecoder: Int?

    public init(
        dimLatent: Int = 32,
        resSSLatent: Int = 16,
        dimSSLatent: Int = 8,
        numBlocks: Int = 4,
        dimPerceiver: Int = 512,
        dimQKV: Int = 1024,
        numSelfAttn: Int = 2,
        numSelfHeads: Int = 8,
        numCrossHeads: Int = 8,
        useRMSNorm: Bool = true,
        mlpRatio: Double = 4.0,
        addInputLinear: Bool = true,
        dimInputLinear: Int = 512,
        occThreshold: Float = 0.0,
        maxCellsForGaussianDecoder: Int? = nil
    ) {
        self.dimLatent = dimLatent
        self.resSSLatent = resSSLatent
        self.dimSSLatent = dimSSLatent
        self.numBlocks = numBlocks
        self.dimPerceiver = dimPerceiver
        self.dimQKV = dimQKV
        self.numSelfAttn = numSelfAttn
        self.numSelfHeads = numSelfHeads
        self.numCrossHeads = numCrossHeads
        self.useRMSNorm = useRMSNorm
        self.mlpRatio = mlpRatio
        self.addInputLinear = addInputLinear
        self.dimInputLinear = dimInputLinear
        self.occThreshold = occThreshold
        self.maxCellsForGaussianDecoder = maxCellsForGaussianDecoder
    }
}

/// Configuration for TRELLIS `SparseStructureDecoder` (`ss_dec_conv3d_16l8_fp16`).
public struct SparseStructureDecoderConfiguration: Sendable, Codable, Equatable {
    public var outChannels: Int
    public var latentChannels: Int
    public var numResBlocks: Int
    public var numResBlocksMiddle: Int
    public var channels: [Int]
    public var normEps: Float
    public var voxelResolution: Int

    public init(
        outChannels: Int = 1,
        latentChannels: Int = 8,
        numResBlocks: Int = 2,
        numResBlocksMiddle: Int = 2,
        channels: [Int] = [512, 128, 32],
        normEps: Float = 1e-5,
        voxelResolution: Int = 64
    ) {
        self.outChannels = outChannels
        self.latentChannels = latentChannels
        self.numResBlocks = numResBlocks
        self.numResBlocksMiddle = numResBlocksMiddle
        self.channels = channels
        self.normEps = normEps
        self.voxelResolution = voxelResolution
    }
}

/// Configuration for `GaussianDecoderXv` decoding occupied voxel coordinates into 3D Gaussians.
public struct GaussianDecoderConfiguration: Sendable, Codable, Equatable {
    public enum MLPType: String, Sendable, Codable, Equatable {
        case swiglu
        case gelu
    }

    public enum ScalingActivation: String, Sendable, Codable, Equatable {
        case sigmoid
        case exp
    }

    public var dimLatent: Int
    public var givenPointInputs: [String]
    public var numGivenMLPLayers: Int
    public var perceiverDim: Int
    public var perceiverNumBlocks: Int
    public var perceiverNumSelfAttn: Int
    public var perceiverMLPRatio: Double
    public var crossAttnType: String
    public var selfAttnType: String
    public var selfCellWidths: [Float]
    public var maxCellsPerChunk: Int
    public var numHeads: Int
    public var mlpType: MLPType
    public var linearInAttnAddBias: Bool
    public var mlpAddBias: Bool
    public var addKVLinear: Bool
    public var gsExpansionRatio: Int
    public var gsNumOutputMLPLayers: Int
    public var gsShapeOutputs: [String]
    public var gsColorOutputs: [String]
    public var regionScaling: Float
    public var rgbSHDegree: Int
    public var boundOutputRGB: Bool
    public var fixedBoundOutputRGBBug: Bool
    public var useUnitOpacity: Bool
    public var opacityLogitBias: Float
    public var opacityLogitScale: Float
    public var scalingActivation: ScalingActivation
    public var scalingScalar: Float
    public var scalingLogitBias: Float
    public var minScaling: Float
    public var posEncMinFreqLog2: Int
    public var posEncMaxFreqLog2: Int
    public var posEncNumFreqs: Int
    public var posEncIncludeInput: Bool
    public var posEncLogSampling: Bool
    public var clampSplatOpacityMin: Float

    public init(
        dimLatent: Int = 32,
        givenPointInputs: [String] = ["xyz", "xyz_encoded"],
        numGivenMLPLayers: Int = 1,
        perceiverDim: Int = 512,
        perceiverNumBlocks: Int = 6,
        perceiverNumSelfAttn: Int = 2,
        perceiverMLPRatio: Double = 4.0,
        crossAttnType: String = "global",
        selfAttnType: String = "localized_voxel",
        selfCellWidths: [Float] = [0.25],
        maxCellsPerChunk: Int = 30000,
        numHeads: Int = 8,
        mlpType: MLPType = .swiglu,
        linearInAttnAddBias: Bool = true,
        mlpAddBias: Bool = false,
        addKVLinear: Bool = true,
        gsExpansionRatio: Int = 64,
        gsNumOutputMLPLayers: Int = 1,
        gsShapeOutputs: [String] = ["xyz_w", "quaternion_prenorm", "scaling_logit"],
        gsColorOutputs: [String] = ["opacity_logit", "rgb_sh"],
        regionScaling: Float = 0.05,
        rgbSHDegree: Int = 3,
        boundOutputRGB: Bool = false,
        fixedBoundOutputRGBBug: Bool = true,
        useUnitOpacity: Bool = false,
        opacityLogitBias: Float = 0.1,
        opacityLogitScale: Float = 1.0,
        scalingActivation: ScalingActivation = .sigmoid,
        scalingScalar: Float = 0.01,
        scalingLogitBias: Float = 0.0,
        minScaling: Float = 0.001,
        posEncMinFreqLog2: Int = 0,
        posEncMaxFreqLog2: Int = 12,
        posEncNumFreqs: Int = 32,
        posEncIncludeInput: Bool = false,
        posEncLogSampling: Bool = true,
        clampSplatOpacityMin: Float = 0.01
    ) {
        self.dimLatent = dimLatent
        self.givenPointInputs = givenPointInputs
        self.numGivenMLPLayers = numGivenMLPLayers
        self.perceiverDim = perceiverDim
        self.perceiverNumBlocks = perceiverNumBlocks
        self.perceiverNumSelfAttn = perceiverNumSelfAttn
        self.perceiverMLPRatio = perceiverMLPRatio
        self.crossAttnType = crossAttnType
        self.selfAttnType = selfAttnType
        self.selfCellWidths = selfCellWidths
        self.maxCellsPerChunk = maxCellsPerChunk
        self.numHeads = numHeads
        self.mlpType = mlpType
        self.linearInAttnAddBias = linearInAttnAddBias
        self.mlpAddBias = mlpAddBias
        self.addKVLinear = addKVLinear
        self.gsExpansionRatio = gsExpansionRatio
        self.gsNumOutputMLPLayers = gsNumOutputMLPLayers
        self.gsShapeOutputs = gsShapeOutputs
        self.gsColorOutputs = gsColorOutputs
        self.regionScaling = regionScaling
        self.rgbSHDegree = rgbSHDegree
        self.boundOutputRGB = boundOutputRGB
        self.fixedBoundOutputRGBBug = fixedBoundOutputRGBBug
        self.useUnitOpacity = useUnitOpacity
        self.opacityLogitBias = opacityLogitBias
        self.opacityLogitScale = opacityLogitScale
        self.scalingActivation = scalingActivation
        self.scalingScalar = scalingScalar
        self.scalingLogitBias = scalingLogitBias
        self.minScaling = minScaling
        self.posEncMinFreqLog2 = posEncMinFreqLog2
        self.posEncMaxFreqLog2 = posEncMaxFreqLog2
        self.posEncNumFreqs = posEncNumFreqs
        self.posEncIncludeInput = posEncIncludeInput
        self.posEncLogSampling = posEncLogSampling
        self.clampSplatOpacityMin = clampSplatOpacityMin
    }
}

/// Errors thrown by `FLiToRuntime` across image loading, weight loading, generation, and export.
public enum FLiToError: Error, LocalizedError, Sendable, Equatable {
    case imageLoadFailed(String)
    case imageProcessingFailed(String)
    case weightFileNotFound(String)
    case invalidConfiguration(String)
    case incompatibleWeights(String)
    case precisionMismatch(loaded: FLiToPrecision, requested: FLiToPrecision)
    case invalidInputShape(String)
    case emptyOccupancy(String)
    case exportFailed(String)

    public var errorDescription: String? {
        switch self {
        case .imageLoadFailed(let msg):
            return "Failed to load image: \(msg)"
        case .imageProcessingFailed(let msg):
            return "Failed to process image: \(msg)"
        case .weightFileNotFound(let msg):
            return "Weight file not found: \(msg)"
        case .invalidConfiguration(let msg):
            return "Invalid FLiTo configuration: \(msg)"
        case .incompatibleWeights(let msg):
            return "Incompatible FLiTo weights: \(msg)"
        case .precisionMismatch(let loaded, let requested):
            return "Requested generator precision '\(requested.rawValue)' does not match loaded precision '\(loaded.rawValue)'"
        case .invalidInputShape(let msg):
            return "Invalid input tensor shape: \(msg)"
        case .emptyOccupancy(let msg):
            return "Occupancy prediction produced zero occupied voxels: \(msg)"
        case .exportFailed(let msg):
            return "Export failed: \(msg)"
        }
    }
}
