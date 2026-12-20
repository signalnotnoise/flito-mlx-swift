import Foundation
import MLX

/// Top-level runtime namespace and generation configuration types for `FLiToRuntime`.
public enum FLiToRuntime {
    /// Semantic version of the `FLiToRuntime` Swift package.
    public static let version = "0.1.1"
}

/// Compute precision mode for generator transformer inference.
public enum FLiToPrecision: String, Sendable, Codable, CaseIterable {
    case float32
    case bfloat16
    case float16

    public var mlxDType: DType {
        switch self {
        case .float32:
            return .float32
        case .bfloat16:
            return .bfloat16
        case .float16:
            return .float16
        }
    }
}

/// Synchronous stage progress event reported during `FLiToModel.generate`.
public struct FLiToProgressEvent: Sendable, Equatable {
    public var phase: String
    public var step: Int
    public var totalSteps: Int

    public init(phase: String, step: Int, totalSteps: Int) {
        self.phase = phase
        self.step = step
        self.totalSteps = totalSteps
    }
}

/// Callback invoked synchronously at the end of each pipeline stage or solver step.
public typealias FLiToProgressHandler = @Sendable (FLiToProgressEvent) -> Void

/// Per-request generation parameters for `FLiToModel`.
public struct FLiToGenerationOptions: Sendable, Equatable {
    public var numSteps: Int?
    public var guidanceScale: Float?
    public var seed: UInt64
    public var occThreshold: Float?
    public var minOpacity: Float?
    public var precision: FLiToPrecision
    public var odeMethod: String?
    public var maxOccupiedVoxels: Int?
    public var fitMode: FLiToImageProcessor.FitMode?

    public init(
        numSteps: Int? = nil,
        guidanceScale: Float? = nil,
        seed: UInt64 = 42,
        occThreshold: Float? = nil,
        minOpacity: Float? = nil,
        precision: FLiToPrecision = .float32,
        odeMethod: String? = nil,
        maxOccupiedVoxels: Int? = nil,
        fitMode: FLiToImageProcessor.FitMode? = nil
    ) {
        self.numSteps = numSteps
        self.guidanceScale = guidanceScale
        self.seed = seed
        self.occThreshold = occThreshold
        self.minOpacity = minOpacity
        self.precision = precision
        self.odeMethod = odeMethod
        self.maxOccupiedVoxels = maxOccupiedVoxels
        self.fitMode = fitMode
    }
}

/// Outputs and stage timings from a complete FLiTo 3D Gaussian generation pass.
public struct FLiToGenerationResult {
    public let gaussians: FLiToGaussians
    public let unnormalizedLatent: MLXArray
    public let occupiedVoxelCoords: MLXArray
    public let occupiedVoxelCount: Int
    public let timingsMs: [String: Double]

    public init(
        gaussians: FLiToGaussians,
        unnormalizedLatent: MLXArray,
        occupiedVoxelCoords: MLXArray,
        occupiedVoxelCount: Int,
        timingsMs: [String: Double]
    ) {
        self.gaussians = gaussians
        self.unnormalizedLatent = unnormalizedLatent
        self.occupiedVoxelCoords = occupiedVoxelCoords
        self.occupiedVoxelCount = occupiedVoxelCount
        self.timingsMs = timingsMs
    }
}
