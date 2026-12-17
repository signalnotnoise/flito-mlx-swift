import Foundation
import MLX
import MLXNN

/// Channel-last LayerNorm over the feature dimension computing normalization in Float32,
/// matching upstream TRELLIS `ChannelLayerNorm32`.
public final class Norm3d: Module, UnaryLayer {
    public let channels: Int
    public let eps: Float

    @ParameterInfo(key: "weight") public var weight: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray

    public init(channels: Int, eps: Float = 1e-5) {
        self.channels = channels
        self.eps = eps
        self._weight.wrappedValue = MLXArray.ones([channels])
        self._bias.wrappedValue = MLXArray.zeros([channels])
        super.init()
    }

    public func callAsFunction(_ xNDHWC: MLXArray) -> MLXArray {
        let xF32 = xNDHWC.asType(.float32)
        let out = MLXFast.layerNorm(
            xF32,
            weight: weight.asType(.float32),
            bias: bias.asType(.float32),
            eps: eps
        )
        return out.asType(xNDHWC.dtype)
    }
}

/// Depth-to-space 3D pixel shuffle for NDHWC tensors:
/// `[N, D, H, W, C * scale^3] -> [N, D * scale, H * scale, W * scale, C]`.
public func pixelShuffle3d(_ xNDHWC: MLXArray, scale: Int = 2) -> MLXArray {
    let n = xNDHWC.shape[0]
    let d = xNDHWC.shape[1]
    let h = xNDHWC.shape[2]
    let w = xNDHWC.shape[3]
    let cTotal = xNDHWC.shape[4]
    let scaleCubed = scale * scale * scale
    precondition(cTotal % scaleCubed == 0, "Channel count (\(cTotal)) must be divisible by scale^3 (\(scaleCubed))")
    let c = cTotal / scaleCubed
    return xNDHWC
        .reshaped([n, d, h, w, c, scale, scale, scale])
        .transposed(0, 1, 5, 2, 6, 3, 7, 4)
        .reshaped([n, d * scale, h * scale, w * scale, c])
}

/// Block inside TRELLIS `SparseStructureDecoder` supporting both residual and 3D pixel-shuffle upsample stages
/// while preserving 1:1 `blocks.<i>.*` state-dict parameter names.
public final class SparseStructureBlock: Module, UnaryLayer {
    public enum Kind: Sendable {
        case residual(inChannels: Int, outChannels: Int)
        case upsample(scale: Int)
    }

    public let kind: Kind

    @ModuleInfo(key: "norm1") public var norm1: Norm3d?
    @ModuleInfo(key: "conv1") public var conv1: Conv3d?
    @ModuleInfo(key: "norm2") public var norm2: Norm3d?
    @ModuleInfo(key: "conv2") public var conv2: Conv3d?
    @ModuleInfo(key: "skip_connection") public var skipConnection: Conv3d?
    @ModuleInfo(key: "conv") public var conv: Conv3d?

    public init(
        kind: Kind,
        normEps: Float = 1e-5
    ) {
        self.kind = kind
        switch kind {
        case .residual(let inC, let outC):
            self._norm1.wrappedValue = Norm3d(channels: inC, eps: normEps)
            self._conv1.wrappedValue = Conv3d(
                inputChannels: inC,
                outputChannels: outC,
                kernelSize: IntOrTriple(3),
                stride: 1,
                padding: IntOrTriple(1),
                bias: true
            )
            self._norm2.wrappedValue = Norm3d(channels: outC, eps: normEps)
            self._conv2.wrappedValue = Conv3d(
                inputChannels: outC,
                outputChannels: outC,
                kernelSize: IntOrTriple(3),
                stride: 1,
                padding: IntOrTriple(1),
                bias: true
            )
            self._skipConnection.wrappedValue = (inC == outC)
                ? nil
                : Conv3d(
                    inputChannels: inC,
                    outputChannels: outC,
                    kernelSize: IntOrTriple(1),
                    stride: 1,
                    padding: 0,
                    bias: true
                )
            self._conv.wrappedValue = nil

        case .upsample:
            preconditionFailure("Use init(upsampleInChannels:outChannels:scale:) for upsample blocks")
        }
        super.init()
    }

    public init(upsampleInChannels: Int, outChannels: Int, scale: Int = 2) {
        self.kind = .upsample(scale: scale)
        self._norm1.wrappedValue = nil
        self._conv1.wrappedValue = nil
        self._norm2.wrappedValue = nil
        self._conv2.wrappedValue = nil
        self._skipConnection.wrappedValue = nil
        self._conv.wrappedValue = Conv3d(
            inputChannels: upsampleInChannels,
            outputChannels: outChannels * scale * scale * scale,
            kernelSize: IntOrTriple(3),
            stride: 1,
            padding: IntOrTriple(1),
            bias: true
        )
        super.init()
    }

    public func callAsFunction(_ xNDHWC: MLXArray) -> MLXArray {
        switch kind {
        case .residual:
            var h = conv1!(MLXNN.silu(norm1!(xNDHWC)))
            h = conv2!(MLXNN.silu(norm2!(h)))
            let residual = skipConnection?(xNDHWC) ?? xNDHWC
            return residual + h
        case .upsample(let scale):
            return pixelShuffle3d(conv!(xNDHWC), scale: scale)
        }
    }
}

/// Upstream TRELLIS `SparseStructureDecoder` (`ss_dec_conv3d_16l8_fp16`) running in NDHWC layout.
///
/// Decodes `[B, 16, 16, 16, 8]` latents into `[B, 64, 64, 64, 1]` occupancy logits.
public final class SparseStructureDecoder: Module {
    public let config: SparseStructureDecoderConfiguration

    @ModuleInfo(key: "input_layer") public var inputLayer: Conv3d
    @ModuleInfo(key: "middle_block") public var middleBlock: [SparseStructureBlock]
    @ModuleInfo(key: "blocks") public var blocks: [SparseStructureBlock]
    @ModuleInfo(key: "out_norm") public var outNorm: Norm3d
    @ModuleInfo(key: "out_conv") public var outConv: Conv3d

    public init(config: SparseStructureDecoderConfiguration = SparseStructureDecoderConfiguration()) {
        self.config = config
        precondition(!config.channels.isEmpty, "SparseStructureDecoder channels must not be empty")

        let c0 = config.channels[0]
        self._inputLayer.wrappedValue = Conv3d(
            inputChannels: config.latentChannels,
            outputChannels: c0,
            kernelSize: IntOrTriple(3),
            stride: 1,
            padding: IntOrTriple(1),
            bias: true
        )

        self._middleBlock.wrappedValue = (0..<config.numResBlocksMiddle).map { _ in
            SparseStructureBlock(kind: .residual(inChannels: c0, outChannels: c0), normEps: config.normEps)
        }

        var stageBlocks: [SparseStructureBlock] = []
        for (stageIdx, ch) in config.channels.enumerated() {
            for _ in 0..<config.numResBlocks {
                stageBlocks.append(
                    SparseStructureBlock(kind: .residual(inChannels: ch, outChannels: ch), normEps: config.normEps)
                )
            }
            if stageIdx < config.channels.count - 1 {
                let nextCh = config.channels[stageIdx + 1]
                stageBlocks.append(SparseStructureBlock(upsampleInChannels: ch, outChannels: nextCh, scale: 2))
            }
        }
        self._blocks.wrappedValue = stageBlocks

        let lastCh = config.channels[config.channels.count - 1]
        self._outNorm.wrappedValue = Norm3d(channels: lastCh, eps: config.normEps)
        self._outConv.wrappedValue = Conv3d(
            inputChannels: lastCh,
            outputChannels: config.outChannels,
            kernelSize: IntOrTriple(3),
            stride: 1,
            padding: IntOrTriple(1),
            bias: true
        )
        super.init()
    }

    /// Returns occupancy logits in NDHWC `[B, resOut, resOut, resOut, outChannels]`.
    public func callAsFunction(_ ssLatentNDHWC: MLXArray) -> MLXArray {
        var h = inputLayer(ssLatentNDHWC)
        for block in middleBlock {
            h = block(h)
        }
        for block in blocks {
            h = block(h)
        }
        return outConv(MLXNN.silu(outNorm(h)))
    }

    /// Extracts occupied voxel center coordinates in `[-1, 1]^3` for each batch item.
    ///
    /// Matches `lito_trainer.inference_init_coords_for_decoder`:
    /// permutes NDHWC `[B, D(z), H(y), W(x), 1]` to `(B, x, y, z)`, iterates `i` (x) slowest,
    /// `j` (y) middle, `k` (z) fastest, and computes `xyz = ([i, j, k] + 0.5) * (2.0 / res) - 1.0`.
    public static func extractOccupiedCoordinates(
        logitsNDHWC: MLXArray,
        threshold: Float = 0.0,
        maxCells: Int? = nil
    ) throws -> [MLXArray] {
        let b = logitsNDHWC.shape[0]
        let r = logitsNDHWC.shape[1]
        precondition(logitsNDHWC.shape[2] == r && logitsNDHWC.shape[3] == r, "Expected cubic voxel volume")

        let xFirst = logitsNDHWC.transposed(0, 3, 2, 1, 4).asType(.float32)
        eval(xFirst)

        let cellWidth: Float = 2.0 / Float(r)
        let voxelCountPerBatch = r * r * r
        let flatValues = xFirst.reshaped([b * voxelCountPerBatch]).asArray(Float.self)

        var results: [MLXArray] = []
        results.reserveCapacity(b)

        for batchIdx in 0..<b {
            let base = batchIdx * voxelCountPerBatch
            var candidates: [(flatOffset: Int, logit: Float, x: Int, y: Int, z: Int)] = []

            for i in 0..<r {
                let xOff = base + i * r * r
                for j in 0..<r {
                    let yOff = xOff + j * r
                    for k in 0..<r {
                        let idx = yOff + k
                        let val = flatValues[idx]
                        if val > threshold {
                            candidates.append((idx, val, i, j, k))
                        }
                    }
                }
            }

            guard !candidates.isEmpty else {
                throw FLiToError.emptyOccupancy(
                    "Batch \(batchIdx) has 0 occupied voxels above threshold \(threshold)"
                )
            }

            let chosen: [(flatOffset: Int, logit: Float, x: Int, y: Int, z: Int)]
            if let maxCells, maxCells > 0, candidates.count > maxCells {
                let topSorted = candidates.sorted { $0.logit > $1.logit }.prefix(maxCells)
                chosen = topSorted.sorted { $0.flatOffset < $1.flatOffset }
            } else {
                chosen = candidates
            }

            var coords = [Float](repeating: 0, count: chosen.count * 3)
            for (idx, cell) in chosen.enumerated() {
                let off = idx * 3
                coords[off + 0] = (Float(cell.x) + 0.5) * cellWidth - 1.0
                coords[off + 1] = (Float(cell.y) + 0.5) * cellWidth - 1.0
                coords[off + 2] = (Float(cell.z) + 0.5) * cellWidth - 1.0
            }
            results.append(MLXArray(coords, [chosen.count, 3]))
        }

        return results
    }
}
