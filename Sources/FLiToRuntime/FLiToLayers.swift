import Foundation
import MLX
import MLXNN

/// Shared non-linear activation helpers matching FLiTo's exact vs. tanh-approximate GELU conventions.
public enum FLiToActivations {
    /// Exact error-function GELU used in DINOv2 ViT blocks.
    public static func geluExact(_ x: MLXArray) -> MLXArray {
        MLXNN.gelu(x)
    }

    /// Tanh-approximate GELU matching PyTorch `nn.GELU(approximate="tanh")` in DiT and decoders.
    public static func geluApproximate(_ x: MLXArray) -> MLXArray {
        MLXNN.geluApproximate(x)
    }
}

/// Adaptive feature modulation helpers (`x * (1 + scale) + shift`).
public enum FLiToModulation {
    /// Modulates `[B, N, D]` using `shift` and `scale` shaped `[B, D]` or `[B, 1, D]`.
    public static func modulate(
        _ x: MLXArray,
        shift: MLXArray,
        scale: MLXArray
    ) -> MLXArray {
        let s = shift.ndim == 2 && x.ndim == 3 ? shift.expandedDimensions(axis: 1) : shift
        let sc = scale.ndim == 2 && x.ndim == 3 ? scale.expandedDimensions(axis: 1) : scale
        return x * (1 + sc) + s
    }
}

/// Root mean square layer normalization computing variance and scale in Float32 for stability.
///
/// Parameter name matches `lito.models.layers.RMSNorm` and `lito.mlx.models.layers.RMSNorm` (`scale`).
public final class FLiToRMSNorm: Module, UnaryLayer {
    public let dimensions: Int
    public let eps: Float
    public let elementwiseAffine: Bool

    @ParameterInfo(key: "scale") public var scale: MLXArray?
    @ParameterInfo(key: "bias") public var bias: MLXArray?

    public init(
        dimensions: Int,
        eps: Float = 1e-8,
        elementwiseAffine: Bool = true,
        hasBias: Bool = false
    ) {
        self.dimensions = dimensions
        self.eps = eps
        self.elementwiseAffine = elementwiseAffine
        self._scale.wrappedValue = elementwiseAffine ? MLXArray.ones([dimensions]) : nil
        self._bias.wrappedValue = (elementwiseAffine && hasBias) ? MLXArray.zeros([dimensions]) : nil
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xF32 = x.asType(.float32)
        let xNormed = xF32 * rsqrt(mean(xF32 * xF32, axis: -1, keepDims: true) + eps)
        var y = xNormed
        if let scale {
            y = scale.asType(.float32) * y
        }
        if let bias {
            y = y + bias.asType(.float32)
        }
        return y.asType(x.dtype)
    }
}

/// Unified LayerNorm / RMSNorm wrapper whose parameter keys remain directly `scale` (RMSNorm)
/// or `weight`/`bias` (LayerNorm).
public final class BlockNorm: Module, UnaryLayer {
    public let kind: DiTGeneratorConfiguration.NormType
    public let dimensions: Int
    public let eps: Float
    public let elementwiseAffine: Bool

    @ParameterInfo(key: "scale") public var scale: MLXArray?
    @ParameterInfo(key: "weight") public var weight: MLXArray?
    @ParameterInfo(key: "bias") public var bias: MLXArray?

    public init(
        kind: DiTGeneratorConfiguration.NormType,
        dimensions: Int,
        eps: Float = 1e-6,
        elementwiseAffine: Bool = true,
        hasBias: Bool = true
    ) {
        self.kind = kind
        self.dimensions = dimensions
        self.eps = eps
        self.elementwiseAffine = elementwiseAffine

        switch (kind, elementwiseAffine) {
        case (.rmsnorm, true):
            self._scale.wrappedValue = MLXArray.ones([dimensions])
            self._weight.wrappedValue = nil
            self._bias.wrappedValue = nil
        case (.layernorm, true):
            self._scale.wrappedValue = nil
            self._weight.wrappedValue = MLXArray.ones([dimensions])
            self._bias.wrappedValue = hasBias ? MLXArray.zeros([dimensions]) : nil
        case (_, false):
            self._scale.wrappedValue = nil
            self._weight.wrappedValue = nil
            self._bias.wrappedValue = nil
        }
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        switch kind {
        case .rmsnorm:
            let xF32 = x.asType(.float32)
            let normed = xF32 * rsqrt(mean(xF32 * xF32, axis: -1, keepDims: true) + eps)
            let scaled = scale.map { $0.asType(.float32) * normed } ?? normed
            return scaled.asType(x.dtype)
        case .layernorm:
            return MLXFast.layerNorm(x, weight: weight, bias: bias, eps: eps)
        }
    }
}

/// Multi-frequency sinusoidal positional embedder (`FourierEmbed`).
///
/// Matches `lito.mlx.models.layers.FourierEmbed`:
/// `[x (if includeInput), sin(x[..., None] * freqBands).flat, cos(x[..., None] * freqBands).flat]`.
public struct FourierEmbed: Sendable {
    public let dimPos: Int
    public let includeInput: Bool
    public let minFreqLog2: Float
    public let maxFreqLog2: Float
    public let numFreqs: Int
    public let logSampling: Bool
    public let dimOut: Int

    private let freqBandValues: [Float]

    public init(
        dimPos: Int = 3,
        includeInput: Bool = false,
        minFreqLog2: Float = 0.0,
        maxFreqLog2: Float = 12.0,
        numFreqs: Int = 32,
        logSampling: Bool = true
    ) {
        self.dimPos = dimPos
        self.includeInput = includeInput
        self.minFreqLog2 = minFreqLog2
        self.maxFreqLog2 = maxFreqLog2
        self.numFreqs = numFreqs
        self.logSampling = logSampling
        self.dimOut = (includeInput ? dimPos : 0) + dimPos * numFreqs * 2

        let steps: [Float]
        if numFreqs <= 1 {
            steps = [minFreqLog2]
        } else {
            steps = (0..<numFreqs).map { i in
                minFreqLog2 + (maxFreqLog2 - minFreqLog2) * Float(i) / Float(numFreqs - 1)
            }
        }
        if logSampling {
            self.freqBandValues = steps.map { powf(2.0, $0) }
        } else {
            let low = powf(2.0, minFreqLog2)
            let high = powf(2.0, maxFreqLog2)
            if numFreqs <= 1 {
                self.freqBandValues = [low]
            } else {
                self.freqBandValues = (0..<numFreqs).map { i in
                    low + (high - low) * Float(i) / Float(numFreqs - 1)
                }
            }
        }
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let prefixShape = Array(x.shape.dropLast())
        let flatDim = dimPos * numFreqs
        let xF32 = x.asType(.float32)
        let freqBands = MLXArray(freqBandValues, [max(numFreqs, 1)]).asType(.float32)
        let posExpanded = xF32.expandedDimensions(axis: -1) * freqBands
        let sinFlat = MLX.sin(posExpanded).reshaped(prefixShape + [flatDim]).asType(x.dtype)
        let cosFlat = MLX.cos(posExpanded).reshaped(prefixShape + [flatDim]).asType(x.dtype)

        if includeInput {
            return concatenated([x, sinFlat, cosFlat], axis: -1)
        }
        return concatenated([sinFlat, cosFlat], axis: -1)
    }
}

/// DiT-IMF sinusoidal timestep embedder (`mlp_linear1` -> SiLU -> `mlp_linear2`).
public final class SinusoidalEmbedder: Module {
    public let hiddenSize: Int
    public let frequencyEmbeddingSize: Int
    public let maxPeriod: Float

    @ModuleInfo(key: "mlp_linear1") public var mlpLinear1: Linear
    @ModuleInfo(key: "mlp_linear2") public var mlpLinear2: Linear

    public init(
        hiddenSize: Int,
        frequencyEmbeddingSize: Int = 256,
        maxPeriod: Float = 10000.0
    ) {
        self.hiddenSize = hiddenSize
        self.frequencyEmbeddingSize = frequencyEmbeddingSize
        self.maxPeriod = maxPeriod
        self._mlpLinear1.wrappedValue = Linear(frequencyEmbeddingSize, hiddenSize, bias: true)
        self._mlpLinear2.wrappedValue = Linear(hiddenSize, hiddenSize, bias: true)
        super.init()
    }

    /// Encodes 1D timesteps `[B]` into `[B, dim]` sinusoidal embeddings (`[cos, sin]`).
    public static func timestepEmbedding(
        _ t: MLXArray,
        dim: Int,
        maxPeriod: Float = 10000.0
    ) -> MLXArray {
        let t1D = t.ndim == 2 ? t.squeezed(axis: -1) : t
        let half = dim / 2
        let denom = Float(max(half, 1))
        let freqs = MLX.exp(
            -logf(maxPeriod) * MLXArray(Array(0..<half)).asType(.float32) / denom
        )
        let args = t1D.asType(.float32).expandedDimensions(axis: -1) * freqs.expandedDimensions(axis: 0)
        var embedding = concatenated([MLX.cos(args), MLX.sin(args)], axis: -1)
        if dim % 2 == 1 {
            embedding = concatenated(
                [embedding, MLXArray.zeros([t1D.shape[0], 1], dtype: .float32)],
                axis: -1
            )
        }
        return embedding
    }

    public func callAsFunction(_ t: MLXArray) -> MLXArray {
        let emb = Self.timestepEmbedding(t, dim: frequencyEmbeddingSize, maxPeriod: maxPeriod)
            .asType(mlpLinear1.weight.dtype)
        return mlpLinear2(MLXNN.silu(mlpLinear1(emb)))
    }
}

/// Per-channel learnable LayerScale (`gamma`), used in DINOv2 ViT residual branches.
public final class LayerScale: Module, UnaryLayer {
    @ParameterInfo(key: "gamma") public var gamma: MLXArray

    public init(dimensions: Int, initValue: Float = 1e-5) {
        self._gamma.wrappedValue = MLXArray.full([dimensions], values: MLXArray(initValue))
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        x * gamma
    }
}

/// Standard two-layer GELU MLP (`fc1`, `fc2`).
public final class GELUMLP: Module, UnaryLayer {
    public let approximate: Bool

    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "fc2") public var fc2: Linear

    public init(
        inFeatures: Int,
        hiddenFeatures: Int,
        outFeatures: Int? = nil,
        bias: Bool = true,
        approximate: Bool = true
    ) {
        let outDim = outFeatures ?? inFeatures
        self.approximate = approximate
        self._fc1.wrappedValue = Linear(inFeatures, hiddenFeatures, bias: bias)
        self._fc2.wrappedValue = Linear(hiddenFeatures, outDim, bias: bias)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = approximate ? FLiToActivations.geluApproximate(fc1(x)) : FLiToActivations.geluExact(fc1(x))
        return fc2(h)
    }
}

/// SwiGLU MLP used in `DiT` / `MultiHeadFullSelfDiffusionTransformer` (`w2(silu(w1(x)) * w3(x))`).
public final class DiTSwiGLUMLP: Module, UnaryLayer {
    @ModuleInfo(key: "w1") public var w1: Linear
    @ModuleInfo(key: "w2") public var w2: Linear
    @ModuleInfo(key: "w3") public var w3: Linear

    public init(
        dimensions: Int,
        hiddenDimensions: Int,
        multipleOf: Int = 256,
        w2Bias: Bool = true
    ) {
        let scaled = (2 * hiddenDimensions) / 3
        let aligned = multipleOf * ((scaled + multipleOf - 1) / multipleOf)
        self._w1.wrappedValue = Linear(dimensions, aligned, bias: false)
        self._w2.wrappedValue = Linear(aligned, dimensions, bias: w2Bias)
        self._w3.wrappedValue = Linear(dimensions, aligned, bias: false)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(MLXNN.silu(w1(x)) * w3(x))
    }
}

/// SwiGLU MLP used in `GaussianDecoderXv` and Perceiver blocks (`w3(silu(w1(x)) * w2(x))`).
public final class SPointSwiGLUMLP: Module, UnaryLayer {
    @ModuleInfo(key: "w1") public var w1: Linear
    @ModuleInfo(key: "w2") public var w2: Linear
    @ModuleInfo(key: "w3") public var w3: Linear

    public init(
        inFeatures: Int,
        hiddenFeatures: Int,
        outFeatures: Int? = nil,
        bias: Bool = false
    ) {
        let outDim = outFeatures ?? inFeatures
        self._w1.wrappedValue = Linear(inFeatures, hiddenFeatures, bias: bias)
        self._w2.wrappedValue = Linear(inFeatures, hiddenFeatures, bias: bias)
        self._w3.wrappedValue = Linear(hiddenFeatures, outDim, bias: bias)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        w3(MLXNN.silu(w1(x)) * w2(x))
    }
}

/// Multi-head self-attention with fused `linear_qkv` and optional full-width `rmsnorm_q` / `rmsnorm_k`.
public final class FLiToSelfAttention: Module {
    public let dimIn: Int
    public let dimQKV: Int
    public let numHeads: Int
    public let dimHead: Int
    public let useRMSNorm: Bool

    @ModuleInfo(key: "linear_qkv") public var linearQKV: Linear
    @ModuleInfo(key: "linear_out") public var linearOut: Linear
    @ModuleInfo(key: "rmsnorm_q") public var rmsnormQ: FLiToRMSNorm?
    @ModuleInfo(key: "rmsnorm_k") public var rmsnormK: FLiToRMSNorm?

    public init(
        dimIn: Int,
        dimQKV: Int,
        numHeads: Int,
        useRMSNorm: Bool = true,
        addBias: Bool = true,
        rmsnormEps: Float = 1e-8
    ) {
        precondition(dimQKV % numHeads == 0, "dimQKV (\(dimQKV)) must be divisible by numHeads (\(numHeads))")
        self.dimIn = dimIn
        self.dimQKV = dimQKV
        self.numHeads = numHeads
        self.dimHead = dimQKV / numHeads
        self.useRMSNorm = useRMSNorm

        self._linearQKV.wrappedValue = Linear(dimIn, 3 * dimQKV, bias: addBias)
        self._linearOut.wrappedValue = Linear(dimQKV, dimIn, bias: addBias)
        if useRMSNorm {
            self._rmsnormQ.wrappedValue = FLiToRMSNorm(dimensions: dimQKV, eps: rmsnormEps)
            self._rmsnormK.wrappedValue = FLiToRMSNorm(dimensions: dimQKV, eps: rmsnormEps)
        } else {
            self._rmsnormQ.wrappedValue = nil
            self._rmsnormK.wrappedValue = nil
        }
        super.init()
    }

    public func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode = .none
    ) -> MLXArray {
        let b = x.shape[0]
        let n = x.shape[1]

        let qkv = linearQKV(x)
        let parts = qkv.split(parts: 3, axis: -1)
        var q = parts[0]
        var k = parts[1]
        let v = parts[2]

        if let rmsnormQ, let rmsnormK {
            q = rmsnormQ(q)
            k = rmsnormK(k)
        }

        let qH = q.reshaped([b, n, numHeads, dimHead]).transposed(0, 2, 1, 3)
        let kH = k.reshaped([b, n, numHeads, dimHead]).transposed(0, 2, 1, 3)
        let vH = v.reshaped([b, n, numHeads, dimHead]).transposed(0, 2, 1, 3)

        let scale = 1.0 / sqrtf(Float(dimHead))
        let outH = MLXFast.scaledDotProductAttention(
            queries: qH,
            keys: kH,
            values: vH,
            scale: scale,
            mask: mask
        )
        let out = outH.transposed(0, 2, 1, 3).reshaped([b, n, dimQKV])
        return linearOut(out)
    }
}

/// Multi-head cross-attention with pre-LayerNorms (`layernorm_q`, `layernorm_kv`) and optional Q/K RMSNorm.
public final class FLiToCrossAttention: Module {
    public let dimQ: Int
    public let dimKV: Int
    public let dimQKV: Int
    public let numHeads: Int
    public let dimHead: Int
    public let useRMSNorm: Bool
    public let usePreLayerNorm: Bool

    @ModuleInfo(key: "layernorm_q") public var layernormQ: LayerNorm?
    @ModuleInfo(key: "layernorm_kv") public var layernormKV: LayerNorm?
    @ModuleInfo(key: "linear_q") public var linearQ: Linear
    @ModuleInfo(key: "linear_kv") public var linearKV: Linear
    @ModuleInfo(key: "linear_out") public var linearOut: Linear
    @ModuleInfo(key: "rmsnorm_q") public var rmsnormQ: FLiToRMSNorm?
    @ModuleInfo(key: "rmsnorm_k") public var rmsnormK: FLiToRMSNorm?

    public init(
        dimQ: Int,
        dimKV: Int,
        dimQKV: Int,
        numHeads: Int,
        useRMSNorm: Bool = true,
        addBias: Bool = true,
        usePreLayerNorm: Bool = true,
        rmsnormEps: Float = 1e-8,
        layerNormEps: Float = 1e-5
    ) {
        precondition(dimQKV % numHeads == 0, "dimQKV (\(dimQKV)) must be divisible by numHeads (\(numHeads))")
        self.dimQ = dimQ
        self.dimKV = dimKV
        self.dimQKV = dimQKV
        self.numHeads = numHeads
        self.dimHead = dimQKV / numHeads
        self.useRMSNorm = useRMSNorm
        self.usePreLayerNorm = usePreLayerNorm

        if usePreLayerNorm {
            self._layernormQ.wrappedValue = LayerNorm(dimensions: dimQ, eps: layerNormEps, affine: true, bias: true)
            self._layernormKV.wrappedValue = LayerNorm(dimensions: dimKV, eps: layerNormEps, affine: true, bias: true)
        } else {
            self._layernormQ.wrappedValue = nil
            self._layernormKV.wrappedValue = nil
        }

        self._linearQ.wrappedValue = Linear(dimQ, dimQKV, bias: addBias)
        self._linearKV.wrappedValue = Linear(dimKV, 2 * dimQKV, bias: addBias)
        self._linearOut.wrappedValue = Linear(dimQKV, dimQ, bias: addBias)

        if useRMSNorm {
            self._rmsnormQ.wrappedValue = FLiToRMSNorm(dimensions: dimQKV, eps: rmsnormEps)
            self._rmsnormK.wrappedValue = FLiToRMSNorm(dimensions: dimQKV, eps: rmsnormEps)
        } else {
            self._rmsnormQ.wrappedValue = nil
            self._rmsnormK.wrappedValue = nil
        }
        super.init()
    }

    public func callAsFunction(
        query: MLXArray,
        keyValue: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode = .none
    ) -> MLXArray {
        let b = query.shape[0]
        let n = query.shape[1]
        let m = keyValue.shape[1]

        let qIn = layernormQ?(query) ?? query
        let kvIn = layernormKV?(keyValue) ?? keyValue

        var q = linearQ(qIn)
        let kv = linearKV(kvIn).split(parts: 2, axis: -1)
        var k = kv[0]
        let v = kv[1]

        if let rmsnormQ, let rmsnormK {
            q = rmsnormQ(q)
            k = rmsnormK(k)
        }

        let qH = q.reshaped([b, n, numHeads, dimHead]).transposed(0, 2, 1, 3)
        let kH = k.reshaped([b, m, numHeads, dimHead]).transposed(0, 2, 1, 3)
        let vH = v.reshaped([b, m, numHeads, dimHead]).transposed(0, 2, 1, 3)

        let scale = 1.0 / sqrtf(Float(dimHead))
        let outH = MLXFast.scaledDotProductAttention(
            queries: qH,
            keys: kH,
            values: vH,
            scale: scale,
            mask: mask
        )
        let out = outH.transposed(0, 2, 1, 3).reshaped([b, n, dimQKV])
        return linearOut(out)
    }
}

/// Final projection layer with LayerNorm and optional AdaLN conditioning (`FinalLayer`).
public final class FLiToFinalLayer: Module {
    public let dimInput: Int
    public let dimOutput: Int
    public let dimCondFeature: Int

    @ModuleInfo(key: "norm_final") public var normFinal: LayerNorm
    @ModuleInfo(key: "adaLN_linear1") public var adaLNLinear1: Linear?
    @ModuleInfo(key: "adaLN_linear2") public var adaLNLinear2: Linear?
    @ModuleInfo(key: "linear") public var linear: Linear

    public init(
        dimInput: Int,
        dimOutput: Int,
        dimCondFeature: Int = 0,
        eps: Float = 1e-6
    ) {
        self.dimInput = dimInput
        self.dimOutput = dimOutput
        self.dimCondFeature = dimCondFeature

        self._normFinal.wrappedValue = LayerNorm(
            dimensions: dimInput,
            eps: eps,
            affine: (dimCondFeature == 0),
            bias: (dimCondFeature == 0)
        )
        if dimCondFeature > 0 {
            self._adaLNLinear1.wrappedValue = Linear(dimCondFeature, dimCondFeature, bias: true)
            self._adaLNLinear2.wrappedValue = Linear(dimCondFeature, 2 * dimInput, bias: true)
        } else {
            self._adaLNLinear1.wrappedValue = nil
            self._adaLNLinear2.wrappedValue = nil
        }
        self._linear.wrappedValue = Linear(dimInput, dimOutput, bias: true)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, cond: MLXArray? = nil) -> MLXArray {
        var h = normFinal(x)
        if let adaLNLinear1, let adaLNLinear2, let cond {
            let mod = adaLNLinear2(MLXNN.silu(adaLNLinear1(cond)))
            let chunks = mod.split(parts: 2, axis: -1)
            h = FLiToModulation.modulate(h, shift: chunks[0], scale: chunks[1])
        }
        return linear(h)
    }
}

/// Final projection layer matching `lito.mlx.models.layers.FinalLayerWithRMSNorm`: `RMSNorm -> Linear` (no AdaLN).
public final class FLiToFinalLayerWithRMSNorm: Module, UnaryLayer {
    public let dimInput: Int
    public let dimOutput: Int

    @ModuleInfo(key: "norm") public var norm: FLiToRMSNorm
    @ModuleInfo(key: "linear") public var linear: Linear

    public init(
        dimInput: Int,
        dimOutput: Int,
        eps: Float = 1e-6
    ) {
        self.dimInput = dimInput
        self.dimOutput = dimOutput
        self._norm.wrappedValue = FLiToRMSNorm(dimensions: dimInput, eps: eps)
        self._linear.wrappedValue = Linear(dimInput, dimOutput, bias: true)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        linear(norm(x))
    }
}
