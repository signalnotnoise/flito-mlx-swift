import Foundation
import MLX
import MLXNN

/// Conditioning token embedder shared by `DiffusionTransformer` and `MultiHeadFullSelfDiffusionTransformer`.
public final class ConditionEmbedder: Module {
    public let dimCondToken: Int
    public let dimHidden: Int

    @ModuleInfo(key: "y_proj") public var yProj: GELUMLP
    @ParameterInfo(key: "y_embedding") public var yEmbedding: MLXArray

    public init(dimCondToken: Int, dimHidden: Int) {
        self.dimCondToken = dimCondToken
        self.dimHidden = dimHidden
        self._yProj.wrappedValue = GELUMLP(
            inFeatures: dimCondToken,
            hiddenFeatures: dimHidden,
            outFeatures: dimHidden,
            bias: true,
            approximate: true
        )
        self._yEmbedding.wrappedValue = MLXArray.zeros([dimCondToken])
        super.init()
    }

    public func callAsFunction(
        _ cond: MLXArray,
        condDropMask: MLXArray? = nil
    ) -> MLXArray {
        var effectiveCond = cond
        if let condDropMask {
            let b = cond.shape[0]
            let maskExpanded = condDropMask.asType(.bool).reshaped([b, 1, 1])
            let uncond = yEmbedding.reshaped([1, 1, dimCondToken]).asType(cond.dtype)
            effectiveCond = MLX.which(maskExpanded, broadcast(uncond, to: cond.shape), cond)
        }
        return yProj(effectiveCond)
    }
}

/// Polymorphic transformer block FFN supporting both SwiGLU (`w1`/`w2`/`w3`) and GELU (`fc1`/`fc2`)
/// without introducing extra wrapper nesting in parameter paths.
public final class DiTBlockFeedForward: Module, UnaryLayer {
    public let mlpType: DiTGeneratorConfiguration.MLPType
    public let approximateGELU: Bool

    @ModuleInfo(key: "w1") public var w1: Linear?
    @ModuleInfo(key: "w2") public var w2: Linear?
    @ModuleInfo(key: "w3") public var w3: Linear?
    @ModuleInfo(key: "fc1") public var fc1: Linear?
    @ModuleInfo(key: "fc2") public var fc2: Linear?

    public init(
        dimensions: Int,
        mlpRatio: Double,
        mlpType: DiTGeneratorConfiguration.MLPType,
        multipleOf: Int = 256,
        swigluW2Bias: Bool = true,
        approximateGELU: Bool = true
    ) {
        self.mlpType = mlpType
        self.approximateGELU = approximateGELU
        let rawHidden = Int(Double(dimensions) * mlpRatio)

        switch mlpType {
        case .swiglu:
            let scaled = (2 * rawHidden) / 3
            let aligned = multipleOf * ((scaled + multipleOf - 1) / multipleOf)
            self._w1.wrappedValue = Linear(dimensions, aligned, bias: false)
            self._w2.wrappedValue = Linear(aligned, dimensions, bias: swigluW2Bias)
            self._w3.wrappedValue = Linear(dimensions, aligned, bias: false)
            self._fc1.wrappedValue = nil
            self._fc2.wrappedValue = nil
        case .gelu:
            self._w1.wrappedValue = nil
            self._w2.wrappedValue = nil
            self._w3.wrappedValue = nil
            self._fc1.wrappedValue = Linear(dimensions, rawHidden, bias: true)
            self._fc2.wrappedValue = Linear(rawHidden, dimensions, bias: true)
        }
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        switch mlpType {
        case .swiglu:
            return w2!(MLXNN.silu(w1!(x)) * w3!(x))
        case .gelu:
            let h = fc1!(x)
            let act = approximateGELU ? FLiToActivations.geluApproximate(h) : FLiToActivations.geluExact(h)
            return fc2!(act)
        }
    }
}

/// Cross-attention DiT block matching `lito.mlx.models.dit.DiTBlock` (`norm1`, optional `cross_attn` + `norm2`).
public final class DiTBlock: Module {
    public let dimHidden: Int

    @ModuleInfo(key: "norm1") public var norm1: LayerNorm
    @ModuleInfo(key: "attn") public var attn: FLiToSelfAttention
    @ModuleInfo(key: "cross_attn") public var crossAttn: FLiToCrossAttention?
    @ModuleInfo(key: "norm2") public var norm2: LayerNorm?
    @ModuleInfo(key: "mlp") public var mlp: DiTBlockFeedForward
    @ParameterInfo(key: "scale_shift_table") public var scaleShiftTable: MLXArray

    public init(config: DiTGeneratorConfiguration) {
        self.dimHidden = config.dimHidden
        self._norm1.wrappedValue = LayerNorm(
            dimensions: config.dimHidden,
            eps: 1e-6,
            affine: false,
            bias: false
        )
        self._attn.wrappedValue = FLiToSelfAttention(
            dimIn: config.dimHidden,
            dimQKV: config.dimHidden,
            numHeads: config.numSelfHeads,
            useRMSNorm: config.qkNorm,
            addBias: true,
            rmsnormEps: config.qkNormEps
        )
        if config.hasCrossAttn && config.useCondToken && config.dimCondToken > 0 {
            self._crossAttn.wrappedValue = FLiToCrossAttention(
                dimQ: config.dimHidden,
                dimKV: config.dimHidden,
                dimQKV: config.dimHidden,
                numHeads: config.numCrossHeads,
                useRMSNorm: config.qkNorm,
                addBias: true,
                usePreLayerNorm: true,
                rmsnormEps: config.qkNormEps,
                layerNormEps: 1e-5
            )
            self._norm2.wrappedValue = LayerNorm(
                dimensions: config.dimHidden,
                eps: 1e-6,
                affine: false,
                bias: false
            )
        } else {
            self._crossAttn.wrappedValue = nil
            self._norm2.wrappedValue = nil
        }
        self._mlp.wrappedValue = DiTBlockFeedForward(
            dimensions: config.dimHidden,
            mlpRatio: config.mlpRatio,
            mlpType: config.mlpType,
            swigluW2Bias: true
        )
        self._scaleShiftTable.wrappedValue = MLXArray.zeros([6, config.dimHidden])
        super.init()
    }

    public func callAsFunction(
        _ x: MLXArray,
        cond: MLXArray?,
        t0: MLXArray
    ) -> MLXArray {
        let b = x.shape[0]
        let modParams = (scaleShiftTable.expandedDimensions(axis: 0) + t0.reshaped([b, 6, dimHidden]))
            .split(parts: 6, axis: 1)
        let shiftMSA = modParams[0]
        let scaleMSA = modParams[1]
        let gateMSA = modParams[2]
        let shiftMLP = modParams[3]
        let scaleMLP = modParams[4]
        let gateMLP = modParams[5]

        var h = x + gateMSA * attn(FLiToModulation.modulate(norm1(x), shift: shiftMSA, scale: scaleMSA))
        if let crossAttn, let norm2, let cond {
            h = h + crossAttn(query: h, keyValue: cond)
            h = norm2(h)
        }
        h = h + gateMLP * mlp(FLiToModulation.modulate(h, shift: shiftMLP, scale: scaleMLP))
        return h
    }
}

/// Flow-matching / DMD Diffusion Transformer (`dit`), mirroring `lito.mlx.models.dit.DiffusionTransformer`.
///
/// Used by `flito_4step_dmdinit` and `flito_teacher_fm`.
public final class DiffusionTransformer: Module {
    public let config: DiTGeneratorConfiguration
    public let numLatentPatches: Int

    private let tEmbedder: FourierEmbed

    @ModuleInfo(key: "z_proj") public var zProj: Linear
    @ModuleInfo(key: "z_proj_ln") public var zProjLN: LayerNorm
    @ModuleInfo(key: "pos_proj") public var posProj: Linear?
    @ParameterInfo(key: "pos_mtx") public var posMtx: MLXArray
    @ModuleInfo(key: "t_proj_linear1") public var tProjLinear1: Linear
    @ModuleInfo(key: "t_proj_linear2") public var tProjLinear2: Linear
    @ModuleInfo(key: "t0_proj_linear") public var t0ProjLinear: Linear
    @ModuleInfo(key: "cond_embedder") public var condEmbedder: ConditionEmbedder?
    @ModuleInfo(key: "blocks") public var blocks: [DiTBlock]
    @ModuleInfo(key: "final_layer") public var finalLayer: FLiToFinalLayer

    public init(config: DiTGeneratorConfiguration) {
        self.config = config
        let patchSize = max(config.patchSize, 1)
        precondition(config.numLatent % patchSize == 0, "numLatent must be divisible by patchSize")
        self.numLatentPatches = config.numLatent / patchSize
        let dimLatentIn = config.dimLatent * patchSize

        self.tEmbedder = FourierEmbed(
            dimPos: 1,
            includeInput: false,
            minFreqLog2: config.fourierEmbedMinFreqLog2,
            maxFreqLog2: config.fourierEmbedMaxFreqLog2,
            numFreqs: config.fourierEmbedNumFreqs,
            logSampling: true
        )

        self._zProj.wrappedValue = Linear(dimLatentIn, config.dimHidden, bias: true)
        self._zProjLN.wrappedValue = LayerNorm(dimensions: config.dimHidden, eps: 1e-6, affine: true, bias: true)

        let posDim = config.hasPosProj ? (config.initPosEmbDim ?? config.dimHidden) : config.dimHidden
        if config.hasPosProj {
            self._posProj.wrappedValue = Linear(posDim, config.dimHidden, bias: true)
        } else {
            self._posProj.wrappedValue = nil
        }
        self._posMtx.wrappedValue = MLXArray.zeros([numLatentPatches, posDim])

        self._tProjLinear1.wrappedValue = Linear(tEmbedder.dimOut, config.dimHidden, bias: true)
        self._tProjLinear2.wrappedValue = Linear(config.dimHidden, config.dimHidden, bias: true)
        self._t0ProjLinear.wrappedValue = Linear(config.dimHidden, 6 * config.dimHidden, bias: true)

        if config.useCondToken && config.dimCondToken > 0 {
            self._condEmbedder.wrappedValue = ConditionEmbedder(
                dimCondToken: config.dimCondToken,
                dimHidden: config.dimHidden
            )
        } else {
            self._condEmbedder.wrappedValue = nil
        }

        let totalBlocks = config.numSharedBlocks + config.numModalityBlocks
        self._blocks.wrappedValue = (0..<totalBlocks).map { _ in DiTBlock(config: config) }
        self._finalLayer.wrappedValue = FLiToFinalLayer(
            dimInput: config.dimHidden,
            dimOutput: config.dimLatent * patchSize,
            dimCondFeature: config.dimHidden,
            eps: 1e-6
        )
        super.init()
    }

    public func callAsFunction(
        tokens: MLXArray,
        timestep t: MLXArray,
        cond: MLXArray? = nil,
        condDropMask: MLXArray? = nil
    ) -> MLXArray {
        let tFreq = tEmbedder(t.expandedDimensions(axis: -1)).asType(tProjLinear1.weight.dtype)
        let tEmb = tProjLinear2(MLXNN.silu(tProjLinear1(tFreq)))
        let t0 = t0ProjLinear(MLXNN.silu(tEmb))

        let embeddedCond: MLXArray?
        if let condEmbedder, let cond {
            embeddedCond = condEmbedder(cond, condDropMask: condDropMask)
        } else {
            embeddedCond = nil
        }

        let patchSize = max(config.patchSize, 1)
        let latentsIn = patchSize > 1 ? patchify(tokens, patchSize: patchSize) : tokens
        var h = zProjLN(zProj(latentsIn))
        let posEmbed = posProj?(posMtx) ?? posMtx
        h = h + posEmbed.expandedDimensions(axis: 0).asType(h.dtype)

        for block in blocks {
            h = block(h, cond: embeddedCond, t0: t0)
        }

        let out = finalLayer(h, cond: tEmb)
        return patchSize > 1 ? unpatchify(out, patchSize: patchSize) : out
    }

    /// Evaluates batched classifier-free guidance when `guidanceScale != 1.0`.
    public func forwardWithCFG(
        tokens: MLXArray,
        timestep t: MLXArray,
        cond: MLXArray?,
        guidanceScale: Float
    ) -> MLXArray {
        if abs(guidanceScale - 1.0) < 1e-6 || cond == nil || condEmbedder == nil {
            return callAsFunction(tokens: tokens, timestep: t, cond: cond)
        }

        let b = tokens.shape[0]
        let doubledTokens = concatenated([tokens, tokens], axis: 0)
        let doubledT = concatenated([t, t], axis: 0)
        let doubledCond = concatenated([cond!, cond!], axis: 0)
        let dropMask = concatenated(
            [
                MLXArray.zeros([b], dtype: .bool),
                MLXArray.ones([b], dtype: .bool),
            ],
            axis: 0
        )

        let combined = callAsFunction(
            tokens: doubledTokens,
            timestep: doubledT,
            cond: doubledCond,
            condDropMask: dropMask
        )
        let parts = combined.split(parts: 2, axis: 0)
        let vCond = parts[0]
        let vUncond = parts[1]
        return vUncond + guidanceScale * (vCond - vUncond)
    }

    private func patchify(_ x: MLXArray, patchSize: Int) -> MLXArray {
        let b = x.shape[0]
        let n = x.shape[1]
        let c = x.shape[2]
        return x.reshaped([b, n / patchSize, patchSize * c])
    }

    private func unpatchify(_ x: MLXArray, patchSize: Int) -> MLXArray {
        let b = x.shape[0]
        let t = x.shape[1]
        let pc = x.shape[2]
        return x.reshaped([b, t * patchSize, pc / patchSize])
    }
}
