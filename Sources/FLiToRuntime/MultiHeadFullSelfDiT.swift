import Foundation
import MLX
import MLXNN

/// Dictionary-equivalent `Module` container for `MultiHeadFullSelfDiffusionTransformer` time/CFG embedders.
public final class IMFTimeEmbedderDict: Module {
    @ModuleInfo(key: "time_start") public var timeStart: SinusoidalEmbedder?
    @ModuleInfo(key: "time_end") public var timeEnd: SinusoidalEmbedder?
    @ModuleInfo(key: "time_delta") public var timeDelta: SinusoidalEmbedder?
    @ModuleInfo(key: "cfg_scale") public var cfgScale: SinusoidalEmbedder?
    @ModuleInfo(key: "cfg_start_time") public var cfgStartTime: SinusoidalEmbedder?
    @ModuleInfo(key: "cfg_end_time") public var cfgEndTime: SinusoidalEmbedder?

    public init(config: DiTGeneratorConfiguration) {
        let needTimeStart = config.numTimeStartTokens > 0 || config.useAdaLNTimeStart
        let needTimeEnd = config.numTimeEndTokens > 0 || config.useAdaLNTimeEnd
        let needTimeDelta = config.numTimeDeltaTokens > 0 || config.useAdaLNTimeDelta
        let needCFGScale = config.numCFGScaleTokens > 0 || config.useAdaLNCFGScale
        let needCFGStart = config.numCFGStartTimeTokens > 0 || config.useAdaLNCFGStartTime
        let needCFGEnd = config.numCFGEndTimeTokens > 0 || config.useAdaLNCFGEndTime

        self._timeStart.wrappedValue = needTimeStart
            ? SinusoidalEmbedder(hiddenSize: config.dimHidden, frequencyEmbeddingSize: 256)
            : nil
        self._timeEnd.wrappedValue = needTimeEnd
            ? SinusoidalEmbedder(hiddenSize: config.dimHidden, frequencyEmbeddingSize: 256)
            : nil
        self._timeDelta.wrappedValue = needTimeDelta
            ? SinusoidalEmbedder(hiddenSize: config.dimHidden, frequencyEmbeddingSize: 256)
            : nil
        self._cfgScale.wrappedValue = needCFGScale
            ? SinusoidalEmbedder(hiddenSize: config.dimHidden, frequencyEmbeddingSize: 256)
            : nil
        self._cfgStartTime.wrappedValue = needCFGStart
            ? SinusoidalEmbedder(hiddenSize: config.dimHidden, frequencyEmbeddingSize: 256)
            : nil
        self._cfgEndTime.wrappedValue = needCFGEnd
            ? SinusoidalEmbedder(hiddenSize: config.dimHidden, frequencyEmbeddingSize: 256)
            : nil
        super.init()
    }
}

/// Dictionary-equivalent container for `adaln_mlp_dict` storing raw `Linear` projections
/// (`silu` applied in forward, matching `lito.mlx.models.dit_imf`).
public final class IMFAdaLNMLPDict: Module {
    @ModuleInfo(key: "time_start") public var timeStart: Linear?
    @ModuleInfo(key: "time_end") public var timeEnd: Linear?
    @ModuleInfo(key: "time_delta") public var timeDelta: Linear?
    @ModuleInfo(key: "cfg_scale") public var cfgScale: Linear?
    @ModuleInfo(key: "cfg_start_time") public var cfgStartTime: Linear?
    @ModuleInfo(key: "cfg_end_time") public var cfgEndTime: Linear?

    public init(config: DiTGeneratorConfiguration) {
        self._timeStart.wrappedValue = (config.useAdaLN && config.useAdaLNTimeStart)
            ? Linear(config.dimHidden, 6 * config.dimHidden, bias: true)
            : nil
        self._timeEnd.wrappedValue = (config.useAdaLN && config.useAdaLNTimeEnd)
            ? Linear(config.dimHidden, 6 * config.dimHidden, bias: true)
            : nil
        self._timeDelta.wrappedValue = (config.useAdaLN && config.useAdaLNTimeDelta)
            ? Linear(config.dimHidden, 6 * config.dimHidden, bias: true)
            : nil
        self._cfgScale.wrappedValue = (config.useAdaLN && config.useAdaLNCFGScale)
            ? Linear(config.dimHidden, 6 * config.dimHidden, bias: true)
            : nil
        self._cfgStartTime.wrappedValue = (config.useAdaLN && config.useAdaLNCFGStartTime)
            ? Linear(config.dimHidden, 6 * config.dimHidden, bias: true)
            : nil
        self._cfgEndTime.wrappedValue = (config.useAdaLN && config.useAdaLNCFGEndTime)
            ? Linear(config.dimHidden, 6 * config.dimHidden, bias: true)
            : nil
        super.init()
    }
}

/// Wraps a per-modality list of `FullSelfDiTBlock`s so `Module` reflection traverses concrete types.
public final class ModalityBlockGroup: Module {
    @ModuleInfo(key: "blocks") public var blocks: [FullSelfDiTBlock]

    public init(count: Int, config: DiTGeneratorConfiguration) {
        self._blocks.wrappedValue = (0..<count).map { _ in FullSelfDiTBlock(config: config) }
        super.init()
    }
}

/// Joint self-attention transformer block without cross-attention (`FullSelfDiTBlock`).
public final class FullSelfDiTBlock: Module {
    public let dimHidden: Int
    public let useAdaLN: Bool

    @ModuleInfo(key: "attn") public var attn: FLiToSelfAttention
    @ModuleInfo(key: "norm1") public var norm1: BlockNorm
    @ModuleInfo(key: "norm2") public var norm2: BlockNorm
    @ParameterInfo(key: "attn_scale") public var attnScale: MLXArray
    @ParameterInfo(key: "mlp_scale") public var mlpScale: MLXArray
    @ModuleInfo(key: "mlp") public var mlp: DiTBlockFeedForward
    @ParameterInfo(key: "scale_shift_table") public var scaleShiftTable: MLXArray?

    public init(config: DiTGeneratorConfiguration) {
        self.dimHidden = config.dimHidden
        self.useAdaLN = config.useAdaLN

        self._attn.wrappedValue = FLiToSelfAttention(
            dimIn: config.dimHidden,
            dimQKV: config.dimHidden,
            numHeads: config.numSelfHeads,
            useRMSNorm: config.qkNorm,
            addBias: true,
            rmsnormEps: config.qkNormEps
        )
        self._norm1.wrappedValue = BlockNorm(
            kind: config.normType,
            dimensions: config.dimHidden,
            eps: config.rmsnormEps,
            elementwiseAffine: config.normType == .rmsnorm,
            hasBias: false
        )
        self._norm2.wrappedValue = BlockNorm(
            kind: config.normType,
            dimensions: config.dimHidden,
            eps: config.rmsnormEps,
            elementwiseAffine: config.normType == .rmsnorm,
            hasBias: false
        )
        self._attnScale.wrappedValue = MLXArray.zeros([config.dimHidden])
        self._mlpScale.wrappedValue = MLXArray.zeros([config.dimHidden])
        self._mlp.wrappedValue = DiTBlockFeedForward(
            dimensions: config.dimHidden,
            mlpRatio: config.mlpRatio,
            mlpType: config.mlpType,
            swigluW2Bias: true
        )
        self._scaleShiftTable.wrappedValue = config.useAdaLN
            ? MLXArray.zeros([6, config.dimHidden])
            : nil
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, adalnInput: MLXArray? = nil) -> MLXArray {
        let b = x.shape[0]
        if useAdaLN, let adalnInput, let scaleShiftTable {
            let parts = (scaleShiftTable.expandedDimensions(axis: 0)
                + adalnInput.reshaped([b, 6, dimHidden])).split(parts: 6, axis: 1)
            let shiftMSA = parts[0]
            let scaleMSA = parts[1]
            let gateMSA = parts[2]
            let shiftMLP = parts[3]
            let scaleMLP = parts[4]
            let gateMLP = parts[5]

            let y = (gateMSA * attnScale) * attn(FLiToModulation.modulate(norm1(x), shift: shiftMSA, scale: scaleMSA))
            let h = x + y
            return h + (gateMLP * mlpScale) * mlp(FLiToModulation.modulate(norm2(h), shift: shiftMLP, scale: scaleMLP))
        } else {
            let y = attnScale * attn(norm1(x))
            let h = x + y
            return h + mlpScale * mlp(norm2(h))
        }
    }
}

/// Multi-head full-self-attention Improved Mean Flow Diffusion Transformer (`dit_imf`).
///
/// Mirrors `lito.mlx.models.dit_imf.MultiHeadFullSelfDiffusionTransformer`:
/// concatenates `[latent_tokens, image_cond_tokens, time/cfg tokens]` jointly through `shared_blocks`,
/// followed by per-modality blocks and `FLiToFinalLayerWithRMSNorm` output projections.
public final class MultiHeadFullSelfDiffusionTransformer: Module {
    public let config: DiTGeneratorConfiguration
    public let numLatentPatches: Int
    public let totalInputCondTokens: Int
    public let useCFGScaleConditioning: Bool

    @ModuleInfo(key: "time_embedder_dict") public var timeEmbedderDict: IMFTimeEmbedderDict
    @ModuleInfo(key: "adaln_mlp_dict") public var adalnMLPDict: IMFAdaLNMLPDict?
    @ParameterInfo(key: "cond_pos_mtx") public var condPosMtx: MLXArray
    @ParameterInfo(key: "pos_mtx") public var posMtx: MLXArray
    @ModuleInfo(key: "z_proj") public var zProj: Linear
    @ModuleInfo(key: "cond_embedder") public var condEmbedder: ConditionEmbedder?
    @ModuleInfo(key: "shared_blocks") public var sharedBlocks: [FullSelfDiTBlock]
    @ModuleInfo(key: "modality_blocks") public var modalityBlocks: [ModalityBlockGroup]
    @ModuleInfo(key: "modality_final_layers") public var modalityFinalLayers: [FLiToFinalLayerWithRMSNorm]

    public init(config: DiTGeneratorConfiguration) {
        self.config = config
        let patchSize = max(config.patchSize, 1)
        precondition(config.numLatent % patchSize == 0, "numLatent must be divisible by patchSize")
        self.numLatentPatches = config.numLatent / patchSize
        let dimLatentIn = config.dimLatent * patchSize
        self.totalInputCondTokens = config.numTimeStartTokens
            + config.numTimeEndTokens
            + config.numTimeDeltaTokens
            + config.numCFGScaleTokens
            + config.numCFGStartTimeTokens
            + config.numCFGEndTimeTokens
        self.useCFGScaleConditioning = config.numCFGScaleTokens > 0 || config.useAdaLNCFGScale

        self._timeEmbedderDict.wrappedValue = IMFTimeEmbedderDict(config: config)
        let anyAdaLN = config.useAdaLN && (
            config.useAdaLNTimeStart || config.useAdaLNTimeEnd || config.useAdaLNTimeDelta
                || config.useAdaLNCFGScale || config.useAdaLNCFGStartTime || config.useAdaLNCFGEndTime
        )
        self._adalnMLPDict.wrappedValue = anyAdaLN ? IMFAdaLNMLPDict(config: config) : nil
        self._condPosMtx.wrappedValue = MLXArray.zeros([max(totalInputCondTokens, 1), config.dimHidden])
        self._posMtx.wrappedValue = MLXArray.zeros([numLatentPatches, config.dimHidden])
        self._zProj.wrappedValue = Linear(dimLatentIn, config.dimHidden, bias: true)

        if config.useCondToken && config.dimCondToken > 0 {
            self._condEmbedder.wrappedValue = ConditionEmbedder(
                dimCondToken: config.dimCondToken,
                dimHidden: config.dimHidden
            )
        } else {
            self._condEmbedder.wrappedValue = nil
        }

        self._sharedBlocks.wrappedValue = (0..<config.numSharedBlocks).map { _ in
            FullSelfDiTBlock(config: config)
        }
        if config.numModalityBlocks > 0 {
            self._modalityBlocks.wrappedValue = (0..<config.numModalities).map { _ in
                ModalityBlockGroup(count: config.numModalityBlocks, config: config)
            }
        } else {
            self._modalityBlocks.wrappedValue = []
        }
        self._modalityFinalLayers.wrappedValue = (0..<config.numModalities).map { _ in
            FLiToFinalLayerWithRMSNorm(
                dimInput: config.dimHidden,
                dimOutput: config.dimLatent * patchSize,
                eps: config.rmsnormEps
            )
        }
        super.init()
    }

    /// Runs trunk + all modality heads, returning one `[B, numLatent, dimLatent]` tensor per modality.
    public func callAsFunction(
        tokens: MLXArray,
        tStart: MLXArray,
        tEnd: MLXArray? = nil,
        cfgScale: MLXArray? = nil,
        cfgStartTime: MLXArray? = nil,
        cfgEndTime: MLXArray? = nil,
        cond: MLXArray? = nil,
        condDropMask: MLXArray? = nil
    ) -> [MLXArray] {
        let b = tokens.shape[0]
        let tEndResolved = tEnd ?? tStart
        let tDelta = tEndResolved - tStart
        let cfgRemapped = cfgScale.map { scale in
            1.0 - 1.0 / MLX.maximum(scale, MLXArray(Float(1.0), dtype: scale.dtype))
        }

        var timeTokenSegments: [MLXArray] = []
        var adalnInput: MLXArray?

        let segmentSpecs: [(SinusoidalEmbedder?, Linear?, MLXArray?, Int)] = [
            (timeEmbedderDict.timeStart, adalnMLPDict?.timeStart, tStart, config.numTimeStartTokens),
            (timeEmbedderDict.timeEnd, adalnMLPDict?.timeEnd, tEndResolved, config.numTimeEndTokens),
            (timeEmbedderDict.timeDelta, adalnMLPDict?.timeDelta, tDelta, config.numTimeDeltaTokens),
            (timeEmbedderDict.cfgScale, adalnMLPDict?.cfgScale, cfgRemapped, config.numCFGScaleTokens),
            (timeEmbedderDict.cfgStartTime, adalnMLPDict?.cfgStartTime, cfgStartTime, config.numCFGStartTimeTokens),
            (timeEmbedderDict.cfgEndTime, adalnMLPDict?.cfgEndTime, cfgEndTime, config.numCFGEndTimeTokens),
        ]

        for (embedder, adalnProj, arrOpt, numTokens) in segmentSpecs {
            guard let embedder, let arr = arrOpt else { continue }
            let timeCond = embedder(broadcast(arr, to: [b]))
            if let adalnProj {
                let mod = adalnProj(MLXNN.silu(timeCond))
                if let existing = adalnInput {
                    adalnInput = existing + mod
                } else {
                    adalnInput = mod
                }
            }
            if numTokens > 0 {
                let expanded = broadcast(
                    timeCond.expandedDimensions(axis: 1),
                    to: [b, numTokens, config.dimHidden]
                )
                timeTokenSegments.append(expanded)
            }
        }

        var seqParts: [MLXArray] = []
        let patchSize = max(config.patchSize, 1)
        let latentsIn = patchSize > 1 ? patchify(tokens, patchSize: patchSize) : tokens
        let latents = zProj(latentsIn) + posMtx.expandedDimensions(axis: 0).asType(tokens.dtype)
        seqParts.append(latents)

        if let condEmbedder, let cond {
            seqParts.append(condEmbedder(cond, condDropMask: condDropMask))
        }

        if !timeTokenSegments.isEmpty {
            var timeTokens = timeTokenSegments.count == 1
                ? timeTokenSegments[0]
                : concatenated(timeTokenSegments, axis: 1)
            timeTokens = timeTokens + condPosMtx.expandedDimensions(axis: 0).asType(timeTokens.dtype)
            seqParts.append(timeTokens)
        }

        var hidden = seqParts.count == 1 ? seqParts[0] : concatenated(seqParts, axis: 1)
        for block in sharedBlocks {
            hidden = block(hidden, adalnInput: adalnInput)
        }

        var outputs: [MLXArray] = []
        outputs.reserveCapacity(config.numModalities)
        for headIdx in 0..<config.numModalities {
            var headHidden = hidden
            if headIdx < modalityBlocks.count {
                for block in modalityBlocks[headIdx].blocks {
                    headHidden = block(headHidden, adalnInput: adalnInput)
                }
            }
            let latentSlice = headHidden[0..., 0..<numLatentPatches]
            let projOut = modalityFinalLayers[headIdx](latentSlice)
            outputs.append(patchSize > 1 ? unpatchify(projOut, patchSize: patchSize) : projOut)
        }
        return outputs
    }

    /// Evaluates the primary modality with distilled or external CFG when `guidanceScale != 1.0`.
    public func forwardWithCFG(
        tokens: MLXArray,
        tStart: MLXArray,
        tEnd: MLXArray? = nil,
        cond: MLXArray? = nil,
        guidanceScale: Float = 1.0
    ) -> MLXArray {
        if useCFGScaleConditioning {
            let b = tokens.shape[0]
            let cfgArr = MLXArray(Array(repeating: guidanceScale, count: b), [b])
            let zeroArr = MLXArray.zeros([b], dtype: .float32)
            let oneArr = MLXArray.ones([b], dtype: .float32)
            return callAsFunction(
                tokens: tokens,
                tStart: tStart,
                tEnd: tEnd,
                cfgScale: cfgArr,
                cfgStartTime: zeroArr,
                cfgEndTime: oneArr,
                cond: cond
            )[0]
        }

        if abs(guidanceScale - 1.0) < 1e-6 || cond == nil || condEmbedder == nil {
            return callAsFunction(tokens: tokens, tStart: tStart, tEnd: tEnd, cond: cond)[0]
        }

        let b = tokens.shape[0]
        let doubledTokens = concatenated([tokens, tokens], axis: 0)
        let doubledTStart = concatenated([tStart, tStart], axis: 0)
        let doubledTEnd = tEnd.map { concatenated([$0, $0], axis: 0) }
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
            tStart: doubledTStart,
            tEnd: doubledTEnd,
            cond: doubledCond,
            condDropMask: dropMask
        )[0]
        let parts = combined.split(parts: 2, axis: 0)
        return parts[1] + guidanceScale * (parts[0] - parts[1])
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
