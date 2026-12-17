import Foundation
import MLX
import MLXNN

/// Polymorphic Perceiver / Point-Decoder MLP (`w3(silu(w1(x)) * w2(x))` for SwiGLU, `fc2(geluTanh(fc1(x)))` for timm GELU).
///
/// Shared by `VoxelDecoder` (`PerceiverEncoderBlock`) and `GaussianDecoder` (`SPointPerceiverEncoderBlock`, `OutputMLP`).
public final class SPointFeedForward: Module, UnaryLayer {
    public enum Kind: String, Sendable, Codable {
        case swiglu
        case gelu = "timm"
    }

    public let kind: Kind

    @ModuleInfo(key: "w1") public var w1: Linear?
    @ModuleInfo(key: "w2") public var w2: Linear?
    @ModuleInfo(key: "w3") public var w3: Linear?
    @ModuleInfo(key: "fc1") public var fc1: Linear?
    @ModuleInfo(key: "fc2") public var fc2: Linear?

    public init(
        inFeatures: Int,
        hiddenFeatures: Int,
        outFeatures: Int? = nil,
        kind: Kind,
        bias: Bool = true
    ) {
        let outDim = outFeatures ?? inFeatures
        self.kind = kind
        switch kind {
        case .swiglu:
            self._w1.wrappedValue = Linear(inFeatures, hiddenFeatures, bias: bias)
            self._w2.wrappedValue = Linear(inFeatures, hiddenFeatures, bias: bias)
            self._w3.wrappedValue = Linear(hiddenFeatures, outDim, bias: bias)
            self._fc1.wrappedValue = nil
            self._fc2.wrappedValue = nil
        case .gelu:
            self._w1.wrappedValue = nil
            self._w2.wrappedValue = nil
            self._w3.wrappedValue = nil
            self._fc1.wrappedValue = Linear(inFeatures, hiddenFeatures, bias: bias)
            self._fc2.wrappedValue = Linear(hiddenFeatures, outDim, bias: bias)
        }
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        switch kind {
        case .swiglu:
            return w3!(MLXNN.silu(w1!(x)) * w2!(x))
        case .gelu:
            return fc2!(FLiToActivations.geluApproximate(fc1!(x)))
        }
    }
}

/// One Perceiver block (`ca_layer` -> `ca_mlp` -> N x (`sa_layer` -> `mlp`)) for global latents.
public final class PerceiverEncoderBlock: Module {
    @ModuleInfo(key: "kv_linear") public var kvLinear: Linear?
    @ModuleInfo(key: "ca_ln") public var caLN: LayerNorm
    @ModuleInfo(key: "ca_layer") public var caLayer: FLiToCrossAttention
    @ModuleInfo(key: "ca_mlp") public var caMLP: SPointFeedForward
    @ModuleInfo(key: "ln1_layers") public var ln1Layers: [LayerNorm]
    @ModuleInfo(key: "sa_layers") public var saLayers: [FLiToSelfAttention]
    @ModuleInfo(key: "ln2_layers") public var ln2Layers: [LayerNorm]
    @ModuleInfo(key: "mlp_layers") public var mlpLayers: [SPointFeedForward]

    public init(
        dimLatent: Int,
        dimToken: Int,
        dimQKV: Int,
        numSelfAttn: Int = 2,
        numSelfHeads: Int = 8,
        numCrossHeads: Int = 8,
        useRMSNorm: Bool = true,
        mlpRatio: Double = 4.0,
        mlpKind: SPointFeedForward.Kind = .gelu,
        linearInAttnAddBias: Bool = true,
        mlpAddBias: Bool = true,
        addKVLinear: Bool = false
    ) {
        self._kvLinear.wrappedValue = addKVLinear ? Linear(dimToken, dimToken, bias: false) : nil
        self._caLN.wrappedValue = LayerNorm(dimensions: dimLatent, eps: 1e-6, affine: true, bias: true)
        self._caLayer.wrappedValue = FLiToCrossAttention(
            dimQ: dimLatent,
            dimKV: dimToken,
            dimQKV: dimQKV,
            numHeads: numCrossHeads,
            useRMSNorm: useRMSNorm,
            addBias: linearInAttnAddBias,
            usePreLayerNorm: true,
            rmsnormEps: 1e-8,
            layerNormEps: 1e-5
        )
        let hidden = Int(Double(dimLatent) * mlpRatio)
        self._caMLP.wrappedValue = SPointFeedForward(
            inFeatures: dimLatent,
            hiddenFeatures: hidden,
            outFeatures: dimLatent,
            kind: mlpKind,
            bias: mlpAddBias
        )

        self._ln1Layers.wrappedValue = (0..<numSelfAttn).map { _ in
            LayerNorm(dimensions: dimLatent, eps: 1e-6, affine: true, bias: true)
        }
        self._saLayers.wrappedValue = (0..<numSelfAttn).map { _ in
            FLiToSelfAttention(
                dimIn: dimLatent,
                dimQKV: dimQKV,
                numHeads: numSelfHeads,
                useRMSNorm: useRMSNorm,
                addBias: linearInAttnAddBias,
                rmsnormEps: 1e-8
            )
        }
        self._ln2Layers.wrappedValue = (0..<numSelfAttn).map { _ in
            LayerNorm(dimensions: dimLatent, eps: 1e-6, affine: true, bias: true)
        }
        self._mlpLayers.wrappedValue = (0..<numSelfAttn).map { _ in
            SPointFeedForward(
                inFeatures: dimLatent,
                hiddenFeatures: hidden,
                outFeatures: dimLatent,
                kind: mlpKind,
                bias: mlpAddBias
            )
        }
        super.init()
    }

    public func callAsFunction(latents: MLXArray, inputTokens: MLXArray) -> MLXArray {
        let kv = kvLinear?(inputTokens) ?? inputTokens
        var h = latents + caLayer(query: latents, keyValue: kv)
        h = h + caMLP(caLN(h))

        for idx in 0..<saLayers.count {
            h = h + saLayers[idx](ln1Layers[idx](h))
            h = h + mlpLayers[idx](ln2Layers[idx](h))
        }
        return h
    }
}

/// Stack of `PerceiverEncoderBlock`s.
public final class PerceiverEncoder: Module {
    @ModuleInfo(key: "blocks") public var blocks: [PerceiverEncoderBlock]

    public init(blocks: [PerceiverEncoderBlock]) {
        self._blocks.wrappedValue = blocks
        super.init()
    }

    public func callAsFunction(latents: MLXArray, inputTokens: MLXArray) -> MLXArray {
        var h = latents
        for block in blocks {
            h = block(latents: h, inputTokens: inputTokens)
        }
        return h
    }
}

/// Decodes latent tokens onto a dense 3D voxel query grid (`learned_randn+poszyx`).
public final class VectorDecoder: Module {
    public let resolution: Int
    public let dimPerceiver: Int
    public let dimOutput: Int

    private let zyxPosEncoder: FourierEmbed

    @ParameterInfo(key: "init_query") public var initQuery: MLXArray
    @ModuleInfo(key: "init_query_linear") public var initQueryLinear: Linear
    @ModuleInfo(key: "encoder") public var encoder: PerceiverEncoder
    @ModuleInfo(key: "final_linear") public var finalLinear: Linear?

    public init(
        dimInputToken: Int,
        resolution: Int,
        dimOutput: Int,
        dimPerceiver: Int,
        numBlocks: Int,
        dimQKV: Int,
        numSelfAttn: Int,
        numSelfHeads: Int,
        numCrossHeads: Int,
        useRMSNorm: Bool,
        mlpRatio: Double,
        linearInAttnAddBias: Bool = true,
        mlpAddBias: Bool = true
    ) {
        self.resolution = resolution
        self.dimPerceiver = dimPerceiver
        self.dimOutput = dimOutput

        let maxFreqLog2 = Float(log2(Double(max(resolution, 1)))) + 1.0
        self.zyxPosEncoder = FourierEmbed(
            dimPos: 3,
            includeInput: true,
            minFreqLog2: 0.0,
            maxFreqLog2: maxFreqLog2,
            numFreqs: dimPerceiver / 4,
            logSampling: true
        )

        self._initQuery.wrappedValue = MLXArray.zeros([resolution, resolution, resolution, dimPerceiver])
        self._initQueryLinear.wrappedValue = Linear(zyxPosEncoder.dimOut, dimPerceiver, bias: true)

        let blocks = (0..<numBlocks).map { _ in
            PerceiverEncoderBlock(
                dimLatent: dimPerceiver,
                dimToken: dimInputToken,
                dimQKV: dimQKV,
                numSelfAttn: numSelfAttn,
                numSelfHeads: numSelfHeads,
                numCrossHeads: numCrossHeads,
                useRMSNorm: useRMSNorm,
                mlpRatio: mlpRatio,
                mlpKind: .gelu,
                linearInAttnAddBias: linearInAttnAddBias,
                mlpAddBias: mlpAddBias,
                addKVLinear: false
            )
        }
        self._encoder.wrappedValue = PerceiverEncoder(blocks: blocks)
        self._finalLinear.wrappedValue = dimPerceiver != dimOutput
            ? Linear(dimPerceiver, dimOutput, bias: true)
            : nil
        super.init()
    }

    /// Evaluates the dense `[B, resolution, resolution, resolution, dimOutput]` latent volume.
    public func callAsFunction(_ inputTokens: MLXArray) -> MLXArray {
        let b = inputTokens.shape[0]
        let r = resolution
        let total = r * r * r

        let coords1D = (MLXArray(Array(0..<r)).asType(.float32) + 0.5) * (2.0 / Float(r)) - 1.0
        let zGrid = broadcast(coords1D.reshaped([r, 1, 1]), to: [r, r, r])
        let yGrid = broadcast(coords1D.reshaped([1, r, 1]), to: [r, r, r])
        let xGrid = broadcast(coords1D.reshaped([1, 1, r]), to: [r, r, r])
        let zyxGrid = stacked([zGrid, yGrid, xGrid], axis: -1).asType(inputTokens.dtype)

        let posEncoded = zyxPosEncoder(zyxGrid)
        let queryGrid = initQuery.asType(inputTokens.dtype) + initQueryLinear(posEncoded)
        let latents = broadcast(queryGrid.expandedDimensions(axis: 0), to: [b, r, r, r, dimPerceiver])
            .reshaped([b, total, dimPerceiver])

        var h = encoder(latents: latents, inputTokens: inputTokens)
        if let finalLinear {
            h = finalLinear(h)
        }
        return h.reshaped([b, r, r, r, dimOutput])
    }
}

/// Sparse Structure Latent Decoder (`SSLatentDecoder`), mapping generated latents `[B, N, dimLatent]`
/// into an NDHWC sparse-structure latent grid `[B, 16, 16, 16, 8]`.
public final class SSLatentDecoder: Module {
    public let config: VoxelDecoderConfiguration

    @ModuleInfo(key: "input_linear") public var inputLinear: Linear?
    @ModuleInfo(key: "net") public var net: VectorDecoder
    @ModuleInfo(key: "final_layer") public var finalLayer: FLiToFinalLayer

    public init(config: VoxelDecoderConfiguration = VoxelDecoderConfiguration()) {
        self.config = config
        let actualTokenDim = config.addInputLinear ? config.dimInputLinear : config.dimLatent

        if config.addInputLinear {
            self._inputLinear.wrappedValue = Linear(config.dimLatent, config.dimInputLinear, bias: true)
        } else {
            self._inputLinear.wrappedValue = nil
        }

        self._net.wrappedValue = VectorDecoder(
            dimInputToken: actualTokenDim,
            resolution: config.resSSLatent,
            dimOutput: actualTokenDim,
            dimPerceiver: config.dimPerceiver,
            numBlocks: config.numBlocks,
            dimQKV: config.dimQKV,
            numSelfAttn: config.numSelfAttn,
            numSelfHeads: config.numSelfHeads,
            numCrossHeads: config.numCrossHeads,
            useRMSNorm: config.useRMSNorm,
            mlpRatio: config.mlpRatio,
            linearInAttnAddBias: true,
            mlpAddBias: true
        )

        self._finalLayer.wrappedValue = FLiToFinalLayer(
            dimInput: actualTokenDim,
            dimOutput: config.dimSSLatent,
            dimCondFeature: 0,
            eps: 1e-6
        )
        super.init()
    }

    /// Returns NDHWC sparse-structure latent `[B, res, res, res, dimSSLatent]`.
    public func callAsFunction(_ latentTokens: MLXArray) -> MLXArray {
        let projected = inputLinear?(latentTokens) ?? latentTokens
        let decoded = net(projected)
        return finalLayer(decoded)
    }
}
