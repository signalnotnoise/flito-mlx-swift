import Foundation
import MLX
import MLXNN

/// Patch embedding layer (`patch_embed.proj`) for DINOv2 ViT using NHWC `Conv2d`.
public final class DINOv2PatchEmbed: Module {
    public let patchSize: Int
    public let embedDim: Int

    @ModuleInfo(key: "proj") public var proj: Conv2d

    public init(inChannels: Int = 3, embedDim: Int = 1024, patchSize: Int = 14) {
        self.patchSize = patchSize
        self.embedDim = embedDim
        self._proj.wrappedValue = Conv2d(
            inputChannels: inChannels,
            outputChannels: embedDim,
            kernelSize: IntOrPair(patchSize),
            stride: IntOrPair(patchSize),
            padding: 0,
            bias: true
        )
        super.init()
    }

    public func callAsFunction(_ xNHWC: MLXArray) -> (tokens: MLXArray, ph: Int, pw: Int) {
        let b = xNHWC.shape[0]
        let h = xNHWC.shape[1]
        let w = xNHWC.shape[2]
        let ph = h / patchSize
        let pw = w / patchSize
        let projected = proj(xNHWC)
        let tokens = projected.reshaped([b, ph * pw, embedDim])
        return (tokens, ph, pw)
    }
}

/// Transformer block in DINOv2 ViT (`norm1` -> `attn` (`linear_qkv`/`linear_out`) -> `ls1`, `norm2` -> exact-GELU `mlp` -> `ls2`).
public final class DINOv2Block: Module {
    @ModuleInfo(key: "norm1") public var norm1: LayerNorm
    @ModuleInfo(key: "attn") public var attn: FLiToSelfAttention
    @ModuleInfo(key: "ls1") public var ls1: LayerScale
    @ModuleInfo(key: "norm2") public var norm2: LayerNorm
    @ModuleInfo(key: "mlp") public var mlp: GELUMLP
    @ModuleInfo(key: "ls2") public var ls2: LayerScale

    public init(embedDim: Int = 1024, numHeads: Int = 16, mlpRatio: Double = 4.0) {
        let hidden = Int(Double(embedDim) * mlpRatio)
        self._norm1.wrappedValue = LayerNorm(dimensions: embedDim, eps: 1e-6, affine: true, bias: true)
        self._attn.wrappedValue = FLiToSelfAttention(
            dimIn: embedDim,
            dimQKV: embedDim,
            numHeads: numHeads,
            useRMSNorm: false,
            addBias: true
        )
        self._ls1.wrappedValue = LayerScale(dimensions: embedDim, initValue: 1e-5)
        self._norm2.wrappedValue = LayerNorm(dimensions: embedDim, eps: 1e-6, affine: true, bias: true)
        self._mlp.wrappedValue = GELUMLP(
            inFeatures: embedDim,
            hiddenFeatures: hidden,
            outFeatures: embedDim,
            bias: true,
            approximate: false
        )
        self._ls2.wrappedValue = LayerScale(dimensions: embedDim, initValue: 1e-5)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x + ls1(attn(norm1(x)))
        h = h + ls2(mlp(norm2(h)))
        return h
    }
}

/// DINOv2 Vision Transformer (`ViT-L/14+reg` by default) extracting multi-layer tokens.
public final class DINOv2ViT: Module {
    public let embedDim: Int
    public let patchSize: Int
    public let depth: Int
    public let numRegisterTokens: Int
    public let numPosPatches: Int

    @ParameterInfo(key: "cls_token") public var clsToken: MLXArray
    @ParameterInfo(key: "pos_embed") public var posEmbed: MLXArray
    @ParameterInfo(key: "register_tokens") public var registerTokens: MLXArray?

    @ModuleInfo(key: "patch_embed") public var patchEmbed: DINOv2PatchEmbed
    @ModuleInfo(key: "blocks") public var blocks: [DINOv2Block]
    @ModuleInfo(key: "norm") public var norm: LayerNorm

    public init(config: SpatialDINOv2Configuration) {
        let gridSize = config.condWidthPx / config.patchSize
        let numPatches = gridSize * gridSize
        self.embedDim = config.embedDim
        self.patchSize = config.patchSize
        self.depth = config.depth
        self.numRegisterTokens = config.numRegisterTokens
        self.numPosPatches = numPatches

        self._clsToken.wrappedValue = MLXArray.zeros([1, 1, config.embedDim])
        self._posEmbed.wrappedValue = MLXArray.zeros([1, 1 + numPatches, config.embedDim])
        self._registerTokens.wrappedValue = config.numRegisterTokens > 0
            ? MLXArray.zeros([1, config.numRegisterTokens, config.embedDim])
            : nil

        self._patchEmbed.wrappedValue = DINOv2PatchEmbed(
            inChannels: 3,
            embedDim: config.embedDim,
            patchSize: config.patchSize
        )
        self._blocks.wrappedValue = (0..<config.depth).map { _ in
            DINOv2Block(
                embedDim: config.embedDim,
                numHeads: config.numHeads,
                mlpRatio: config.mlpRatio
            )
        }
        self._norm.wrappedValue = LayerNorm(dimensions: config.embedDim, eps: 1e-6, affine: true, bias: true)
        super.init()
    }

    /// Runs DINOv2 and returns `[cls, reg..., patch...]` sequences at `outLayerIndices`.
    public func forwardFeatures(
        _ rgbNHWC: MLXArray,
        outLayerIndices: [Int],
        normalize: Bool = false
    ) -> (layerTokens: [MLXArray], ph: Int, pw: Int) {
        let b = rgbNHWC.shape[0]
        let (patchTokens, ph, pw) = patchEmbed(rgbNHWC)

        let pe = interpolatePosEmbed(ph: ph, pw: pw).asType(patchTokens.dtype)
        let clsPE = pe[0..., 0..<1]
        let patchPE = pe[0..., 1...]

        let cls = broadcast(clsToken.asType(patchTokens.dtype), to: [b, 1, embedDim]) + clsPE
        let patchesWithPE = patchTokens + patchPE

        var hidden: MLXArray
        if let registerTokens, numRegisterTokens > 0 {
            let regs = broadcast(registerTokens.asType(patchesWithPE.dtype), to: [b, numRegisterTokens, embedDim])
            hidden = concatenated([cls, regs, patchesWithPE], axis: 1)
        } else {
            hidden = concatenated([cls, patchesWithPE], axis: 1)
        }

        let normalizedIndices = outLayerIndices.map { (($0 % depth) + depth) % depth }
        let targetSet = Set(normalizedIndices)
        var captured: [Int: MLXArray] = [:]

        for (idx, block) in blocks.enumerated() {
            hidden = block(hidden)
            if targetSet.contains(idx) {
                captured[idx] = normalize ? norm(hidden) : hidden
            }
        }

        let ordered = normalizedIndices.compactMap { captured[$0] }
        return (ordered, ph, pw)
    }

    private func interpolatePosEmbed(ph: Int, pw: Int) -> MLXArray {
        let totalPos = posEmbed.shape[1] - 1
        let targetCount = ph * pw
        if totalPos == targetCount {
            return posEmbed
        }

        let clsPos = posEmbed[0..., 0..<1]
        let patchPos = posEmbed[0..., 1...]
        let srcSide = Int(round(Double(totalPos).squareRoot()))
        let grid = patchPos.reshaped([1, srcSide, srcSide, embedDim]).asType(.float32)

        let scaleY = Float(srcSide) / Float(max(ph, 1))
        let scaleX = Float(srcSide) / Float(max(pw, 1))
        let ys = (MLXArray(Array(0..<ph)).asType(.float32) + 0.5) * scaleY - 0.5
        let xs = (MLXArray(Array(0..<pw)).asType(.float32) + 0.5) * scaleX - 0.5

        let yClamped = MLX.clip(ys, min: 0.0, max: Float(srcSide - 1))
        let xClamped = MLX.clip(xs, min: 0.0, max: Float(srcSide - 1))

        let y0 = MLX.floor(yClamped).asType(.int32)
        let x0 = MLX.floor(xClamped).asType(.int32)
        let y1 = MLX.minimum(y0 + 1, MLXArray(Int32(srcSide - 1)))
        let x1 = MLX.minimum(x0 + 1, MLXArray(Int32(srcSide - 1)))

        let wy = (yClamped - y0.asType(.float32)).reshaped([1, ph, 1, 1])
        let wx = (xClamped - x0.asType(.float32)).reshaped([1, 1, pw, 1])

        let flatGrid = grid.reshaped([srcSide * srcSide, embedDim])
        let rowStride = Int32(srcSide)

        let idx00 = (y0.reshaped([ph, 1]) * rowStride + x0.reshaped([1, pw])).reshaped([ph * pw])
        let idx01 = (y0.reshaped([ph, 1]) * rowStride + x1.reshaped([1, pw])).reshaped([ph * pw])
        let idx10 = (y1.reshaped([ph, 1]) * rowStride + x0.reshaped([1, pw])).reshaped([ph * pw])
        let idx11 = (y1.reshaped([ph, 1]) * rowStride + x1.reshaped([1, pw])).reshaped([ph * pw])

        let v00 = flatGrid.take(idx00, axis: 0).reshaped([1, ph, pw, embedDim])
        let v01 = flatGrid.take(idx01, axis: 0).reshaped([1, ph, pw, embedDim])
        let v10 = flatGrid.take(idx10, axis: 0).reshaped([1, ph, pw, embedDim])
        let v11 = flatGrid.take(idx11, axis: 0).reshaped([1, ph, pw, embedDim])

        let top = v00 * (1 - wx) + v01 * wx
        let bottom = v10 * (1 - wx) + v11 * wx
        let resized = (top * (1 - wy) + bottom * wy)
            .reshaped([1, targetCount, embedDim])
            .asType(clsPos.dtype)
        return concatenated([clsPos, resized], axis: 1)
    }
}

/// Wrapper preserving the `dinov2_model.model.*` parameter hierarchy of `MLXDinov2`.
public final class DINOv2Wrapper: Module {
    @ModuleInfo(key: "model") public var model: DINOv2ViT

    public init(config: SpatialDINOv2Configuration) {
        self._model.wrappedValue = DINOv2ViT(config: config)
        super.init()
    }
}

/// Spatial DINOv2 image conditioning encoder producing `[B, nExtra + ph*pw, dimCondToken]` tokens.
///
/// Matches `lito.mlx.models.spatial_dino.MLXSpatialDinov2` parameter hierarchy and preprocessing:
/// `dinov2_model.model.*`, `learnable_model`, optional `learnable_linear_layernorm`,
/// `learnable_paddings`, and optional `learnable_joint_layernorm`.
public final class SpatialDINOv2: Module {
    public let config: SpatialDINOv2Configuration
    public let numExtraTokens: Int
    public let dimOutFeature: Int

    @ModuleInfo(key: "dinov2_model") public var dinov2Model: DINOv2Wrapper
    @ModuleInfo(key: "learnable_model") public var learnableModel: Conv2d?
    @ModuleInfo(key: "learnable_linear_layernorm") public var learnableLinearLayerNorm: LayerNorm?
    @ParameterInfo(key: "learnable_paddings") public var learnablePaddings: MLXArray?
    @ModuleInfo(key: "learnable_joint_layernorm") public var learnableJointLayerNorm: LayerNorm?

    public init(config: SpatialDINOv2Configuration = SpatialDINOv2Configuration()) {
        self.config = config
        var extra = 0
        if config.dinoUseCLS {
            extra += 1
        }
        if config.dinoUseRegisters {
            extra += config.numRegisterTokens
        }
        self.numExtraTokens = extra

        self._dinov2Model.wrappedValue = DINOv2Wrapper(config: config)

        var additionalDim = 0
        if config.rgbaConvDim > 0 && !config.learnableInputTypes.isEmpty {
            let inChannels = Self.inputChannels(for: config.learnableInputTypes)
            self._learnableModel.wrappedValue = Conv2d(
                inputChannels: inChannels,
                outputChannels: config.rgbaConvDim,
                kernelSize: IntOrPair(config.patchSize),
                stride: IntOrPair(config.patchSize),
                padding: 0,
                bias: true
            )
            self._learnableLinearLayerNorm.wrappedValue = config.learnableAddLayerNorm
                ? LayerNorm(dimensions: config.rgbaConvDim, eps: 1e-6, affine: true, bias: true)
                : nil
            additionalDim += config.rgbaConvDim
        } else {
            self._learnableModel.wrappedValue = nil
            self._learnableLinearLayerNorm.wrappedValue = nil
        }

        if config.appendPatchCenterPinhole {
            additionalDim += 3
        }
        if config.appendPatchCenterPlucker {
            additionalDim += 6
        }
        self.dimOutFeature = additionalDim

        if extra > 0 && additionalDim > 0 {
            self._learnablePaddings.wrappedValue = MLXArray.zeros([extra, additionalDim])
        } else {
            self._learnablePaddings.wrappedValue = nil
        }

        if config.learnableAddJointLayerNorm {
            let totalDim = config.embedDim * config.outLayerIndices.count + additionalDim
            self._learnableJointLayerNorm.wrappedValue = LayerNorm(
                dimensions: totalDim,
                eps: 1e-6,
                affine: true,
                bias: true
            )
        } else {
            self._learnableJointLayerNorm.wrappedValue = nil
        }
        super.init()
    }

    private static func inputChannels(for inputTypes: [String]) -> Int {
        inputTypes.reduce(0) { sum, item in
            switch item {
            case "rgb": return sum + 3
            case "alpha": return sum + 1
            case "plucker": return sum + 6
            default: return sum
            }
        }
    }

    /// Encodes premultiplied RGB (`[B, H, W, 3]`) and alpha (`[B, H, W, 1]`) into `[B, 1374, 5120]`.
    public func callAsFunction(
        premultipliedRGB: MLXArray,
        alpha: MLXArray? = nil,
        pixelPlucker: MLXArray? = nil,
        camToWorld: MLXArray? = nil,
        intrinsics: MLXArray? = nil
    ) -> MLXArray {
        let b = premultipliedRGB.shape[0]
        let h = premultipliedRGB.shape[1]
        let w = premultipliedRGB.shape[2]

        let normRGB = Self.imageNetNormalize(premultipliedRGB)
        let (layerTokens, ph, pw) = dinov2Model.model.forwardFeatures(
            normRGB,
            outLayerIndices: config.outLayerIndices,
            normalize: config.dinoNormalizeTokens
        )

        let clsOffset = 1
        let regEnd = 1 + config.numRegisterTokens
        var dinoFeatureParts: [MLXArray] = []

        if config.dinoUseCLS {
            let clsLayers = layerTokens.map { $0[0..., 0..<clsOffset] }
            dinoFeatureParts.append(clsLayers.count == 1 ? clsLayers[0] : concatenated(clsLayers, axis: -1))
        }
        if config.dinoUseRegisters && config.numRegisterTokens > 0 {
            let regLayers = layerTokens.map { $0[0..., clsOffset..<regEnd] }
            dinoFeatureParts.append(regLayers.count == 1 ? regLayers[0] : concatenated(regLayers, axis: -1))
        }
        let patchLayers = layerTokens.map { $0[0..., regEnd...] }
        dinoFeatureParts.append(patchLayers.count == 1 ? patchLayers[0] : concatenated(patchLayers, axis: -1))

        var outFeature = dinoFeatureParts.count == 1
            ? dinoFeatureParts[0]
            : concatenated(dinoFeatureParts, axis: 1)

        if config.dinoNormalizeConcatTokens {
            outFeature = MLXFast.layerNorm(outFeature, weight: nil, bias: nil, eps: 1e-5)
        }

        var additionalParts: [MLXArray] = []

        if let learnableModel {
            let alphaChannel = alpha ?? MLXArray.ones([b, h, w, 1], dtype: premultipliedRGB.dtype)
            var inputChannelsList: [MLXArray] = []
            for inputType in config.learnableInputTypes {
                switch inputType {
                case "rgb":
                    inputChannelsList.append(config.learnableModelFirstTransformsRGB ? normRGB : premultipliedRGB)
                case "alpha":
                    inputChannelsList.append(alphaChannel.asType(premultipliedRGB.dtype))
                case "plucker":
                    if let pixelPlucker {
                        inputChannelsList.append(pixelPlucker.asType(premultipliedRGB.dtype))
                    } else if let camToWorld, let intrinsics {
                        let (ro, rd) = Self.generateCameraRays(
                            camToWorld: camToWorld,
                            intrinsics: intrinsics,
                            widthPx: w,
                            heightPx: h
                        )
                        inputChannelsList.append(
                            Self.pluckerCoordinates(rayOrigin: ro, rayDirection: rd)
                                .asType(premultipliedRGB.dtype)
                        )
                    } else {
                        inputChannelsList.append(MLXArray.zeros([b, h, w, 6], dtype: premultipliedRGB.dtype))
                    }
                default:
                    break
                }
            }
            let learnableInput = inputChannelsList.count == 1
                ? inputChannelsList[0]
                : concatenated(inputChannelsList, axis: -1)
            var convOut = learnableModel(learnableInput)
            if let learnableLinearLayerNorm {
                convOut = learnableLinearLayerNorm(convOut)
            }
            additionalParts.append(convOut.reshaped([b, ph * pw, config.rgbaConvDim]))
        }

        if config.appendPatchCenterPinhole || config.appendPatchCenterPlucker,
           let camToWorld, let intrinsics
        {
            let (ro, rd) = Self.generatePatchCenterCameraRays(
                camToWorld: camToWorld,
                intrinsics: intrinsics,
                patchRows: ph,
                patchCols: pw,
                patchSize: config.patchSize
            )
            if config.appendPatchCenterPinhole {
                additionalParts.append(ro.reshaped([b, ph * pw, 3]).asType(outFeature.dtype))
            }
            if config.appendPatchCenterPlucker {
                let plucker = Self.pluckerCoordinates(rayOrigin: ro, rayDirection: rd)
                additionalParts.append(plucker.reshaped([b, ph * pw, 6]).asType(outFeature.dtype))
            }
        }

        if !additionalParts.isEmpty {
            var additional = additionalParts.count == 1
                ? additionalParts[0]
                : concatenated(additionalParts, axis: -1)
            if numExtraTokens > 0 {
                let padBase = learnablePaddings
                    ?? MLXArray.zeros([numExtraTokens, additional.shape.last ?? 0], dtype: additional.dtype)
                let pad3D = padBase.ndim == 2 ? padBase.expandedDimensions(axis: 0) : padBase
                let paddedPrefix = broadcast(pad3D.asType(additional.dtype), to: [b, numExtraTokens, padBase.shape.last ?? 0])
                additional = concatenated([paddedPrefix, additional], axis: 1)
            }
            outFeature = concatenated([outFeature, additional.asType(outFeature.dtype)], axis: -1)
        }

        if let learnableJointLayerNorm {
            outFeature = learnableJointLayerNorm(outFeature)
        }
        return outFeature
    }

    /// Encodes `FLiToImageInputs` convenience wrapper.
    public func callAsFunction(_ inputs: FLiToImageInputs) -> MLXArray {
        callAsFunction(premultipliedRGB: inputs.premultipliedRGB, alpha: inputs.alpha)
    }

    /// Applies ImageNet channel mean/std normalization to `[B, H, W, 3]` RGB tensors in `[0, 1]`.
    public static func imageNetNormalize(_ rgbNHWC: MLXArray) -> MLXArray {
        let mean = MLXArray([Float(0.485), 0.456, 0.406], [1, 1, 1, 3]).asType(rgbNHWC.dtype)
        let std = MLXArray([Float(0.229), 0.224, 0.225], [1, 1, 1, 3]).asType(rgbNHWC.dtype)
        return (rgbNHWC - mean) / std
    }

    /// Analytic inverse of upper-triangular intrinsic matrix `[fx s cx; 0 fy cy; 0 0 bScale]` in Float32.
    public static func inverseIntrinsic(_ intrinsic: MLXArray) -> MLXArray {
        let kMat = intrinsic.asType(.float32)
        let b = kMat.shape[0]
        let fx = kMat[0..., 0..<1, 0..<1].reshaped([b])
        let s = kMat[0..., 0..<1, 1..<2].reshaped([b])
        let cx = kMat[0..., 0..<1, 2..<3].reshaped([b])
        let fy = kMat[0..., 1..<2, 1..<2].reshaped([b])
        let cy = kMat[0..., 1..<2, 2..<3].reshaped([b])
        let bScale = kMat[0..., 2..<3, 2..<3].reshaped([b])

        let zero = MLXArray.zeros([b], dtype: .float32)
        let row0 = stacked(
            [1.0 / fx, -s / (fx * fy), -(cx * fy - cy * s) / (bScale * fx * fy)],
            axis: -1
        )
        let row1 = stacked([zero, 1.0 / fy, -cy / (bScale * fy)], axis: -1)
        let row2 = stacked([zero, zero, 1.0 / bScale], axis: -1)
        return stacked([row0, row1, row2], axis: 1)
    }

    /// Computes camera rays in Float32 at full pixel centers `(widthPx, heightPx)`.
    public static func generateCameraRays(
        camToWorld: MLXArray,
        intrinsics: MLXArray,
        widthPx: Int,
        heightPx: Int
    ) -> (rayOrigins: MLXArray, rayDirections: MLXArray) {
        let us = MLXArray(Array(0..<widthPx)).asType(.float32) + 0.5
        let vs = MLXArray(Array(0..<heightPx)).asType(.float32) + 0.5
        return generateCameraRaysFromGrid(camToWorld: camToWorld, intrinsics: intrinsics, us: us, vs: vs)
    }

    /// Computes camera ray origins and normalized directions in Float32 for patch centers `(ph, pw)`.
    public static func generatePatchCenterCameraRays(
        camToWorld: MLXArray,
        intrinsics: MLXArray,
        patchRows ph: Int,
        patchCols pw: Int,
        patchSize: Int
    ) -> (rayOrigins: MLXArray, rayDirections: MLXArray) {
        let us = (MLXArray(Array(0..<pw)).asType(.float32) + 0.5) * Float(patchSize)
        let vs = (MLXArray(Array(0..<ph)).asType(.float32) + 0.5) * Float(patchSize)
        return generateCameraRaysFromGrid(camToWorld: camToWorld, intrinsics: intrinsics, us: us, vs: vs)
    }

    private static func generateCameraRaysFromGrid(
        camToWorld: MLXArray,
        intrinsics: MLXArray,
        us: MLXArray,
        vs: MLXArray
    ) -> (rayOrigins: MLXArray, rayDirections: MLXArray) {
        let b = camToWorld.shape[0]
        let rows = vs.shape[0]
        let cols = us.shape[0]
        let c2w = camToWorld.asType(.float32)

        let uGrid = broadcast(us.reshaped([1, 1, cols]), to: [b, rows, cols])
        let vGrid = broadcast(vs.reshaped([1, rows, 1]), to: [b, rows, cols])
        let onesGrid = MLXArray.ones([b, rows, cols], dtype: .float32)
        let uv1 = stacked([uGrid, vGrid, onesGrid], axis: -1).reshaped([b, rows * cols, 3])

        let invK = inverseIntrinsic(intrinsics)
        let dirsCam = matmul(uv1, invK.transposed(0, 2, 1))

        let rot = c2w[0..., 0..<3, 0..<3]
        let dirsWorld = matmul(dirsCam, rot.transposed(0, 2, 1)).reshaped([b, rows, cols, 3])
        let norms = MLX.sqrt(MLX.maximum(MLX.sum(dirsWorld * dirsWorld, axis: -1, keepDims: true), 1e-12))
        let unitDirs = dirsWorld / norms

        let origin = c2w[0..., 0..<3, 3..<4].reshaped([b, 1, 1, 3])
        let rayOrigins = broadcast(origin, to: [b, rows, cols, 3])
        return (rayOrigins, unitDirs)
    }

    /// Computes 6D Plucker coordinates `[origin x direction, direction]` in Float32.
    public static func pluckerCoordinates(
        rayOrigin: MLXArray,
        rayDirection: MLXArray
    ) -> MLXArray {
        let ro = rayOrigin.asType(.float32)
        let rd = rayDirection.asType(.float32)
        let rx0 = ro[0..., 0..., 0..., 0..<1]
        let rx1 = ro[0..., 0..., 0..., 1..<2]
        let rx2 = ro[0..., 0..., 0..., 2..<3]
        let dx0 = rd[0..., 0..., 0..., 0..<1]
        let dx1 = rd[0..., 0..., 0..., 1..<2]
        let dx2 = rd[0..., 0..., 0..., 2..<3]
        let cx = rx1 * dx2 - rx2 * dx1
        let cy = rx2 * dx0 - rx0 * dx2
        let cz = rx0 * dx1 - rx1 * dx0
        return concatenated([cx, cy, cz, rd], axis: -1)
    }
}
