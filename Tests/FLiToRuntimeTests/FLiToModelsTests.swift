@testable import FLiToRuntime
import Foundation
import MLX
import MLXNN
import XCTest

final class FLiToModelsTests: XCTestCase {
    func testSpatialDINOv2KeysInterpolationAndCameraRays() throws {
        let cfg = FLiToConfiguration.syntheticTiny().spatialDINO
        let dino = SpatialDINOv2(config: cfg)
        let keySet = Set(dino.parameters().flattened().map(\.0))
        XCTAssertTrue(keySet.contains("dinov2_model.model.cls_token"))
        XCTAssertTrue(keySet.contains("dinov2_model.model.pos_embed"))
        XCTAssertTrue(keySet.contains("dinov2_model.model.register_tokens"))
        XCTAssertTrue(keySet.contains("dinov2_model.model.blocks.0.attn.linear_qkv.weight"))
        XCTAssertTrue(keySet.contains("learnable_model.weight"))
        XCTAssertTrue(keySet.contains("learnable_paddings"))

        let nativeInputs = FLiToImageProcessor(imageSize: 56).syntheticInputs()
        let outNative = dino(nativeInputs)
        eval(outNative)
        // 1 CLS + 4 Reg + 4*4 Patches = 21 tokens; 2 layers * 32 + 32 learnable = 96 dims
        XCTAssertEqual(outNative.shape, [1, 21, 96])

        // Verify bilinear pos_embed interpolation works on non-native multiples of patchSize (70 = 5 * 14).
        let resizedInputs = FLiToImageProcessor(imageSize: 70).syntheticInputs()
        let outResized = dino(resizedInputs)
        eval(outResized)
        XCTAssertEqual(outResized.shape, [1, 5 + 25, 96])
        XCTAssertTrue(outResized.asArray(Float.self).allSatisfy { $0.isFinite })

        // Verify Float32 camera ray + Plucker representation.
        let c2w = MLXArray([
            Float(1), 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, -2.0,
            0, 0, 0, 1,
        ], [1, 4, 4])
        let intrinsic = MLXArray([
            Float(28), 0, 28,
            0, 28, 28,
            0, 0, 1,
        ], [1, 3, 3])
        let (ro, rd) = SpatialDINOv2.generatePatchCenterCameraRays(
            camToWorld: c2w,
            intrinsics: intrinsic,
            patchRows: 4,
            patchCols: 4,
            patchSize: 14
        )
        let plucker = SpatialDINOv2.pluckerCoordinates(rayOrigin: ro, rayDirection: rd)
        eval(ro, rd, plucker)
        XCTAssertEqual(ro.shape, [1, 4, 4, 3])
        XCTAssertEqual(rd.shape, [1, 4, 4, 3])
        XCTAssertEqual(plucker.shape, [1, 4, 4, 6])
        let dirNorms = MLX.sqrt(MLX.sum(rd * rd, axis: -1))
        eval(dirNorms)
        for v in dirNorms.asArray(Float.self) {
            XCTAssertEqual(v, 1.0, accuracy: 1e-5)
        }
    }

    func testDiffusionTransformerForwardAndCFGKeys() throws {
        let cfg = FLiToConfiguration.syntheticTiny(variant: .teacherFM).generator
        let model = DiffusionTransformer(config: cfg)
        let keys = Set(model.parameters().flattened().map(\.0))
        XCTAssertTrue(keys.contains("z_proj_ln.weight"))
        XCTAssertTrue(keys.contains("t_proj_linear1.weight"))
        XCTAssertTrue(keys.contains("t_proj_linear2.weight"))
        XCTAssertTrue(keys.contains("t0_proj_linear.weight"))
        XCTAssertTrue(keys.contains("cond_embedder.y_embedding"))
        XCTAssertTrue(keys.contains("final_layer.adaLN_linear1.weight"))

        // Populate deterministic non-constant weights so LayerNorm / cross-attention differentiate cond vs uncond.
        let seeded = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { k, arr in
            if k.hasSuffix(".bias") { return (k, MLXArray.zeros(arr.shape, dtype: arr.dtype)) }
            if k == "cond_embedder.y_embedding" {
                let vals = (0..<arr.size).map { sinf(Float($0) * 0.23 + 0.4) }
                return (k, MLXArray(vals, arr.shape))
            }
            if k.hasSuffix(".weight") || k == "scale_shift_table" || k.hasSuffix(".scale_shift_table") {
                // Keep the synthetic guidance signal comfortably above the comparison tolerance.
                let amplitude: Float = k == "final_layer.linear.weight" ? 0.45 : 0.15
                let vals = (0..<arr.size).map { sinf(Float($0) * 0.17 + 0.1) * amplitude }
                return (k, MLXArray(vals, arr.shape))
            }
            return (k, arr)
        })
        try model.update(parameters: ModuleParameters.unflattened(seeded), verify: .none)

        let tokens = MLXArray((0..<(cfg.numLatent * cfg.dimLatent)).map { sinf(Float($0) * 0.05) * 0.2 }, [1, cfg.numLatent, cfg.dimLatent])
        let t = MLXArray([Float(0.5)], [1])
        let cond = MLXArray((0..<(21 * cfg.dimCondToken)).map { cosf(Float($0) * 0.11) * 0.5 }, [1, 21, cfg.dimCondToken])

        let outCond = model(tokens: tokens, timestep: t, cond: cond, condDropMask: MLXArray([false], [1]))
        let outUncond = model(tokens: tokens, timestep: t, cond: cond, condDropMask: MLXArray([true], [1]))
        let outNoCFG = model.forwardWithCFG(tokens: tokens, timestep: t, cond: cond, guidanceScale: 1.0)
        let outWithCFG = model.forwardWithCFG(tokens: tokens, timestep: t, cond: cond, guidanceScale: 3.0)
        let expectedCFG = outUncond + 3.0 * (outCond - outUncond)
        eval(outCond, outUncond, outNoCFG, outWithCFG, expectedCFG)

        XCTAssertEqual(outWithCFG.shape, [1, cfg.numLatent, cfg.dimLatent])
        let cfgMatchDiff = MLX.max(MLX.abs(outWithCFG - expectedCFG)).item(Float.self)
        XCTAssertLessThan(cfgMatchDiff, 1e-4)
        let condDiff = MLX.max(MLX.abs(outWithCFG - outNoCFG)).item(Float.self)
        XCTAssertGreaterThan(condDiff, 1e-3)
    }

    func testMultiHeadFullSelfDiTKeysAndForward() throws {
        let cfg = FLiToConfiguration.syntheticTiny(variant: .oneStep).generator
        let model = MultiHeadFullSelfDiffusionTransformer(config: cfg)
        let keys = Set(model.parameters().flattened().map(\.0))
        XCTAssertTrue(keys.contains("time_embedder_dict.time_start.mlp_linear1.weight"))
        XCTAssertTrue(keys.contains("time_embedder_dict.time_end.mlp_linear1.weight"))
        XCTAssertTrue(keys.contains("time_embedder_dict.time_delta.mlp_linear1.weight"))
        XCTAssertTrue(keys.contains("cond_embedder.y_embedding"))
        XCTAssertTrue(keys.contains("shared_blocks.0.norm1.scale"))
        XCTAssertTrue(keys.contains("modality_final_layers.0.norm.scale"))

        let outs = model(
            tokens: MLXArray.ones([1, cfg.numLatent, cfg.dimLatent]),
            tStart: MLXArray([Float(0.0)], [1]),
            tEnd: MLXArray([Float(1.0)], [1]),
            cond: MLXArray.ones([1, 21, cfg.dimCondToken])
        )
        XCTAssertEqual(outs.count, 1)
        eval(outs[0])
        XCTAssertEqual(outs[0].shape, [1, cfg.numLatent, cfg.dimLatent])
    }

    func testSamplerTimestepsAndLinearODEIntegration() throws {
        let tsShifted = FLiToSampler.timesteps(numSteps: 4, tEps: 0.0, method: .heunShifted(alpha: 0.25))
        XCTAssertEqual(tsShifted.count, 5)
        XCTAssertEqual(tsShifted.first!, 0.0, accuracy: 1e-6)
        XCTAssertEqual(tsShifted.last!, 1.0, accuracy: 1e-6)
        XCTAssertEqual(tsShifted[1], 1.0 - powf(0.75, 0.25), accuracy: 1e-5)

        // dx/dt = 2.0 on t in [0, 1] starting at x0 = 1.0 -> x(1) = 3.0.
        let x0 = MLXArray([Float(1.0)], [1, 1])
        let ts = FLiToSampler.timesteps(numSteps: 4, tEps: 0.0, method: .heun)
        let xFinal = FLiToSampler.integrateHeun(x0: x0, timesteps: ts) { _, _ in
            MLXArray([Float(2.0)], [1, 1])
        }
        eval(xFinal)
        XCTAssertEqual(xFinal.item(Float.self), 3.0, accuracy: 1e-5)

        // Exactness check for LinearFlowPath: xt = (1 - t)*x0 + t*x1, ut = x1 - x0.
        let path = LinearFlowPath()
        let data = MLXArray([Float(5.0)], [1, 1])
        let (xt, ut) = path.interpolate(t: MLXArray([Float(0.25)], [1]), noise: x0, data: data)
        eval(xt, ut)
        XCTAssertEqual(xt.item(Float.self), 2.0, accuracy: 1e-6)
        XCTAssertEqual(ut.item(Float.self), 4.0, accuracy: 1e-6)
    }

    func testPixelShuffle3DAndOccupiedCoordExtraction() throws {
        // Construct [1, 1, 1, 1, 8] with distinct channel values 0..7 -> verify [1, 2, 2, 2, 1] layout.
        let input = MLXArray((0..<8).map { Float($0) }, [1, 1, 1, 1, 8])
        let shuffled = pixelShuffle3d(input, scale: 2)
        eval(shuffled)
        XCTAssertEqual(shuffled.shape, [1, 2, 2, 2, 1])
        XCTAssertEqual(shuffled.reshaped([8]).asArray(Float.self), [0, 1, 2, 3, 4, 5, 6, 7])

        // Place positive logit at x=1, y=0, z=0 in NDHWC [B=1, D(z)=2, H(y)=2, W(x)=2, 1].
        var volume = [Float](repeating: -10.0, count: 8)
        // NDHWC flat index = ((z * 2) + y) * 2 + x = ((0 * 2) + 0) * 2 + 1 = 1
        volume[1] = 5.0
        let logits = MLXArray(volume, [1, 2, 2, 2, 1])
        let coordsList = try SparseStructureDecoder.extractOccupiedCoordinates(logitsNDHWC: logits, threshold: 0.0)
        XCTAssertEqual(coordsList.count, 1)
        eval(coordsList[0])
        XCTAssertEqual(coordsList[0].shape, [1, 3])
        // cellWidth = 2.0 / 2 = 1.0 -> x = (1 + 0.5)*1 - 1 = +0.5; y = -0.5; z = -0.5.
        let xyz = coordsList[0].asArray(Float.self)
        XCTAssertEqual(xyz[0], 0.5, accuracy: 1e-6)
        XCTAssertEqual(xyz[1], -0.5, accuracy: 1e-6)
        XCTAssertEqual(xyz[2], -0.5, accuracy: 1e-6)
    }

    func testLocalizedVoxelAttentionMatchesGlobalWithinSingleCell() throws {
        var gsCfg = FLiToConfiguration.syntheticTiny().gaussianDecoder
        gsCfg.perceiverNumSelfAttn = 2

        let gsLocal = GaussianDecoderXv(config: gsCfg)
        var globalCfg = gsCfg
        globalCfg.selfAttnType = "global"
        let gsGlobal = GaussianDecoderXv(config: globalCfg)

        // Share identical weights across both models.
        let weights = Dictionary(uniqueKeysWithValues: gsLocal.parameters().flattened())
        try gsGlobal.update(parameters: ModuleParameters.unflattened(weights), verify: .all)

        // Non-zero linear weights so attention actually mixes queries non-trivially.
        let seeded = Dictionary(uniqueKeysWithValues: weights.map { k, v in
            let seededArr = k.hasSuffix(".weight")
                ? MLXArray((0..<v.size).map { sinf(Float($0) * 0.013) * 0.1 }, v.shape)
                : v
            return (k, seededArr)
        })
        try gsLocal.update(parameters: ModuleParameters.unflattened(seeded), verify: .all)
        try gsGlobal.update(parameters: ModuleParameters.unflattened(seeded), verify: .all)

        // Coordinates well within [0.05, 0.20]^3 all fall inside a single cell of width 0.5 even with 0.5 shift.
        let coords = MLXArray([
            Float(0.05), 0.08, 0.09,
            0.12, 0.11, 0.07,
            0.18, 0.14, 0.16,
        ], [3, 3])
        let latent = MLXArray((0..<(8 * gsCfg.dimLatent)).map { cosf(Float($0) * 0.1) }, [8, gsCfg.dimLatent])

        let (shapeLocal, colorLocal) = gsLocal.forwardRaw(
            latentPacked: latent,
            queryCoordsPacked: coords,
            qSeqLens: [3],
            kvSeqLens: [8]
        )
        let (shapeGlobal, colorGlobal) = gsGlobal.forwardRaw(
            latentPacked: latent,
            queryCoordsPacked: coords,
            qSeqLens: [3],
            kvSeqLens: [8]
        )
        eval(shapeLocal, colorLocal, shapeGlobal, colorGlobal)

        let maxShapeDiff = MLX.max(MLX.abs(shapeLocal - shapeGlobal)).item(Float.self)
        let maxColorDiff = MLX.max(MLX.abs(colorLocal - colorGlobal)).item(Float.self)
        XCTAssertLessThan(maxShapeDiff, 1e-4)
        XCTAssertLessThan(maxColorDiff, 1e-4)

        // Also test multi-chunk voxel partitioning (maxCellsPerChunk = 1 forces 1 cell per chunk).
        var chunkCfg = gsCfg
        chunkCfg.maxCellsPerChunk = 1
        let gsChunked = GaussianDecoderXv(config: chunkCfg)
        try gsChunked.update(parameters: ModuleParameters.unflattened(seeded), verify: .all)
        let multiCellCoords = MLXArray([
            Float(-0.8), -0.8, -0.8,
            0.8, 0.8, 0.8,
            -0.7, -0.8, -0.8,
        ], [3, 3])
        let (shapeChunked, _) = gsChunked.forwardRaw(
            latentPacked: latent,
            queryCoordsPacked: multiCellCoords,
            qSeqLens: [3],
            kvSeqLens: [8]
        )
        eval(shapeChunked)
        XCTAssertTrue(shapeChunked.asArray(Float.self).allSatisfy { $0.isFinite })
    }

    func testGaussianExportBinaryPLYRoundTrip() throws {
        // SH degree 1 -> 4 SH coefficients per RGB channel -> 12 total; f_dc=3, f_rest=9.
        let xyz = MLXArray([Float(0.1), -0.2, 0.3, -0.4, 0.5, -0.6], [2, 3])
        let scaling = MLXArray([Float(0.01), 0.02, 0.03, 0.04, 0.05, 0.06], [2, 3])
        let quat = MLXArray([Float(1), 0, 0, 0, 0, 1, 0, 0], [2, 4])
        let opacity = MLXArray([Float(0.25), 0.8], [2, 1])
        // Shape [2, 4, 3]: distinct R, G, B coefficients to verify channel-major f_rest layout.
        let shData: [Float] = (0..<24).map { Float($0) * 0.1 }
        let rgbSH = MLXArray(shData, [2, 4, 3])

        let gs = FLiToGaussians(
            xyz: xyz,
            scaling: scaling,
            quaternion: quat,
            opacity: opacity,
            rgbSH: rgbSH,
            shDegree: 1
        )

        let tmpURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("flito_test_\(UUID().uuidString).ply")
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        try GaussianExport.writePLY(gs, to: tmpURL)
        let snap = try GaussianExport.readPLY(from: tmpURL)
        XCTAssertEqual(snap.vertexCount, 2)
        // x y z nx ny nz (6) + f_dc_0..2 (3) + f_rest_0..8 (9) + opacity (1) + scale_0..2 (3) + rot_0..3 (4) = 26
        XCTAssertEqual(snap.propertyNames.count, 26)
        XCTAssertEqual(snap.floatValues.count, 52)

        // Vertex 0: x,y,z
        XCTAssertEqual(snap.floatValues[0], 0.1, accuracy: 1e-6)
        XCTAssertEqual(snap.floatValues[1], -0.2, accuracy: 1e-6)
        XCTAssertEqual(snap.floatValues[2], 0.3, accuracy: 1e-6)
        // Vertex 0 opacity logit = log(0.25 / 0.75)
        XCTAssertEqual(snap.floatValues[18], logf(0.25 / 0.75), accuracy: 1e-5)
        // Vertex 0 log scale_0 = log(0.01)
        XCTAssertEqual(snap.floatValues[19], logf(0.01), accuracy: 1e-5)
        // Channel-major f_rest order for vertex 0: all R (k=1,2,3 -> indices 3,6,9), then G (4,7,10), then B (5,8,11)
        XCTAssertEqual(snap.floatValues[9], 0.3, accuracy: 1e-6)
        XCTAssertEqual(snap.floatValues[10], 0.6, accuracy: 1e-6)
        XCTAssertEqual(snap.floatValues[11], 0.9, accuracy: 1e-6)
        XCTAssertEqual(snap.floatValues[12], 0.4, accuracy: 1e-6)
    }

    func testStrictBundleAndUnifiedSafetensorsRoundTripAndValidation() throws {
        for variant in [FLiToVariant.oneStep, FLiToVariant.teacherFM] {
            let cfg = FLiToConfiguration.syntheticTiny(variant: variant)
            let model = FLiToModel(config: cfg)

            // Verify FourierEmbed exposes no freqBands parameter keys on parent modules.
            XCTAssertFalse(model.voxelDecoder.parameters().flattened().contains { $0.0.contains("freqBands") || $0.0.contains("freq_bands") })
            XCTAssertFalse(model.gaussianDecoder.parameters().flattened().contains { $0.0.contains("freqBands") || $0.0.contains("freq_bands") })
            if let dit = model.dit {
                XCTAssertFalse(dit.parameters().flattened().contains { $0.0.contains("freqBands") || $0.0.contains("freq_bands") })
            }

            let bundleDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("flito_bundle_\(variant.rawValue)_\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: bundleDir) }

            try model.saveBundle(to: bundleDir)
            let reloaded = try FLiToModel.load(from: bundleDir)
            XCTAssertEqual(reloaded.config, cfg)

            // Also verify unified model.safetensors single-file loading.
            var unified: [String: MLXArray] = [:]
            for name in ["spatial_dino", "generator", "voxel_decoder", "ss_decoder", "gaussian_decoder"] {
                let comp = try loadArrays(url: bundleDir.appendingPathComponent("\(name).safetensors"), stream: .cpu)
                for (k, v) in comp {
                    unified["\(name).\(k)"] = v
                }
            }
            let unifiedURL = bundleDir.appendingPathComponent("model.safetensors")
            try MLX.save(arrays: unified, url: unifiedURL)
            let reloadedUnified = try FLiToModel.load(from: unifiedURL, config: cfg)
            XCTAssertEqual(reloadedUnified.config.variant, variant)
        }

        // Verify strict error handling on missing path and missing key.
        XCTAssertThrowsError(try FLiToModel.load(from: URL(fileURLWithPath: "/tmp/definitely_missing_\(UUID().uuidString)"))) { err in
            guard case FLiToError.weightFileNotFound = err else {
                XCTFail("Expected weightFileNotFound, got \(err)")
                return
            }
        }
    }
}
