import CoreGraphics
@testable import FLiToRuntime
import MLX
import MLXNN
import XCTest

final class FLiToLayersTests: XCTestCase {
    func testRMSNormUsesScaleKeyAndFloat32Stability() throws {
        let norm = FLiToRMSNorm(dimensions: 4, eps: 1e-6)
        let flat = Dictionary(uniqueKeysWithValues: norm.parameters().flattened())
        XCTAssertNotNil(flat["scale"])
        XCTAssertNil(flat["weight"])

        // Values whose squares exceed Float16 max (65504): must stay finite via fp32 promotion.
        let xF16 = MLXArray([Float(400.0), -400.0, 300.0, -300.0], [1, 4]).asType(.float16)
        let out = norm(xF16)
        eval(out)
        XCTAssertEqual(out.dtype, .float16)
        let vals = out.asType(.float32).asArray(Float.self)
        XCTAssertTrue(vals.allSatisfy { $0.isFinite })
    }

    func testBlockNormKeyParity() throws {
        let rms = BlockNorm(kind: .rmsnorm, dimensions: 8, eps: 1e-6, elementwiseAffine: true, hasBias: false)
        let rmsKeys = Set(rms.parameters().flattened().map(\.0))
        XCTAssertEqual(rmsKeys, ["scale"])

        let lnAffine = BlockNorm(kind: .layernorm, dimensions: 8, eps: 1e-6, elementwiseAffine: true, hasBias: true)
        let lnAffineKeys = Set(lnAffine.parameters().flattened().map(\.0))
        XCTAssertEqual(lnAffineKeys, ["weight", "bias"])

        let lnNoAffine = BlockNorm(kind: .layernorm, dimensions: 8, eps: 1e-6, elementwiseAffine: false, hasBias: false)
        XCTAssertTrue(lnNoAffine.parameters().flattened().isEmpty)
    }

    func testFourierEmbedExactChannelOrdering() throws {
        let embed = FourierEmbed(
            dimPos: 2,
            includeInput: true,
            minFreqLog2: 0.0,
            maxFreqLog2: 1.0,
            numFreqs: 2,
            logSampling: true
        )
        XCTAssertEqual(embed.dimOut, 10) // 2 + 2 * 2 * 2

        let x = MLXArray([Float(0.25), Float(-0.5)], [1, 2])
        let out = embed(x)
        eval(out)
        let got = out.asArray(Float.self)
        // Expected: [x0, x1, sin(x0*1), sin(x0*2), sin(x1*1), sin(x1*2), cos(x0*1), cos(x0*2), cos(x1*1), cos(x1*2)]
        let expected: [Float] = [
            0.25, -0.5,
            sinf(0.25 * 1.0), sinf(0.25 * 2.0), sinf(-0.5 * 1.0), sinf(-0.5 * 2.0),
            cosf(0.25 * 1.0), cosf(0.25 * 2.0), cosf(-0.5 * 1.0), cosf(-0.5 * 2.0),
        ]
        XCTAssertEqual(got.count, expected.count)
        for (a, b) in zip(got, expected) {
            XCTAssertEqual(a, b, accuracy: 1e-5)
        }
    }

    func testSinusoidalEmbedderHandles1DAnd2DTimesteps() throws {
        let embedder = SinusoidalEmbedder(hiddenSize: 16, frequencyEmbeddingSize: 8)
        let keys = Set(embedder.parameters().flattened().map(\.0))
        XCTAssertEqual(
            keys,
            ["mlp_linear1.weight", "mlp_linear1.bias", "mlp_linear2.weight", "mlp_linear2.bias"]
        )

        let t1D = MLXArray([Float(0.1), Float(0.9)], [2])
        let t2D = t1D.expandedDimensions(axis: -1)
        let out1 = embedder(t1D)
        let out2 = embedder(t2D)
        eval(out1, out2)
        XCTAssertEqual(out1.shape, [2, 16])
        XCTAssertEqual(out2.shape, [2, 16])
        let diff = MLX.max(MLX.abs(out1 - out2)).item(Float.self)
        XCTAssertLessThan(diff, 1e-6)
    }

    func testSelfAndCrossAttentionKeysAndShapes() throws {
        let selfAttn = FLiToSelfAttention(dimIn: 16, dimQKV: 16, numHeads: 4, useRMSNorm: true)
        let selfKeys = Set(selfAttn.parameters().flattened().map(\.0))
        XCTAssertEqual(
            selfKeys,
            [
                "linear_qkv.weight", "linear_qkv.bias",
                "linear_out.weight", "linear_out.bias",
                "rmsnorm_q.scale", "rmsnorm_k.scale",
            ]
        )
        let ySelf = selfAttn(MLXArray.ones([2, 5, 16]))
        eval(ySelf)
        XCTAssertEqual(ySelf.shape, [2, 5, 16])

        let crossAttn = FLiToCrossAttention(dimQ: 16, dimKV: 24, dimQKV: 16, numHeads: 4, useRMSNorm: true)
        let crossKeys = Set(crossAttn.parameters().flattened().map(\.0))
        XCTAssertEqual(
            crossKeys,
            [
                "layernorm_q.weight", "layernorm_q.bias",
                "layernorm_kv.weight", "layernorm_kv.bias",
                "linear_q.weight", "linear_q.bias",
                "linear_kv.weight", "linear_kv.bias",
                "linear_out.weight", "linear_out.bias",
                "rmsnorm_q.scale", "rmsnorm_k.scale",
            ]
        )
        let yCross = crossAttn(query: MLXArray.ones([2, 5, 16]), keyValue: MLXArray.ones([2, 7, 24]))
        eval(yCross)
        XCTAssertEqual(yCross.shape, [2, 5, 16])
    }

    func testFinalLayerVariantsMatchExpectedKeys() throws {
        let condFinal = FLiToFinalLayer(dimInput: 16, dimOutput: 8, dimCondFeature: 16)
        let condKeys = Set(condFinal.parameters().flattened().map(\.0))
        XCTAssertEqual(
            condKeys,
            [
                "adaLN_linear1.weight", "adaLN_linear1.bias",
                "adaLN_linear2.weight", "adaLN_linear2.bias",
                "linear.weight", "linear.bias",
            ]
        )
        let outCond = condFinal(MLXArray.ones([2, 4, 16]), cond: MLXArray.ones([2, 16]))
        eval(outCond)
        XCTAssertEqual(outCond.shape, [2, 4, 8])

        let uncondFinal = FLiToFinalLayer(dimInput: 16, dimOutput: 8, dimCondFeature: 0)
        let uncondKeys = Set(uncondFinal.parameters().flattened().map(\.0))
        XCTAssertEqual(
            uncondKeys,
            ["norm_final.weight", "norm_final.bias", "linear.weight", "linear.bias"]
        )

        let rmsFinal = FLiToFinalLayerWithRMSNorm(dimInput: 16, dimOutput: 8)
        let rmsKeys = Set(rmsFinal.parameters().flattened().map(\.0))
        XCTAssertEqual(rmsKeys, ["norm.scale", "linear.weight", "linear.bias"])
        let outRMS = rmsFinal(MLXArray.ones([2, 4, 16]))
        eval(outRMS)
        XCTAssertEqual(outRMS.shape, [2, 4, 8])
    }

    func testImageProcessorCGImageAspectFitAndStretch() throws {
        let width = 60
        let height = 30
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        for i in 0..<(width * height) {
            rgba[i * 4 + 0] = 40
            rgba[i * 4 + 1] = 200
            rgba[i * 4 + 2] = 80
            rgba[i * 4 + 3] = 255
        }

        let cs = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        let cgImage: CGImage = rgba.withUnsafeMutableBytes { raw in
            let ctx = CGContext(
                data: raw.baseAddress,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: width * 4,
                space: cs,
                bitmapInfo: bitmapInfo
            )!
            return ctx.makeImage()!
        }

        let fitProc = FLiToImageProcessor(imageSize: 56, fitMode: .aspectFit)
        let fitInputs = try fitProc.preprocess(cgImage: cgImage)
        eval(fitInputs.premultipliedRGB, fitInputs.alpha, fitInputs.rgba)
        XCTAssertEqual(fitInputs.premultipliedRGB.shape, [1, 56, 56, 3])
        XCTAssertEqual(fitInputs.alpha.shape, [1, 56, 56, 1])

        // Top row should be transparent letterbox bar for 2:1 landscape input.
        let topAlpha = fitInputs.alpha[0..., 0..<1, 0..., 0...].max().item(Float.self)
        let centerAlpha = fitInputs.alpha[0..., 26..<30, 26..<30, 0...].min().item(Float.self)
        XCTAssertLessThan(topAlpha, 0.05)
        XCTAssertGreaterThan(centerAlpha, 0.95)

        let stretchProc = FLiToImageProcessor(imageSize: 56, fitMode: .stretch)
        let stretchInputs = try stretchProc.preprocess(cgImage: cgImage)
        eval(stretchInputs.alpha)
        let stretchTopAlpha = stretchInputs.alpha[0..., 0..<1, 0..., 0...].min().item(Float.self)
        XCTAssertGreaterThan(stretchTopAlpha, 0.95)
    }
}
