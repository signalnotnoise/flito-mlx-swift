@testable import FLiToRuntime
import CoreGraphics
import Foundation
import ImageIO
import MLX
import MLXNN
import XCTest

private final class ProgressRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [FLiToProgressEvent] = []

    func append(_ event: FLiToProgressEvent) {
        lock.lock()
        storage.append(event)
        lock.unlock()
    }

    var events: [FLiToProgressEvent] {
        lock.lock()
        defer { lock.unlock() }
        return storage
    }
}

final class FLiToIntegrationContractTests: XCTestCase {
    func testGaussianSnapshotAndDataPLYParityDegree0AndDegree3() throws {
        for shDegree in [0, 3] {
            let n = 3
            let shCoeffs = (shDegree + 1) * (shDegree + 1)
            let xyzData: [Float] = [
                0.1, -0.2, 0.3,
                -0.4, 0.5, -0.6,
                0.25, -0.15, 0.05,
            ]
            let scaleData: [Float] = [
                0.01, 0.02, 0.03,
                0.04, 0.05, 0.06,
                0.015, 0.025, 0.035,
            ]
            let quatData: [Float] = [
                1, 0, 0, 0,
                0, 1, 0, 0,
                0.5, 0.5, 0.5, 0.5,
            ]
            let opacityData: [Float] = [0.25, 0.5, 0.85]
            let shData: [Float] = (0..<(n * shCoeffs * 3)).map { Float($0) * 0.01 - 0.2 }

            // Test both [N, 1] and 1D [N] opacity shapes.
            for opacityShape in [[n, 1], [n]] {
                let gaussians = FLiToGaussians(
                    xyz: MLXArray(xyzData, [n, 3]),
                    scaling: MLXArray(scaleData, [n, 3]),
                    quaternion: MLXArray(quatData, [n, 4]),
                    opacity: MLXArray(opacityData, opacityShape),
                    rgbSH: MLXArray(shData, [n, shCoeffs, 3]),
                    shDegree: shDegree
                )

                let snapshot = try gaussians.snapshot()
                XCTAssertEqual(snapshot.count, n)
                XCTAssertEqual(snapshot.shDegree, shDegree)
                XCTAssertEqual(snapshot.xyz, xyzData)
                XCTAssertEqual(snapshot.scaling, scaleData)
                XCTAssertEqual(snapshot.quaternion, quatData)
                XCTAssertEqual(snapshot.opacity, opacityData)
                XCTAssertEqual(snapshot.rgbSH, shData)

                let mlxURL = FileManager.default.temporaryDirectory
                    .appendingPathComponent("flito_mlx_deg\(shDegree)_\(UUID().uuidString).ply")
                let arraysURL = FileManager.default.temporaryDirectory
                    .appendingPathComponent("flito_arr_deg\(shDegree)_\(UUID().uuidString).ply")
                defer {
                    try? FileManager.default.removeItem(at: mlxURL)
                    try? FileManager.default.removeItem(at: arraysURL)
                }

                try GaussianExport.writePLY(gaussians, to: mlxURL)
                let encodedData = try GaussianExport.encodePLYData(snapshot)
                try GaussianExport.writePLY(snapshot, to: arraysURL)

                let fileData = try Data(contentsOf: arraysURL)
                XCTAssertEqual(encodedData, fileData)

                let mlxSnap = try GaussianExport.readPLY(from: mlxURL)
                let arrSnap = try GaussianExport.readPLY(from: arraysURL)
                let expectedProps = shDegree == 0 ? 17 : 62
                XCTAssertEqual(arrSnap.vertexCount, n)
                XCTAssertEqual(arrSnap.propertyNames, mlxSnap.propertyNames)
                XCTAssertEqual(arrSnap.propertyNames.count, expectedProps)
                XCTAssertEqual(arrSnap.floatValues.count, mlxSnap.floatValues.count)
                for (a, b) in zip(arrSnap.floatValues, mlxSnap.floatValues) {
                    XCTAssertEqual(a, b, accuracy: 1e-6)
                }
            }
        }
    }

    func testEmptyGaussianSnapshotAndPLYExport() throws {
        for shDegree in [0, 3] {
            let emptyGaussians = FLiToGaussians(
                xyz: MLXArray([Float](), [0, 3]),
                scaling: MLXArray([Float](), [0, 3]),
                quaternion: MLXArray([Float](), [0, 4]),
                opacity: MLXArray([Float](), [0, 1]),
                rgbSH: MLXArray([Float](), [0, (shDegree + 1) * (shDegree + 1), 3]),
                shDegree: shDegree
            )
            let snapshot = try emptyGaussians.snapshot()
            XCTAssertEqual(snapshot.count, 0)
            XCTAssertEqual(snapshot.shDegree, shDegree)
            XCTAssertTrue(snapshot.xyz.isEmpty)
            XCTAssertTrue(snapshot.rgbSH.isEmpty)

            let data = try GaussianExport.encodePLYData(snapshot)
            let outURL = FileManager.default.temporaryDirectory
                .appendingPathComponent("flito_empty_deg\(shDegree)_\(UUID().uuidString).ply")
            defer { try? FileManager.default.removeItem(at: outURL) }

            try GaussianExport.writePLY(snapshot, to: outURL)
            XCTAssertEqual(data, try Data(contentsOf: outURL))

            let readBack = try GaussianExport.readPLY(from: outURL)
            XCTAssertEqual(readBack.vertexCount, 0)
            XCTAssertEqual(readBack.propertyNames.count, shDegree == 0 ? 17 : 62)
            XCTAssertTrue(readBack.floatValues.isEmpty)
        }
    }

    func testInvalidGaussianSnapshotAndArraysValidation() throws {
        XCTAssertThrowsError(
            try FLiToGaussianArrays(
                xyz: [0, 0],
                scaling: [1, 1, 1],
                quaternion: [1, 0, 0, 0],
                opacity: [0.5],
                rgbSH: [0, 0, 0],
                shDegree: 0
            )
        ) { err in
            guard case FLiToError.invalidInputShape = err else {
                return XCTFail("Expected invalidInputShape, got \(err)")
            }
        }

        XCTAssertThrowsError(
            try FLiToGaussianArrays(
                xyz: [],
                scaling: [],
                quaternion: [],
                opacity: [],
                rgbSH: [],
                shDegree: -1
            )
        ) { err in
            guard case FLiToError.invalidInputShape = err else {
                return XCTFail("Expected invalidInputShape, got \(err)")
            }
        }

        XCTAssertThrowsError(
            try FLiToGaussianArrays(
                xyz: [0, 0, 0],
                scaling: [1, 1, 1],
                quaternion: [1, 0, 0, 0],
                opacity: [0.5],
                rgbSH: [0, 0, 0],
                shDegree: 1
            )
        ) { err in
            guard case FLiToError.invalidInputShape = err else {
                return XCTFail("Expected invalidInputShape, got \(err)")
            }
        }

        let valid1 = FLiToGaussians(
            xyz: MLXArray([Float(0), 0, 0], [1, 3]),
            scaling: MLXArray([Float(1), 1, 1], [1, 3]),
            quaternion: MLXArray([Float(1), 0, 0, 0], [1, 4]),
            opacity: MLXArray([Float(0.5), 0.5], [1, 2]),
            rgbSH: MLXArray([Float(0), 0, 0], [1, 1, 3]),
            shDegree: 0
        )
        XCTAssertThrowsError(try valid1.snapshot()) { err in
            guard case FLiToError.invalidInputShape = err else {
                return XCTFail("Expected invalidInputShape for bad opacity shape, got \(err)")
            }
        }

        let badQuat = FLiToGaussians(
            xyz: MLXArray([Float(0), 0, 0], [1, 3]),
            scaling: MLXArray([Float(1), 1, 1], [1, 3]),
            quaternion: MLXArray([Float(1), 0, 0], [1, 3]),
            opacity: MLXArray([Float(0.5)], [1, 1]),
            rgbSH: MLXArray([Float(0), 0, 0], [1, 1, 3]),
            shDegree: 0
        )
        XCTAssertThrowsError(try badQuat.snapshot()) { err in
            guard case FLiToError.invalidInputShape = err else {
                return XCTFail("Expected invalidInputShape for bad quaternion shape, got \(err)")
            }
        }
    }

    func testPrecisionLockingAndMismatchTransitions() throws {
        let cfg = FLiToConfiguration.syntheticTiny(variant: .oneStep)
        let bundleDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("flito_prec_bundle_\(UUID().uuidString)")
        let bf16BundleDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("flito_prec_bf16_bundle_\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: bundleDir)
            try? FileManager.default.removeItem(at: bf16BundleDir)
        }

        let sourceModel = FLiToModel(config: cfg)
        try sourceModel.saveBundle(to: bundleDir)

        // 1. Fixed load at .bfloat16 locks precision; repeating succeeds; switching throws.
        let bf16Model = try FLiToModel.load(from: bundleDir, precision: .bfloat16)
        XCTAssertEqual(bf16Model.loadedPrecision, .bfloat16)
        XCTAssertEqual(bf16Model.ditIMF?.zProj.weight.dtype, .bfloat16)
        let inputs = bf16Model.imageProcessor.syntheticInputs()

        let bf16Opts = FLiToGenerationOptions(occThreshold: -10.0, minOpacity: 0.0, precision: .bfloat16)
        _ = try bf16Model.generate(inputs: inputs, options: bf16Opts)
        _ = try bf16Model.generate(inputs: inputs, options: bf16Opts)

        for disallowed in [FLiToPrecision.float32, FLiToPrecision.float16] {
            let recorder = ProgressRecorder()
            let badOpts = FLiToGenerationOptions(occThreshold: -10.0, precision: disallowed)
            XCTAssertThrowsError(
                try bf16Model.generate(inputs: inputs, options: badOpts) { recorder.append($0) }
            ) { err in
                XCTAssertEqual(err as? FLiToError, .precisionMismatch(loaded: .bfloat16, requested: disallowed))
            }
            XCTAssertTrue(recorder.events.isEmpty)
        }

        // 2. Fixed load at .float32 rejects .bfloat16.
        let f32Model = try FLiToModel.load(from: bundleDir, precision: .float32)
        XCTAssertEqual(f32Model.loadedPrecision, .float32)
        XCTAssertThrowsError(
            try f32Model.generate(
                inputs: inputs,
                options: FLiToGenerationOptions(occThreshold: -10.0, precision: .bfloat16)
            )
        ) { err in
            XCTAssertEqual(err as? FLiToError, .precisionMismatch(loaded: .float32, requested: .bfloat16))
        }

        // 3. Legacy 3-arg load locks on first use (.bfloat16), repeats at .bfloat16, rejects widening to .float32.
        let legacyModel = try FLiToModel.load(from: bundleDir)
        _ = try legacyModel.generate(inputs: inputs, options: bf16Opts)
        XCTAssertEqual(legacyModel.loadedPrecision, .bfloat16)
        _ = try legacyModel.generate(inputs: inputs, options: bf16Opts)
        XCTAssertThrowsError(
            try legacyModel.generate(inputs: inputs, options: FLiToGenerationOptions(occThreshold: -10.0, precision: .float32))
        ) { err in
            XCTAssertEqual(err as? FLiToError, .precisionMismatch(loaded: .bfloat16, requested: .float32))
        }

        // 4. Pre-narrowed disk weights cannot be widened on load.
        let narrowedModel = try FLiToModel.load(from: bundleDir, precision: .bfloat16)
        try narrowedModel.saveBundle(to: bf16BundleDir)
        XCTAssertThrowsError(try FLiToModel.load(from: bf16BundleDir, precision: .float32)) { err in
            XCTAssertEqual(err as? FLiToError, .precisionMismatch(loaded: .bfloat16, requested: .float32))
        }
    }

    func testFitModeOverridesAndPreprocessedInputsBypass() throws {
        let cfg = FLiToConfiguration.syntheticTiny(variant: .oneStep)
        let model = FLiToModel(config: cfg, fitMode: .aspectFit)
        let nonSquare = try makeSolidCGImage(width: 40, height: 10, r: 240, g: 50, b: 30, a: 255)

        let pngURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("flito_fit_override_\(UUID().uuidString).png")
        defer { try? FileManager.default.removeItem(at: pngURL) }
        try writePNG(nonSquare, to: pngURL)

        let defaultAspect = try model.imageProcessor.preprocess(cgImage: nonSquare)
        let overrideStretch = try model.imageProcessor.preprocess(cgImage: nonSquare, fitMode: .stretch)
        eval(defaultAspect.alpha, overrideStretch.alpha)
        let side = cfg.imageSize
        // Corner pixel [0, 0, 0, 0] is transparent in aspectFit for 40x10 and opaque in stretch.
        XCTAssertEqual(defaultAspect.alpha[0, 0, 0, 0].item(Float.self), 0.0, accuracy: 1e-5)
        XCTAssertEqual(overrideStretch.alpha[0, 0, 0, 0].item(Float.self), 1.0, accuracy: 1e-5)

        let urlStretch = try model.imageProcessor.preprocess(imageURL: pngURL, fitMode: .stretch)
        eval(urlStretch.alpha)
        XCTAssertEqual(urlStretch.alpha[0, 0, 0, 0].item(Float.self), 1.0, accuracy: 1e-5)

        let baseOpts = FLiToGenerationOptions(occThreshold: -10.0, minOpacity: 0.0, fitMode: nil)
        let stretchOpts = FLiToGenerationOptions(occThreshold: -10.0, minOpacity: 0.0, fitMode: .stretch)

        let resDefaultCG = try model.generate(cgImage: nonSquare, options: baseOpts)
        let resStretchCG = try model.generate(cgImage: nonSquare, options: stretchOpts)
        let condDefault = model.encodeConditioning(inputs: defaultAspect)
        let condStretch = model.encodeConditioning(inputs: overrideStretch)
        let condDiff = MLX.max(MLX.abs(condDefault - condStretch)).item(Float.self)
        XCTAssertGreaterThan(condDiff, 1e-4)
        XCTAssertEqual(resDefaultCG.gaussians.shDegree, cfg.gaussianDecoder.rgbSHDegree)
        XCTAssertEqual(resStretchCG.gaussians.shDegree, cfg.gaussianDecoder.rgbSHDegree)

        let resURL = try model.generate(from: pngURL, options: stretchOpts)
        XCTAssertGreaterThan(resURL.occupiedVoxelCount, 0)

        // Preprocessed inputs bypass image resizing regardless of options.fitMode.
        let fixedInputs = model.imageProcessor.syntheticInputs()
        let directDefault = try model.generate(inputs: fixedInputs, options: baseOpts)
        let directStretch = try model.generate(inputs: fixedInputs, options: stretchOpts)
        let directDiff = MLX.max(MLX.abs(directDefault.unnormalizedLatent - directStretch.unnormalizedLatent)).item(Float.self)
        XCTAssertLessThan(directDiff, 1e-6)
        _ = side
    }

    func testSynchronousProgressEventsAcrossAllSamplersAndOverloads() throws {
        // 1. dit_imf (oneStep) 1 step and 3 steps
        let imfModel = FLiToModel(config: FLiToConfiguration.syntheticTiny(variant: .oneStep))
        let imfInputs = imfModel.imageProcessor.syntheticInputs()

        for steps in [1, 3] {
            let rec = ProgressRecorder()
            _ = try imfModel.generate(
                inputs: imfInputs,
                options: FLiToGenerationOptions(numSteps: steps, occThreshold: -10.0, minOpacity: 0.0),
                progress: { rec.append($0) }
            )
            var expected = [FLiToProgressEvent(phase: "conditioning", step: 1, totalSteps: 1)]
            for s in 1...steps {
                expected.append(FLiToProgressEvent(phase: "sampling", step: s, totalSteps: steps))
            }
            expected.append(FLiToProgressEvent(phase: "voxel_decoding", step: 1, totalSteps: 1))
            expected.append(FLiToProgressEvent(phase: "gaussian_decoding", step: 1, totalSteps: 1))
            XCTAssertEqual(rec.events, expected)
        }

        // 2. dit (teacherFM, heun_0.25) 2 solver steps -> sampling 1/2, 2/2 (once per solver step)
        var fmCfg = FLiToConfiguration.syntheticTiny(variant: .teacherFM)
        fmCfg.generator.odeMethod = "heun_0.25"
        let fmModel = FLiToModel(config: fmCfg)
        let fmRec = ProgressRecorder()
        _ = try fmModel.generate(
            inputs: fmModel.imageProcessor.syntheticInputs(),
            options: FLiToGenerationOptions(numSteps: 2, guidanceScale: 2.0, occThreshold: -10.0, minOpacity: 0.0),
            progress: { fmRec.append($0) }
        )
        XCTAssertEqual(
            fmRec.events,
            [
                FLiToProgressEvent(phase: "conditioning", step: 1, totalSteps: 1),
                FLiToProgressEvent(phase: "sampling", step: 1, totalSteps: 2),
                FLiToProgressEvent(phase: "sampling", step: 2, totalSteps: 2),
                FLiToProgressEvent(phase: "voxel_decoding", step: 1, totalSteps: 1),
                FLiToProgressEvent(phase: "gaussian_decoding", step: 1, totalSteps: 1),
            ]
        )

        // 3. Verify CGImage & URL generate overloads emit full progress sequence
        let cg = try makeSolidCGImage(width: 24, height: 24, r: 100, g: 180, b: 220, a: 255)
        let pngURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("flito_prog_\(UUID().uuidString).png")
        defer { try? FileManager.default.removeItem(at: pngURL) }
        try writePNG(cg, to: pngURL)

        for label in ["cgImage", "url"] {
            let rec = ProgressRecorder()
            let opts = FLiToGenerationOptions(numSteps: 1, occThreshold: -10.0, minOpacity: 0.0)
            if label == "cgImage" {
                _ = try imfModel.generate(cgImage: cg, options: opts) { rec.append($0) }
            } else {
                _ = try imfModel.generate(from: pngURL, options: opts) { rec.append($0) }
            }
            XCTAssertEqual(
                rec.events,
                [
                    FLiToProgressEvent(phase: "conditioning", step: 1, totalSteps: 1),
                    FLiToProgressEvent(phase: "sampling", step: 1, totalSteps: 1),
                    FLiToProgressEvent(phase: "voxel_decoding", step: 1, totalSteps: 1),
                    FLiToProgressEvent(phase: "gaussian_decoding", step: 1, totalSteps: 1),
                ]
            )
        }
    }

    private func makeSolidCGImage(width: Int, height: Int, r: UInt8, g: UInt8, b: UInt8, a: UInt8) throws -> CGImage {
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        for i in 0..<(width * height) {
            bytes[i * 4 + 0] = r
            bytes[i * 4 + 1] = g
            bytes[i * 4 + 2] = b
            bytes[i * 4 + 3] = a
        }
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let ctx = CGContext(
            data: &bytes,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ), let cgImage = ctx.makeImage() else {
            throw FLiToError.imageProcessingFailed("Failed to create test CGImage")
        }
        return cgImage
    }

    private func writePNG(_ image: CGImage, to url: URL) throws {
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) else {
            throw FLiToError.exportFailed("Failed to create PNG image destination")
        }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else {
            throw FLiToError.exportFailed("Failed to finalize PNG write")
        }
    }
}
