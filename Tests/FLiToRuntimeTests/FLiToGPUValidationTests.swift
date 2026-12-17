@testable import FLiToRuntime
import Foundation
import MLX
import XCTest

final class FLiToGPUValidationTests: XCTestCase {
    func testEndToEndSyntheticPipelineOneStepAndTeacherFM() throws {
        for (variant, precision) in [
            (FLiToVariant.oneStep, FLiToPrecision.float32),
            (FLiToVariant.oneStep, FLiToPrecision.bfloat16),
            (FLiToVariant.teacherFM, FLiToPrecision.float32),
        ] {
            var cfg = FLiToConfiguration.syntheticTiny(variant: variant)
            if variant == .teacherFM {
                cfg.generator.odeMethod = "heun_0.25"
                cfg.generator.defaultNumSteps = 2
            }

            let model = FLiToModel(config: cfg)
            let inputs = model.imageProcessor.syntheticInputs()
            let options = FLiToGenerationOptions(
                numSteps: cfg.generator.defaultNumSteps,
                guidanceScale: variant == .teacherFM ? 2.0 : 1.0,
                seed: 123,
                occThreshold: -10.0,
                minOpacity: 0.0,
                precision: precision,
                maxOccupiedVoxels: 16
            )

            let result1 = try model.generate(inputs: inputs, options: options)
            let result2 = try model.generate(inputs: inputs, options: options)

            XCTAssertGreaterThan(result1.occupiedVoxelCount, 0)
            XCTAssertEqual(result1.gaussians.count, result1.occupiedVoxelCount * cfg.gaussianDecoder.gsExpansionRatio)
            XCTAssertEqual(result1.gaussians.count, result2.gaussians.count)

            let xyzDiff = MLX.max(MLX.abs(result1.gaussians.xyz - result2.gaussians.xyz)).item(Float.self)
            XCTAssertLessThan(xyzDiff, 1e-5)

            let tmpPLY = FileManager.default.temporaryDirectory
                .appendingPathComponent("flito_gpu_\(variant.rawValue)_\(UUID().uuidString).ply")
            defer { try? FileManager.default.removeItem(at: tmpPLY) }

            try GaussianExport.writePLY(result1.gaussians, to: tmpPLY)
            let snap = try GaussianExport.readPLY(from: tmpPLY)
            XCTAssertEqual(snap.vertexCount, result1.gaussians.count)
            XCTAssertTrue(snap.floatValues.allSatisfy { $0.isFinite })
        }

        Memory.clearCache()
    }
}
