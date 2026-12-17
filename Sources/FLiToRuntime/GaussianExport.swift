import Foundation
import MLX

/// Reads and writes standard 3D Gaussian Splatting binary little-endian `.ply` files,
/// matching `plibs.gs_utils.Gaussians.save_ply`.
public enum GaussianExport {
    /// Decoded contents of a binary little-endian 3DGS `.ply` file for inspection and tests.
    public struct PLYSnapshot: Sendable {
        public let vertexCount: Int
        public let propertyNames: [String]
        public let floatValues: [Float]
    }

    /// Writes `gaussians` to a binary little-endian `.ply` file with standard 3DGS properties:
    /// `x y z nx ny nz f_dc_0..2 f_rest_* opacity scale_0..2 rot_0..3` (all `float32`).
    public static func writePLY(
        _ gaussians: FLiToGaussians,
        to url: URL
    ) throws {
        let count = gaussians.count
        let shDegree = gaussians.shDegree
        let shCoeffs = (shDegree + 1) * (shDegree + 1)
        let numRest = max(0, (shCoeffs - 1) * 3)
        let headerData = try makePLYHeader(count: count, shDegree: shDegree)

        if count == 0 {
            try writeAtomic(headerData, to: url)
            return
        }

        let xyz = gaussians.xyz.asType(.float32)
        let normals = MLXArray.zeros([count, 3], dtype: .float32)
        let shAll = gaussians.rgbSH.asType(.float32)
        // [N, 1, 3] -> [N, 3, 1] -> [N, 3] channel-major
        let dcFlat = shAll[0..., 0..<1, 0...].transposed(0, 2, 1).reshaped([count, 3])
        // [N, shCoeffs - 1, 3] -> [N, 3, shCoeffs - 1] -> [N, numRest] channel-major
        let restFlat: MLXArray
        if numRest > 0 {
            restFlat = shAll[0..., 1..<shCoeffs, 0...].transposed(0, 2, 1).reshaped([count, numRest])
        } else {
            restFlat = MLXArray.zeros([count, 0], dtype: .float32)
        }

        // Convert linear opacity p -> logit(p), linear scale s -> log(s) per 3DGS PLY convention.
        let pClamped = MLX.clip(gaussians.opacity.asType(.float32), min: 1e-6, max: 1.0 - 1e-6)
        let opacityLogit = MLX.log(pClamped / (1.0 - pClamped)).reshaped([count, 1])
        let scaleLog = MLX.log(MLX.maximum(gaussians.scaling.asType(.float32), 1e-12)).reshaped([count, 3])
        let rot = gaussians.quaternion.asType(.float32).reshaped([count, 4])

        var columns = [xyz, normals, dcFlat]
        if numRest > 0 {
            columns.append(restFlat)
        }
        columns.append(contentsOf: [opacityLogit, scaleLog, rot])

        let packed = concatenated(columns, axis: 1)
        eval(packed)

        let floats = packed.asArray(Float.self)
        let outputData = serializePLY(headerData: headerData, floats: floats)
        try writeAtomic(outputData, to: url)
    }

    /// Encodes a CPU-materialized `FLiToGaussianArrays` snapshot into binary little-endian 3DGS `.ply` `Data`.
    public static func encodePLYData(_ arrays: FLiToGaussianArrays) throws -> Data {
        guard arrays.shDegree >= 0, arrays.count >= 0 else {
            throw FLiToError.invalidInputShape("Invalid shDegree (\(arrays.shDegree)) or count (\(arrays.count))")
        }
        let count = arrays.count
        let shDegree = arrays.shDegree
        let shCoeffs = (shDegree + 1) * (shDegree + 1)
        guard arrays.xyz.count == count * 3,
              arrays.scaling.count == count * 3,
              arrays.quaternion.count == count * 4,
              arrays.opacity.count == count,
              arrays.rgbSH.count == count * shCoeffs * 3
        else {
            throw FLiToError.invalidInputShape("FLiToGaussianArrays buffer lengths do not match count \(count) and shDegree \(shDegree)")
        }

        let headerData = try makePLYHeader(count: count, shDegree: shDegree)
        if count == 0 {
            return headerData
        }

        let numRest = (shCoeffs - 1) * 3
        let propsPerVertex = 6 + 3 + numRest + 1 + 3 + 4
        var floats = [Float](repeating: 0, count: count * propsPerVertex)

        for i in 0..<count {
            let dst = i * propsPerVertex
            let src3 = i * 3
            floats[dst + 0] = arrays.xyz[src3 + 0]
            floats[dst + 1] = arrays.xyz[src3 + 1]
            floats[dst + 2] = arrays.xyz[src3 + 2]
            // nx, ny, nz remain 0.0

            let shVertexBase = i * shCoeffs * 3
            floats[dst + 6] = arrays.rgbSH[shVertexBase + 0]
            floats[dst + 7] = arrays.rgbSH[shVertexBase + 1]
            floats[dst + 8] = arrays.rgbSH[shVertexBase + 2]

            var writeCursor = dst + 9
            if shCoeffs > 1 {
                for c in 0..<3 {
                    for k in 1..<shCoeffs {
                        floats[writeCursor] = arrays.rgbSH[shVertexBase + k * 3 + c]
                        writeCursor += 1
                    }
                }
            }

            let p = min(max(arrays.opacity[i], 1e-6), 1.0 - 1e-6)
            floats[writeCursor] = logf(p / (1.0 - p))
            writeCursor += 1

            for c in 0..<3 {
                floats[writeCursor] = logf(max(arrays.scaling[src3 + c], 1e-12))
                writeCursor += 1
            }

            let src4 = i * 4
            for c in 0..<4 {
                floats[writeCursor] = arrays.quaternion[src4 + c]
                writeCursor += 1
            }
        }

        return serializePLY(headerData: headerData, floats: floats)
    }

    /// Writes a CPU-materialized `FLiToGaussianArrays` snapshot to a binary little-endian `.ply` file.
    public static func writePLY(
        _ arrays: FLiToGaussianArrays,
        to url: URL
    ) throws {
        let data = try encodePLYData(arrays)
        try writeAtomic(data, to: url)
    }

    private static func makePLYHeader(count: Int, shDegree: Int) throws -> Data {
        guard shDegree >= 0 else {
            throw FLiToError.invalidInputShape("shDegree must be non-negative, got \(shDegree)")
        }
        let shCoeffs = (shDegree + 1) * (shDegree + 1)
        let numRest = max(0, (shCoeffs - 1) * 3)

        var headerLines = [
            "ply",
            "format binary_little_endian 1.0",
            "element vertex \(count)",
            "property float x",
            "property float y",
            "property float z",
            "property float nx",
            "property float ny",
            "property float nz",
        ]
        for i in 0..<3 {
            headerLines.append("property float f_dc_\(i)")
        }
        for i in 0..<numRest {
            headerLines.append("property float f_rest_\(i)")
        }
        headerLines.append("property float opacity")
        for i in 0..<3 {
            headerLines.append("property float scale_\(i)")
        }
        for i in 0..<4 {
            headerLines.append("property float rot_\(i)")
        }
        headerLines.append("end_header")
        let headerText = headerLines.joined(separator: "\n") + "\n"
        guard let headerData = headerText.data(using: .ascii) else {
            throw FLiToError.exportFailed("Failed to encode PLY ASCII header")
        }
        return headerData
    }

    private static func serializePLY(headerData: Data, floats: [Float]) -> Data {
        let totalFloats = floats.count
        var outputData = Data(capacity: headerData.count + totalFloats * 4)
        outputData.append(headerData)

        var leBytes = [UInt32](repeating: 0, count: totalFloats)
        for i in 0..<totalFloats {
            leBytes[i] = floats[i].bitPattern.littleEndian
        }
        leBytes.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                outputData.append(base.assumingMemoryBound(to: UInt8.self), count: raw.count)
            }
        }
        return outputData
    }

    private static func writeAtomic(_ data: Data, to url: URL) throws {
        let parentDir = url.deletingLastPathComponent()
        if !parentDir.path.isEmpty {
            try FileManager.default.createDirectory(at: parentDir, withIntermediateDirectories: true)
        }
        try data.write(to: url, options: .atomic)
    }

    /// Parses a binary little-endian float32 `.ply` file back into header metadata and Float32 values.
    public static func readPLY(from url: URL) throws -> PLYSnapshot {
        let data = try Data(contentsOf: url)
        guard let marker = "end_header\n".data(using: .ascii),
              let range = data.range(of: marker)
        else {
            throw FLiToError.exportFailed("Missing end_header marker in PLY file at \(url.path)")
        }

        guard let header = String(data: data[..<range.upperBound], encoding: .ascii) else {
            throw FLiToError.exportFailed("Non-ASCII PLY header at \(url.path)")
        }

        var vertexCount: Int?
        var propertyNames: [String] = []
        for rawLine in header.split(separator: "\n") {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.hasPrefix("element vertex ") {
                vertexCount = Int(line.dropFirst("element vertex ".count))
            } else if line.hasPrefix("property float ") {
                propertyNames.append(String(line.dropFirst("property float ".count)))
            }
        }

        guard let count = vertexCount else {
            throw FLiToError.exportFailed("Missing element vertex count in PLY header")
        }

        let payload = data[range.upperBound...]
        let expectedBytes = count * propertyNames.count * 4
        guard payload.count == expectedBytes else {
            throw FLiToError.exportFailed(
                "PLY binary payload size \(payload.count) != expected \(expectedBytes)"
            )
        }

        let floatCount = payload.count / 4
        var floats = [Float](repeating: 0, count: floatCount)
        payload.withUnsafeBytes { raw in
            let words = raw.bindMemory(to: UInt32.self)
            for i in 0..<floatCount {
                floats[i] = Float(bitPattern: UInt32(littleEndian: words[i]))
            }
        }
        return PLYSnapshot(vertexCount: count, propertyNames: propertyNames, floatValues: floats)
    }
}
