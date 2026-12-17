import Darwin
@testable import FLiToRuntime
import Foundation
import XCTest

final class FLiToCLIExitTests: XCTestCase {
    private func locateCLIBinary() throws -> URL {
        let fm = FileManager.default
        var info = Dl_info()
        if dladdr(#dsohandle, &info) != 0, let fileName = info.dli_fname {
            var dir = URL(fileURLWithPath: String(cString: fileName))
                .resolvingSymlinksInPath()
                .deletingLastPathComponent()
            for _ in 0..<8 {
                let candidate = dir.appendingPathComponent("FLiToCLI")
                if fm.isExecutableFile(atPath: candidate.path) {
                    return candidate
                }
                let parent = dir.deletingLastPathComponent()
                if parent.path == dir.path {
                    break
                }
                dir = parent
            }
        }

        let bundleDir = Bundle(for: FLiToCLIExitTests.self).bundleURL.deletingLastPathComponent()
        let directCandidate = bundleDir.appendingPathComponent("FLiToCLI")
        if fm.isExecutableFile(atPath: directCandidate.path) {
            return directCandidate
        }

        let parentCandidate = bundleDir.deletingLastPathComponent().appendingPathComponent("FLiToCLI")
        if fm.isExecutableFile(atPath: parentCandidate.path) {
            return parentCandidate
        }

        throw XCTSkip("FLiToCLI binary not found adjacent to test bundle (\(directCandidate.path))")
    }

    private func runCLI(arguments: [String]) throws -> (status: Int32, stdout: String, stderr: String) {
        let cliURL = try locateCLIBinary()
        let logDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("flito-cli-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: logDir) }

        let outURL = logDir.appendingPathComponent("stdout.txt")
        let errURL = logDir.appendingPathComponent("stderr.txt")
        FileManager.default.createFile(atPath: outURL.path, contents: nil)
        FileManager.default.createFile(atPath: errURL.path, contents: nil)

        let outHandle = try FileHandle(forWritingTo: outURL)
        let errHandle = try FileHandle(forWritingTo: errURL)
        defer {
            try? outHandle.close()
            try? errHandle.close()
        }

        let process = Process()
        process.executableURL = cliURL
        process.arguments = arguments
        process.standardOutput = outHandle
        process.standardError = errHandle

        try process.run()
        process.waitUntilExit()

        try? outHandle.synchronize()
        try? errHandle.synchronize()
        let stdout = (try? String(contentsOf: outURL, encoding: .utf8)) ?? ""
        let stderr = (try? String(contentsOf: errURL, encoding: .utf8)) ?? ""
        return (process.terminationStatus, stdout, stderr)
    }

    func testCLIHelpAndVersionExitZero() throws {
        let help = try runCLI(arguments: ["--help"])
        XCTAssertEqual(help.status, 0)
        XCTAssertTrue(help.stdout.contains("FLiToCLI"))

        let ver = try runCLI(arguments: ["--version"])
        XCTAssertEqual(ver.status, 0)
        XCTAssertTrue(ver.stdout.contains(FLiToRuntime.version))
    }

    func testCLISyntheticSmokeGeneratesValidPLY() throws {
        let outPLY = FileManager.default.temporaryDirectory
            .appendingPathComponent("flito_cli_smoke_\(UUID().uuidString).ply")
        defer { try? FileManager.default.removeItem(at: outPLY) }

        let result = try runCLI(arguments: ["--synthetic-smoke", "--output", outPLY.path])
        XCTAssertEqual(result.status, 0, "stderr: \(result.stderr)")
        XCTAssertTrue(result.stdout.contains("[synthetic-smoke]"))

        let snap = try GaussianExport.readPLY(from: outPLY)
        XCTAssertGreaterThan(snap.vertexCount, 0)
        XCTAssertTrue(snap.floatValues.allSatisfy { $0.isFinite })
    }

    func testCLIInvalidUsageAndMissingWeightsExitNonZero() throws {
        let invalid = try runCLI(arguments: ["--unknown-flag"])
        XCTAssertEqual(invalid.status, 2)
        XCTAssertTrue(invalid.stderr.contains("Unknown argument"))

        let missing = try runCLI(arguments: [
            "--generate",
            "--image", "/tmp/nonexistent.png",
            "--weights", "/tmp/nonexistent_bundle_\(UUID().uuidString)",
        ])
        XCTAssertEqual(missing.status, 1)
    }
}
