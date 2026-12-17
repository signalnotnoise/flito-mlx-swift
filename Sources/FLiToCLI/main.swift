import FLiToRuntime
import Foundation
import MLX
import MLXNN

private struct CLIOptions {
    var mode: Mode = .help
    var variant: FLiToVariant = .oneStep
    var imagePath: String?
    var weightsPath: String?
    var outputPath: String?
    var parityDir: String?
    var steps: Int?
    var guidanceScale: Float?
    var seed: UInt64 = 42
    var occThreshold: Float?
    var minOpacity: Float?
    var precision: FLiToPrecision = .float32
    var fitMode: FLiToImageProcessor.FitMode = .aspectFit
    var atol: Float = 1e-3

    enum Mode {
        case help
        case version
        case syntheticSmoke
        case generate
        case parity
    }
}

private func printUsage() {
    let usage = """
    FLiToCLI — Apple FLiTo Swift/MLX 3D Gaussian Splat Generator

    USAGE:
      FLiToCLI --synthetic-smoke [--variant <name>] [--output <path.ply>]
      FLiToCLI --image <input.png> --weights <bundle_dir|model.safetensors> [--output <out.ply>] [options]
      FLiToCLI --parity <parity_dir> [--atol <float>]
      FLiToCLI --version | --help

    OPTIONS:
      --variant <name>          flito_1step | flito_4step_mfinit | flito_4step_dmdinit | flito_teacher_fm
      --steps <int>             Override ODE step count
      --guidance-scale <float>  Classifier-free guidance scale
      --seed <uint64>           Deterministic PRNG seed (default: 42)
      --occ-threshold <float>   Voxel occupancy logit threshold
      --min-opacity <float>     Minimum splat opacity filter
      --precision <dtype>       float32 | bfloat16 | float16 (default: float32)
      --fit <mode>              aspect-fit | stretch (default: aspect-fit)
      --output <path>           Destination binary little-endian .ply file
    """
    print(usage)
}

private func stderrPrint(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
}

private func parseArguments(_ args: [String]) throws -> CLIOptions {
    var opts = CLIOptions()
    var hasExplicitMode = false
    var index = 1

    func nextValue(for flag: String) throws -> String {
        index += 1
        guard index < args.count else {
            throw CLIUsageError("Missing value for argument '\(flag)'")
        }
        return args[index]
    }

    while index < args.count {
        let arg = args[index]
        switch arg {
        case "--help", "-h":
            opts.mode = .help
            return opts
        case "--version":
            opts.mode = .version
            return opts
        case "--synthetic-smoke":
            opts.mode = .syntheticSmoke
            hasExplicitMode = true
        case "--generate":
            opts.mode = .generate
            hasExplicitMode = true
        case "--parity":
            opts.mode = .parity
            opts.parityDir = try nextValue(for: arg)
            hasExplicitMode = true
        case "--variant":
            let raw = try nextValue(for: arg)
            guard let parsed = FLiToVariant(rawValue: raw) else {
                throw CLIUsageError("Unknown variant '\(raw)'")
            }
            opts.variant = parsed
        case "--image", "-i":
            opts.imagePath = try nextValue(for: arg)
        case "--weights", "-w":
            opts.weightsPath = try nextValue(for: arg)
        case "--output", "-o":
            opts.outputPath = try nextValue(for: arg)
        case "--steps":
            let raw = try nextValue(for: arg)
            guard let v = Int(raw), v > 0 else {
                throw CLIUsageError("--steps must be a positive integer, got '\(raw)'")
            }
            opts.steps = v
        case "--guidance-scale":
            let raw = try nextValue(for: arg)
            guard let v = Float(raw), v.isFinite else {
                throw CLIUsageError("--guidance-scale must be a finite number, got '\(raw)'")
            }
            opts.guidanceScale = v
        case "--seed":
            let raw = try nextValue(for: arg)
            guard let v = UInt64(raw) else {
                throw CLIUsageError("--seed must be an unsigned integer, got '\(raw)'")
            }
            opts.seed = v
        case "--occ-threshold":
            let raw = try nextValue(for: arg)
            guard let v = Float(raw), v.isFinite else {
                throw CLIUsageError("--occ-threshold must be a finite number, got '\(raw)'")
            }
            opts.occThreshold = v
        case "--min-opacity":
            let raw = try nextValue(for: arg)
            guard let v = Float(raw), v.isFinite else {
                throw CLIUsageError("--min-opacity must be a finite number, got '\(raw)'")
            }
            opts.minOpacity = v
        case "--precision":
            let raw = try nextValue(for: arg)
            guard let v = FLiToPrecision(rawValue: raw) else {
                throw CLIUsageError("--precision must be float32, bfloat16, or float16, got '\(raw)'")
            }
            opts.precision = v
        case "--fit":
            let raw = try nextValue(for: arg)
            switch raw {
            case "aspect-fit": opts.fitMode = .aspectFit
            case "stretch": opts.fitMode = .stretch
            default: throw CLIUsageError("--fit must be aspect-fit or stretch, got '\(raw)'")
            }
        case "--atol":
            let raw = try nextValue(for: arg)
            guard let v = Float(raw), v > 0, v.isFinite else {
                throw CLIUsageError("--atol must be a positive finite number, got '\(raw)'")
            }
            opts.atol = v
        default:
            throw CLIUsageError("Unknown argument: '\(arg)'")
        }
        index += 1
    }

    if !hasExplicitMode && (opts.imagePath != nil || opts.weightsPath != nil) {
        opts.mode = .generate
    }
    return opts
}

private struct CLIUsageError: Error {
    let message: String
    init(_ message: String) { self.message = message }
}

private func runSyntheticSmoke(options: CLIOptions) throws {
    let variantsToTest: [FLiToVariant] = [.oneStep, .teacherFM]
    for (idx, variant) in variantsToTest.enumerated() {
        let cfg = FLiToConfiguration.syntheticTiny(variant: variant)
        let model = FLiToModel(config: cfg, fitMode: options.fitMode)
        let inputs = model.imageProcessor.syntheticInputs()
        let genOpts = FLiToGenerationOptions(
            numSteps: options.steps ?? cfg.generator.defaultNumSteps,
            guidanceScale: options.guidanceScale ?? cfg.generator.defaultGuidanceScale,
            seed: options.seed,
            occThreshold: options.occThreshold ?? cfg.voxelDecoder.occThreshold,
            minOpacity: options.minOpacity ?? 0.0,
            precision: options.precision,
            maxOccupiedVoxels: cfg.voxelDecoder.maxCellsForGaussianDecoder
        )

        let result = try model.generate(inputs: inputs, options: genOpts)
        guard result.gaussians.count > 0 else {
            throw FLiToError.emptyOccupancy("Synthetic smoke produced zero Gaussians for \(variant.rawValue)")
        }

        let outURL: URL
        if idx == 0, let explicitPath = options.outputPath {
            outURL = URL(fileURLWithPath: explicitPath)
        } else {
            outURL = FileManager.default.temporaryDirectory
                .appendingPathComponent("flito_smoke_\(variant.rawValue).ply")
        }
        try GaussianExport.writePLY(result.gaussians, to: outURL)
        let snap = try GaussianExport.readPLY(from: outURL)
        guard snap.vertexCount == result.gaussians.count else {
            throw FLiToError.exportFailed("PLY vertex count mismatch: \(snap.vertexCount) != \(result.gaussians.count)")
        }
        guard snap.floatValues.allSatisfy({ $0.isFinite }) else {
            throw FLiToError.exportFailed("Non-finite float detected in exported PLY for \(variant.rawValue)")
        }
        if options.outputPath == nil || idx > 0 {
            try? FileManager.default.removeItem(at: outURL)
        }

        let totalMs = result.timingsMs["total_ms"] ?? 0.0
        print(
            String(
                format: "[synthetic-smoke] variant=%@ voxels=%d gaussians=%d time=%.2fms ply_props=%d",
                variant.rawValue,
                result.occupiedVoxelCount,
                result.gaussians.count,
                totalMs,
                snap.propertyNames.count
            )
        )
    }
}

private func runGenerate(options: CLIOptions) throws {
    guard let imagePath = options.imagePath else {
        throw CLIUsageError("--generate requires --image <path>")
    }
    guard let weightsPath = options.weightsPath else {
        throw CLIUsageError("--generate requires --weights <bundle_dir|model.safetensors>")
    }

    let weightsURL = URL(fileURLWithPath: weightsPath)
    let imageURL = URL(fileURLWithPath: imagePath)
    let outputURL = URL(fileURLWithPath: options.outputPath ?? "flito_output.ply")

    let model = try FLiToModel.load(from: weightsURL, fitMode: options.fitMode, precision: options.precision)
    let genOpts = FLiToGenerationOptions(
        numSteps: options.steps,
        guidanceScale: options.guidanceScale,
        seed: options.seed,
        occThreshold: options.occThreshold,
        minOpacity: options.minOpacity,
        precision: options.precision,
        maxOccupiedVoxels: model.config.voxelDecoder.maxCellsForGaussianDecoder
    )

    let result = try model.generate(from: imageURL, options: genOpts)
    try GaussianExport.writePLY(result.gaussians, to: outputURL)
    let totalMs = result.timingsMs["total_ms"] ?? 0.0
    print(
        String(
            format: "Generated %d Gaussians from %d occupied voxels in %.2f ms -> %@",
            result.gaussians.count,
            result.occupiedVoxelCount,
            totalMs,
            outputURL.path
        )
    )
}

private func runParity(options: CLIOptions) throws {
    guard let parityDir = options.parityDir else {
        throw CLIUsageError("--parity requires a directory path")
    }
    let dirURL = URL(fileURLWithPath: parityDir)
    let model = try FLiToModel.load(from: dirURL, fitMode: options.fitMode)

    let inputsURL = dirURL.appendingPathComponent("parity_inputs.safetensors")
    let refsURL = dirURL.appendingPathComponent("parity_refs.safetensors")
    guard FileManager.default.fileExists(atPath: inputsURL.path),
          FileManager.default.fileExists(atPath: refsURL.path)
    else {
        throw FLiToError.weightFileNotFound(
            "Parity directory must contain parity_inputs.safetensors and parity_refs.safetensors"
        )
    }

    let inputs = try loadArrays(url: inputsURL, stream: .cpu)
    let refs = try loadArrays(url: refsURL, stream: .cpu)

    guard let rgb = inputs["premultiplied_rgb"], let alpha = inputs["alpha"] else {
        throw FLiToError.invalidInputShape("parity_inputs.safetensors missing premultiplied_rgb / alpha")
    }

    let cond = model.spatialDINO(premultipliedRGB: rgb, alpha: alpha)
    eval(cond)
    var worstError: Float = 0.0

    if let refCond = refs["cond_tokens"] {
        let diff = MLX.max(MLX.abs(cond.asType(.float32) - refCond.asType(.float32))).item(Float.self)
        worstError = max(worstError, diff)
        print(String(format: "[parity] spatial_dino max_abs_diff=%.6g", diff))
    }

    if let noise = inputs["noise"], let refLatent = refs["unnormalized_latent"] {
        let genOpts = FLiToGenerationOptions(
            numSteps: options.steps ?? model.config.generator.defaultNumSteps,
            guidanceScale: options.guidanceScale ?? model.config.generator.defaultGuidanceScale,
            seed: options.seed,
            precision: options.precision
        )
        let latent = model.sampleLatents(condTokens: cond, noise: noise, options: genOpts)
        let diff = MLX.max(MLX.abs(latent.asType(.float32) - refLatent.asType(.float32))).item(Float.self)
        worstError = max(worstError, diff)
        print(String(format: "[parity] generator_latent max_abs_diff=%.6g", diff))
    }

    if worstError > options.atol {
        throw FLiToError.incompatibleWeights(
            String(format: "Parity check exceeded tolerance: %.6g > %.6g", worstError, options.atol)
        )
    }
    print(String(format: "[parity] PASS (max_abs_diff=%.6g <= atol=%.6g)", worstError, options.atol))
}

private func mainEntry() -> Int32 {
    do {
        let options = try parseArguments(CommandLine.arguments)
        switch options.mode {
        case .help:
            printUsage()
            return 0
        case .version:
            print("FLiToCLI \(FLiToRuntime.version)")
            return 0
        case .syntheticSmoke:
            try runSyntheticSmoke(options: options)
            return 0
        case .generate:
            try runGenerate(options: options)
            return 0
        case .parity:
            try runParity(options: options)
            return 0
        }
    } catch let err as CLIUsageError {
        stderrPrint("Error: \(err.message)")
        printUsage()
        return 2
    } catch {
        stderrPrint("Error: \(error.localizedDescription)")
        return 1
    }
}

exit(mainEntry())
