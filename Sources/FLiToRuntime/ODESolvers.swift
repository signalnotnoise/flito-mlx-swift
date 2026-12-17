import Foundation
import MLX

/// Linear interpolation flow path matching `lito.flow.path.LinearPath`.
///
/// `x_t = (1 - t) * x_0 + t * x_1`, where `t = 0` is Gaussian noise `x_0` and `t = 1` is clean data `x_1`.
public struct LinearFlowPath: Sendable {
    public init() {}

    /// Computes interpolated sample `x_t` and target velocity `u_t = x_1 - x_0`.
    public func interpolate(
        t: MLXArray,
        noise x0: MLXArray,
        data x1: MLXArray
    ) -> (xt: MLXArray, ut: MLXArray) {
        let tExpanded = t.reshaped([t.shape[0]] + Array(repeating: 1, count: max(0, x0.ndim - 1)))
        let xt = (1.0 - tExpanded) * x0 + tExpanded * x1
        let ut = x1 - x0
        return (xt, ut)
    }
}

/// ODE integration and latent sampling helper for both Improved Mean Flow (`imf`) and Flow Matching (`fm`).
public struct FLiToSampler: Sendable {
    public enum Method: Sendable, Equatable {
        case euler
        case heun
        case heunShifted(alpha: Float)

        /// Parses a config `odeMethod` string (`"euler"`, `"heun"`, `"heun_0.25"`).
        public static func parse(_ string: String) -> Method {
            let trimmed = string.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if trimmed == "euler" {
                return .euler
            }
            if trimmed == "heun" {
                return .heun
            }
            if trimmed.hasPrefix("heun_"), let alpha = Float(trimmed.dropFirst(5)), alpha > 0 {
                return .heunShifted(alpha: alpha)
            }
            return .euler
        }
    }

    public init() {}

    /// Builds monotonically increasing integration timesteps `ts` matching `lito_dit_trainer.py`.
    ///
    /// - `.euler`, `.heun`: uniform grid `[tEps, ..., 1.0]`.
    /// - `.heunShifted(alpha:)`: EDM-style std schedule `1 - (1 - i / steps)^alpha` matching `LinearPath.compute_t(stds)`.
    public static func timesteps(
        numSteps: Int,
        tEps: Float = 0.0,
        method: Method = .euler
    ) -> [Float] {
        let steps = max(numSteps, 1)
        switch method {
        case .heunShifted(let alpha):
            return (0...steps).map { i in
                let stdVal = powf(1.0 - Float(i) / Float(steps), alpha)
                return 1.0 - stdVal
            }
        case .euler, .heun:
            return (0...steps).map { i in
                tEps + (1.0 - tEps) * (Float(i) / Float(steps))
            }
        }
    }

    /// Samples normalized latents with a `MultiHeadFullSelfDiffusionTransformer` (`dit_imf`)
    /// using the interval-conditioned Improved Mean Flow Euler updater `x_{t_end} = x_{t_start} + (t_end - t_start) * u`.
    public static func sampleIMF(
        model: MultiHeadFullSelfDiffusionTransformer,
        noise x0: MLXArray,
        cond: MLXArray?,
        numSteps: Int? = nil,
        guidanceScale: Float? = nil,
        progress: FLiToProgressHandler? = nil
    ) -> MLXArray {
        let cfg = model.config
        let steps = max(numSteps ?? cfg.defaultNumSteps, 1)
        let scale = guidanceScale ?? cfg.defaultGuidanceScale
        let ts = timesteps(numSteps: steps, tEps: cfg.tEps, method: .euler)
        let b = x0.shape[0]

        var x = x0.asType(.float32)
        for idx in 0..<steps {
            let t0 = ts[idx]
            let t1 = ts[idx + 1]
            let dt = t1 - t0
            let tStartArr = MLXArray(Array(repeating: t0, count: b), [b])
            let tEndArr = MLXArray(Array(repeating: t1, count: b), [b])
            let u = model.forwardWithCFG(
                tokens: x.asType(model.zProj.weight.dtype),
                tStart: tStartArr,
                tEnd: tEndArr,
                cond: cond,
                guidanceScale: scale
            ).asType(.float32)
            x = x + dt * u
            eval(x)
            progress?(FLiToProgressEvent(phase: "sampling", step: idx + 1, totalSteps: steps))
        }
        return x
    }

    /// Samples normalized latents with a standard `DiffusionTransformer` (`dit`) via Euler or Heun ODE integration.
    public static func sampleFM(
        model: DiffusionTransformer,
        noise x0: MLXArray,
        cond: MLXArray?,
        numSteps: Int? = nil,
        guidanceScale: Float? = nil,
        method: Method? = nil,
        progress: FLiToProgressHandler? = nil
    ) -> MLXArray {
        let cfg = model.config
        let steps = max(numSteps ?? cfg.defaultNumSteps, 1)
        let scale = guidanceScale ?? cfg.defaultGuidanceScale
        let resolvedMethod = method ?? Method.parse(cfg.odeMethod)
        let ts = timesteps(numSteps: steps, tEps: cfg.tEps, method: resolvedMethod)

        let evalVelocity: (Float, MLXArray) -> MLXArray = { tVal, state in
            let b = state.shape[0]
            let tArr = MLXArray(Array(repeating: tVal, count: b), [b])
            return model.forwardWithCFG(
                tokens: state.asType(model.zProj.weight.dtype),
                timestep: tArr,
                cond: cond,
                guidanceScale: scale
            ).asType(.float32)
        }

        let stepCallback: ((Int, Int) -> Void)? = progress.map { handler in
            { step, total in
                handler(FLiToProgressEvent(phase: "sampling", step: step, totalSteps: total))
            }
        }

        switch resolvedMethod {
        case .euler:
            return integrateEuler(x0: x0, timesteps: ts, velocity: evalVelocity, onStep: stepCallback)
        case .heun, .heunShifted:
            return integrateHeun(x0: x0, timesteps: ts, velocity: evalVelocity, onStep: stepCallback)
        }
    }

    /// Unnormalizes generated latents back to decoder space (`latent * std + mean`).
    public static func unnormalizeLatents(
        _ latents: MLXArray,
        mean: Float,
        std: Float
    ) -> MLXArray {
        latents.asType(.float32) * std + mean
    }

    /// Euler ODE integration in Float32: `x_{i+1} = x_i + (t_{i+1} - t_i) * v(t_i, x_i)`.
    public static func integrateEuler(
        x0: MLXArray,
        timesteps ts: [Float],
        velocity: (Float, MLXArray) -> MLXArray,
        onStep: ((Int, Int) -> Void)? = nil
    ) -> MLXArray {
        precondition(ts.count >= 2, "ODE integration requires at least 2 timesteps")
        let totalSteps = ts.count - 1
        var x = x0.asType(.float32)
        for i in 0..<totalSteps {
            let t0 = ts[i]
            let h = ts[i + 1] - t0
            let v = velocity(t0, x).asType(.float32)
            x = x + h * v
            eval(x)
            onStep?(i + 1, totalSteps)
        }
        return x
    }

    /// Heun's second-order predictor-corrector ODE integration in Float32.
    public static func integrateHeun(
        x0: MLXArray,
        timesteps ts: [Float],
        velocity: (Float, MLXArray) -> MLXArray,
        onStep: ((Int, Int) -> Void)? = nil
    ) -> MLXArray {
        precondition(ts.count >= 2, "ODE integration requires at least 2 timesteps")
        let totalSteps = ts.count - 1
        var x = x0.asType(.float32)
        for i in 0..<totalSteps {
            let t0 = ts[i]
            let t1 = ts[i + 1]
            let h = t1 - t0
            let v0 = velocity(t0, x).asType(.float32)
            let xPred = x + h * v0
            let v1 = velocity(t1, xPred).asType(.float32)
            x = x + (0.5 * h) * (v0 + v1)
            eval(x)
            onStep?(i + 1, totalSteps)
        }
        return x
    }
}
