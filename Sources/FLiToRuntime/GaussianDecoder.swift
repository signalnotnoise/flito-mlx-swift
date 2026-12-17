import Foundation
import MLX
import MLXNN

/// Spherical harmonics constant `C0 = 1 / (2 * sqrt(pi))` matching `plibs.sh_utils`.
public enum FLiToSHConstants {
    public static let c0: Float = 0.28209479177387814

    /// Converts `[0, 1]` RGB values to degree-0 SH DC coefficients `(rgb - 0.5) / C0`.
    public static func rgbToSH(_ rgb: MLXArray) -> MLXArray {
        (rgb - 0.5) / c0
    }
}

/// CPU-materialized, `Sendable` snapshot of 3D Gaussian primitive arrays matching `FLiToGaussians` layout.
public struct FLiToGaussianArrays: Sendable, Equatable {
    /// World-space Gaussian centers, row-major `[count, 3]` (length `count * 3`).
    public let xyz: [Float]
    /// Activated linear scale vectors, row-major `[count, 3]` (length `count * 3`).
    public let scaling: [Float]
    /// Unit quaternions in `wxyz` order, row-major `[count, 4]` (length `count * 4`).
    public let quaternion: [Float]
    /// Activated linear opacities `[count]` in `[0, 1]` (length `count`).
    public let opacity: [Float]
    /// Spherical harmonics RGB coefficients in coefficient-major `[count, (shDegree + 1)^2, 3]` layout.
    public let rgbSH: [Float]
    public let shDegree: Int
    public let count: Int

    public init(
        xyz: [Float],
        scaling: [Float],
        quaternion: [Float],
        opacity: [Float],
        rgbSH: [Float],
        shDegree: Int
    ) throws {
        guard shDegree >= 0 else {
            throw FLiToError.invalidInputShape("shDegree must be non-negative, got \(shDegree)")
        }
        guard xyz.count % 3 == 0 else {
            throw FLiToError.invalidInputShape("xyz buffer length (\(xyz.count)) must be a multiple of 3")
        }
        let n = xyz.count / 3
        let shCoeffs = (shDegree + 1) * (shDegree + 1)
        guard scaling.count == n * 3 else {
            throw FLiToError.invalidInputShape("scaling length \(scaling.count) != expected \(n * 3)")
        }
        guard quaternion.count == n * 4 else {
            throw FLiToError.invalidInputShape("quaternion length \(quaternion.count) != expected \(n * 4)")
        }
        guard opacity.count == n else {
            throw FLiToError.invalidInputShape("opacity length \(opacity.count) != expected \(n)")
        }
        let expectedSH = n * shCoeffs * 3
        guard rgbSH.count == expectedSH else {
            throw FLiToError.invalidInputShape("rgbSH length \(rgbSH.count) != expected \(expectedSH)")
        }

        self.xyz = xyz
        self.scaling = scaling
        self.quaternion = quaternion
        self.opacity = opacity
        self.rgbSH = rgbSH
        self.shDegree = shDegree
        self.count = n
    }
}

/// Decoded 3D Gaussian Splat cloud produced by `GaussianDecoderXv` + `decodeGaussians`.
public struct FLiToGaussians {
    /// World-space Gaussian centers `[N, 3]` in `[-1, 1]^3`.
    public let xyz: MLXArray
    /// Activated scale vectors `[N, 3]` (before log-transform for PLY).
    public let scaling: MLXArray
    /// Unit quaternions `[N, 4]` in `(w, x, y, z)` convention matching FLiTo `quaternion_prenorm`.
    public let quaternion: MLXArray
    /// Activated opacities `[N, 1]` in `[0, 1]`.
    public let opacity: MLXArray
    /// Spherical harmonics RGB coefficients `[N, (shDegree + 1)^2, 3]`.
    public let rgbSH: MLXArray
    public let shDegree: Int

    public init(
        xyz: MLXArray,
        scaling: MLXArray,
        quaternion: MLXArray,
        opacity: MLXArray,
        rgbSH: MLXArray,
        shDegree: Int
    ) {
        self.xyz = xyz
        self.scaling = scaling
        self.quaternion = quaternion
        self.opacity = opacity
        self.rgbSH = rgbSH
        self.shDegree = shDegree
    }

    public var count: Int {
        xyz.shape[0]
    }

    /// Evaluates and materializes GPU tensors into a `Sendable` CPU `FLiToGaussianArrays` snapshot.
    public func snapshot() throws -> FLiToGaussianArrays {
        guard shDegree >= 0 else {
            throw FLiToError.invalidInputShape("shDegree must be non-negative, got \(shDegree)")
        }
        guard xyz.ndim == 2, xyz.shape[1] == 3 else {
            throw FLiToError.invalidInputShape("xyz shape \(xyz.shape) must be [N, 3]")
        }
        let n = xyz.shape[0]
        let shCoeffs = (shDegree + 1) * (shDegree + 1)

        guard scaling.shape == [n, 3] else {
            throw FLiToError.invalidInputShape("scaling shape \(scaling.shape) != expected [\(n), 3]")
        }
        guard quaternion.shape == [n, 4] else {
            throw FLiToError.invalidInputShape("quaternion shape \(quaternion.shape) != expected [\(n), 4]")
        }
        guard opacity.shape == [n, 1] || opacity.shape == [n] else {
            throw FLiToError.invalidInputShape("opacity shape \(opacity.shape) != expected [\(n), 1] or [\(n)]")
        }
        guard rgbSH.shape == [n, shCoeffs, 3] else {
            throw FLiToError.invalidInputShape("rgbSH shape \(rgbSH.shape) != expected [\(n), \(shCoeffs), 3]")
        }

        if n == 0 {
            return try FLiToGaussianArrays(
                xyz: [],
                scaling: [],
                quaternion: [],
                opacity: [],
                rgbSH: [],
                shDegree: shDegree
            )
        }

        let xyzF = xyz.asType(.float32)
        let scalingF = scaling.asType(.float32)
        let quatF = quaternion.asType(.float32)
        let opacityF = opacity.reshaped([n]).asType(.float32)
        let shF = rgbSH.asType(.float32)
        eval(xyzF, scalingF, quatF, opacityF, shF)

        return try FLiToGaussianArrays(
            xyz: xyzF.asArray(Float.self),
            scaling: scalingF.asArray(Float.self),
            quaternion: quatF.asArray(Float.self),
            opacity: opacityF.asArray(Float.self),
            rgbSH: shF.asArray(Float.self),
            shDegree: shDegree
        )
    }

    /// Filters Gaussians whose opacity meets `minOpacity`, falling back to `self` if all would be pruned.
    public func filtered(minOpacity: Float) -> FLiToGaussians {
        guard minOpacity > 0, count > 0 else { return self }
        eval(opacity)
        let alpha = opacity.reshaped([count]).asType(.float32).asArray(Float.self)
        var keepIndices: [Int32] = []
        keepIndices.reserveCapacity(count)
        for i in 0..<count where alpha[i] >= minOpacity {
            keepIndices.append(Int32(i))
        }
        guard !keepIndices.isEmpty else {
            return self
        }
        if keepIndices.count == count {
            return self
        }
        let idxArr = MLXArray(keepIndices, [keepIndices.count])
        return FLiToGaussians(
            xyz: xyz.take(idxArr, axis: 0),
            scaling: scaling.take(idxArr, axis: 0),
            quaternion: quaternion.take(idxArr, axis: 0),
            opacity: opacity.take(idxArr, axis: 0),
            rgbSH: rgbSH.take(idxArr, axis: 0),
            shDegree: shDegree
        )
    }
}

/// Precomputed vectorized permutation and gather/unpad indices for localized voxel self-attention chunks.
public struct VoxelAttentionPlan {
    public struct Chunk {
        public let sortedStart: Int
        public let sortedCount: Int
        public let numCells: Int
        public let maxLen: Int
        public let gatherIndices: MLXArray
        public let unpadIndices: MLXArray
        public let attentionMask: MLXArray
    }

    public let forwardIdxs: MLXArray
    public let backwardIdxs: MLXArray
    public let chunks: [Chunk]

    public init(
        forwardIdxs: MLXArray,
        backwardIdxs: MLXArray,
        chunks: [Chunk]
    ) {
        self.forwardIdxs = forwardIdxs
        self.backwardIdxs = backwardIdxs
        self.chunks = chunks
    }
}

/// Voxel spatial partitioner matching `plibs.ppoint.get_bijk_info`.
public enum VoxelPartition {
    /// Builds a `VoxelAttentionPlan` for coordinates shaped `[N, 3]` with batch lengths `seqLens`.
    ///
    /// Matches PyTorch `ijk = floor((coord + shift) / cellWidth)`, flipped `[b, k, j, i]` lexicographic
    /// sort, and chunks of up to `maxCellsPerChunk` cells for vectorized Metal SDPA.
    public static func buildPlan(
        coords: MLXArray,
        seqLens: [Int],
        cellWidth: Float,
        shiftRatio: Float = 0.0,
        maxCellsPerChunk: Int = 30000
    ) -> VoxelAttentionPlan {
        let total = coords.shape[0]
        if total == 0 {
            return VoxelAttentionPlan(
                forwardIdxs: MLXArray([Int32](), [0]),
                backwardIdxs: MLXArray([Int32](), [0]),
                chunks: []
            )
        }

        let shift = shiftRatio * cellWidth
        let coordsF32 = ((coords.asType(.float32) + shift) / cellWidth)
        let ijkArray = MLX.floor(coordsF32).asType(.int32)
        eval(ijkArray)
        let flatIJK = ijkArray.asArray(Int32.self)

        struct PointCellKey {
            let b: Int32
            let k: Int32
            let j: Int32
            let i: Int32
            let originalIndex: Int32
        }

        var items: [PointCellKey] = []
        items.reserveCapacity(total)
        var offset = 0
        for (bIdx, seqLen) in seqLens.enumerated() {
            let b = Int32(bIdx)
            for local in 0..<seqLen {
                let ptIdx = offset + local
                let base = ptIdx * 3
                items.append(
                    PointCellKey(
                        b: b,
                        k: flatIJK[base + 2],
                        j: flatIJK[base + 1],
                        i: flatIJK[base + 0],
                        originalIndex: Int32(ptIdx)
                    )
                )
            }
            offset += seqLen
        }

        items.sort { lhs, rhs in
            if lhs.b != rhs.b { return lhs.b < rhs.b }
            if lhs.k != rhs.k { return lhs.k < rhs.k }
            if lhs.j != rhs.j { return lhs.j < rhs.j }
            if lhs.i != rhs.i { return lhs.i < rhs.i }
            return lhs.originalIndex < rhs.originalIndex
        }

        var forward = [Int32](repeating: 0, count: total)
        var backward = [Int32](repeating: 0, count: total)
        var cellCounts: [Int] = []
        cellCounts.reserveCapacity(total)

        var prevKey: (Int32, Int32, Int32, Int32)?
        for (sortedPos, item) in items.enumerated() {
            forward[sortedPos] = item.originalIndex
            backward[Int(item.originalIndex)] = Int32(sortedPos)
            let key = (item.b, item.k, item.j, item.i)
            if let prev = prevKey, prev == key {
                cellCounts[cellCounts.count - 1] += 1
            } else {
                cellCounts.append(1)
                prevKey = key
            }
        }

        var chunks: [VoxelAttentionPlan.Chunk] = []
        var cellStartIdx = 0
        var pointStartOffset = 0
        let cellCap = max(maxCellsPerChunk, 1)

        while cellStartIdx < cellCounts.count {
            let cellEndIdx = min(cellStartIdx + cellCap, cellCounts.count)
            let chunkCells = Array(cellCounts[cellStartIdx..<cellEndIdx])
            let numCells = chunkCells.count
            let maxLen = chunkCells.max() ?? 1
            let chunkPointCount = chunkCells.reduce(0, +)

            var gather = [Int32](repeating: Int32(chunkPointCount), count: numCells * maxLen)
            var unpad = [Int32](repeating: 0, count: chunkPointCount)
            var maskValues = [Bool](repeating: false, count: numCells * maxLen)

            var localPointCursor = 0
            for (cIdx, cl) in chunkCells.enumerated() {
                let rowOffset = cIdx * maxLen
                for r in 0..<cl {
                    let paddedSlot = rowOffset + r
                    gather[paddedSlot] = Int32(localPointCursor)
                    unpad[localPointCursor] = Int32(paddedSlot)
                    maskValues[paddedSlot] = true
                    localPointCursor += 1
                }
            }

            let maskArray = MLXArray(maskValues, [numCells, 1, 1, maxLen])
            chunks.append(
                VoxelAttentionPlan.Chunk(
                    sortedStart: pointStartOffset,
                    sortedCount: chunkPointCount,
                    numCells: numCells,
                    maxLen: maxLen,
                    gatherIndices: MLXArray(gather, [numCells * maxLen]),
                    unpadIndices: MLXArray(unpad, [chunkPointCount]),
                    attentionMask: maskArray
                )
            )

            pointStartOffset += chunkPointCount
            cellStartIdx = cellEndIdx
        }

        return VoxelAttentionPlan(
            forwardIdxs: MLXArray(forward, [total]),
            backwardIdxs: MLXArray(backward, [total]),
            chunks: chunks
        )
    }
}

/// Global packed cross-attention for `GaussianDecoderXv` matching `MLXSPointCrossAttentionLayer`.
public final class SPointCrossAttentionLayer: Module {
    public let dimQ: Int
    public let dimKV: Int
    public let dimQKV: Int
    public let numHeads: Int
    public let dimHead: Int

    @ModuleInfo(key: "layernorm_q") public var layernormQ: LayerNorm
    @ModuleInfo(key: "layernorm_kv") public var layernormKV: LayerNorm
    @ModuleInfo(key: "linear_q") public var linearQ: Linear
    @ModuleInfo(key: "linear_kv") public var linearKV: Linear
    @ModuleInfo(key: "linear_out") public var linearOut: Linear
    @ModuleInfo(key: "rmsnorm_q") public var rmsnormQ: FLiToRMSNorm?
    @ModuleInfo(key: "rmsnorm_k") public var rmsnormK: FLiToRMSNorm?

    public init(
        dimQ: Int,
        dimKV: Int,
        dimQKV: Int,
        numHeads: Int = 8,
        useRMSNorm: Bool = true,
        addBias: Bool = true
    ) {
        precondition(dimQKV % numHeads == 0)
        self.dimQ = dimQ
        self.dimKV = dimKV
        self.dimQKV = dimQKV
        self.numHeads = numHeads
        self.dimHead = dimQKV / numHeads

        self._layernormQ.wrappedValue = LayerNorm(dimensions: dimQ, eps: 1e-5, affine: true, bias: true)
        self._layernormKV.wrappedValue = LayerNorm(dimensions: dimKV, eps: 1e-5, affine: true, bias: true)
        self._linearQ.wrappedValue = Linear(dimQ, dimQKV, bias: addBias)
        self._linearKV.wrappedValue = Linear(dimKV, 2 * dimQKV, bias: addBias)
        self._linearOut.wrappedValue = Linear(dimQKV, dimQ, bias: addBias)
        if useRMSNorm {
            self._rmsnormQ.wrappedValue = FLiToRMSNorm(dimensions: dimQKV, eps: 1e-8)
            self._rmsnormK.wrappedValue = FLiToRMSNorm(dimensions: dimQKV, eps: 1e-8)
        } else {
            self._rmsnormQ.wrappedValue = nil
            self._rmsnormK.wrappedValue = nil
        }
        super.init()
    }

    public func callAsFunction(
        query: MLXArray,
        keyValue: MLXArray,
        qSeqLens: [Int],
        kvSeqLens: [Int]
    ) -> MLXArray {
        var qProj = linearQ(layernormQ(query))
        let kvParts = linearKV(layernormKV(keyValue)).split(parts: 2, axis: -1)
        var kProj = kvParts[0]
        let vProj = kvParts[1]

        if let rmsnormQ, let rmsnormK {
            qProj = rmsnormQ(qProj)
            kProj = rmsnormK(kProj)
        }

        let scale = 1.0 / sqrtf(Float(dimHead))

        if qSeqLens.count == 1 && kvSeqLens.count == 1 {
            let n = qProj.shape[0]
            let m = kProj.shape[0]
            let qH = qProj.reshaped([1, n, numHeads, dimHead]).transposed(0, 2, 1, 3)
            let kH = kProj.reshaped([1, m, numHeads, dimHead]).transposed(0, 2, 1, 3)
            let vH = vProj.reshaped([1, m, numHeads, dimHead]).transposed(0, 2, 1, 3)
            let outH = MLXFast.scaledDotProductAttention(queries: qH, keys: kH, values: vH, scale: scale, mask: .none)
            let flat = outH.transposed(0, 2, 1, 3).reshaped([n, dimQKV])
            return linearOut(flat)
        }

        var partsOut: [MLXArray] = []
        partsOut.reserveCapacity(qSeqLens.count)
        var qOffset = 0
        var kvOffset = 0
        for bIdx in 0..<qSeqLens.count {
            let n = qSeqLens[bIdx]
            let m = kvSeqLens[bIdx]
            let qH = qProj[qOffset..<(qOffset + n)].reshaped([1, n, numHeads, dimHead]).transposed(0, 2, 1, 3)
            let kH = kProj[kvOffset..<(kvOffset + m)].reshaped([1, m, numHeads, dimHead]).transposed(0, 2, 1, 3)
            let vH = vProj[kvOffset..<(kvOffset + m)].reshaped([1, m, numHeads, dimHead]).transposed(0, 2, 1, 3)
            let outH = MLXFast.scaledDotProductAttention(queries: qH, keys: kH, values: vH, scale: scale, mask: .none)
            partsOut.append(outH.transposed(0, 2, 1, 3).reshaped([n, dimQKV]))
            qOffset += n
            kvOffset += m
        }
        return linearOut(concatenated(partsOut, axis: 0))
    }
}

/// Self-attention supporting both `global` and vectorized `localized_voxel` modes.
public final class SPointSelfAttentionLayer: Module {
    public let dimIn: Int
    public let dimQKV: Int
    public let selfAttnType: String
    public let numHeads: Int
    public let dimHead: Int

    @ModuleInfo(key: "linear_qkv") public var linearQKV: Linear
    @ModuleInfo(key: "linear_out") public var linearOut: Linear
    @ModuleInfo(key: "rmsnorm_q") public var rmsnormQ: FLiToRMSNorm?
    @ModuleInfo(key: "rmsnorm_k") public var rmsnormK: FLiToRMSNorm?

    public init(
        dimIn: Int,
        dimQKV: Int,
        selfAttnType: String = "localized_voxel",
        numHeads: Int = 8,
        useRMSNorm: Bool = true,
        addBias: Bool = true
    ) {
        precondition(dimQKV % numHeads == 0)
        self.dimIn = dimIn
        self.dimQKV = dimQKV
        self.selfAttnType = selfAttnType
        self.numHeads = numHeads
        self.dimHead = dimQKV / numHeads

        self._linearQKV.wrappedValue = Linear(dimIn, 3 * dimQKV, bias: addBias)
        self._linearOut.wrappedValue = Linear(dimQKV, dimIn, bias: addBias)
        if useRMSNorm {
            self._rmsnormQ.wrappedValue = FLiToRMSNorm(dimensions: dimQKV, eps: 1e-8)
            self._rmsnormK.wrappedValue = FLiToRMSNorm(dimensions: dimQKV, eps: 1e-8)
        } else {
            self._rmsnormQ.wrappedValue = nil
            self._rmsnormK.wrappedValue = nil
        }
        super.init()
    }

    public func callAsFunction(
        _ x: MLXArray,
        seqLens: [Int],
        voxelPlan: VoxelAttentionPlan? = nil
    ) -> MLXArray {
        let bn = x.shape[0]
        if bn == 0 {
            return x
        }

        let qkv = linearQKV(x).split(parts: 3, axis: -1)
        var q = qkv[0]
        var k = qkv[1]
        let v = qkv[2]

        if let rmsnormQ, let rmsnormK {
            q = rmsnormQ(q)
            k = rmsnormK(k)
        }

        let qHeads = q.reshaped([bn, numHeads, dimHead])
        let kHeads = k.reshaped([bn, numHeads, dimHead])
        let vHeads = v.reshaped([bn, numHeads, dimHead])

        let attended: MLXArray
        if selfAttnType == "global" || voxelPlan == nil {
            attended = runGlobal(q: qHeads, k: kHeads, v: vHeads, seqLens: seqLens)
        } else {
            attended = runLocalizedVoxel(q: qHeads, k: kHeads, v: vHeads, plan: voxelPlan!)
        }

        return linearOut(attended.reshaped([bn, dimQKV]))
    }

    private func runGlobal(
        q: MLXArray,
        k: MLXArray,
        v: MLXArray,
        seqLens: [Int]
    ) -> MLXArray {
        let scale = 1.0 / sqrtf(Float(dimHead))
        if seqLens.count == 1 {
            let n = seqLens[0]
            let qH = q.reshaped([1, n, numHeads, dimHead]).transposed(0, 2, 1, 3)
            let kH = k.reshaped([1, n, numHeads, dimHead]).transposed(0, 2, 1, 3)
            let vH = v.reshaped([1, n, numHeads, dimHead]).transposed(0, 2, 1, 3)
            let outH = MLXFast.scaledDotProductAttention(queries: qH, keys: kH, values: vH, scale: scale, mask: .none)
            return outH.transposed(0, 2, 1, 3).reshaped([n, numHeads, dimHead])
        }

        var outputs: [MLXArray] = []
        outputs.reserveCapacity(seqLens.count)
        var offset = 0
        for n in seqLens {
            let qH = q[offset..<(offset + n)].reshaped([1, n, numHeads, dimHead]).transposed(0, 2, 1, 3)
            let kH = k[offset..<(offset + n)].reshaped([1, n, numHeads, dimHead]).transposed(0, 2, 1, 3)
            let vH = v[offset..<(offset + n)].reshaped([1, n, numHeads, dimHead]).transposed(0, 2, 1, 3)
            let outH = MLXFast.scaledDotProductAttention(queries: qH, keys: kH, values: vH, scale: scale, mask: .none)
            outputs.append(outH.transposed(0, 2, 1, 3).reshaped([n, numHeads, dimHead]))
            offset += n
        }
        return concatenated(outputs, axis: 0)
    }

    private func runLocalizedVoxel(
        q: MLXArray,
        k: MLXArray,
        v: MLXArray,
        plan: VoxelAttentionPlan
    ) -> MLXArray {
        let sortedQ = q.take(plan.forwardIdxs, axis: 0)
        let sortedK = k.take(plan.forwardIdxs, axis: 0)
        let sortedV = v.take(plan.forwardIdxs, axis: 0)
        let scale = 1.0 / sqrtf(Float(dimHead))

        var outChunks: [MLXArray] = []
        outChunks.reserveCapacity(plan.chunks.count)

        for chunk in plan.chunks {
            let start = chunk.sortedStart
            let end = start + chunk.sortedCount
            let dummy = MLXArray.zeros([1, numHeads, dimHead], dtype: q.dtype)

            let cq = concatenated([sortedQ[start..<end], dummy], axis: 0)
            let ck = concatenated([sortedK[start..<end], dummy], axis: 0)
            let cv = concatenated([sortedV[start..<end], dummy], axis: 0)

            let pq = cq.take(chunk.gatherIndices, axis: 0)
                .reshaped([chunk.numCells, chunk.maxLen, numHeads, dimHead])
                .transposed(0, 2, 1, 3)
            let pk = ck.take(chunk.gatherIndices, axis: 0)
                .reshaped([chunk.numCells, chunk.maxLen, numHeads, dimHead])
                .transposed(0, 2, 1, 3)
            let pv = cv.take(chunk.gatherIndices, axis: 0)
                .reshaped([chunk.numCells, chunk.maxLen, numHeads, dimHead])
                .transposed(0, 2, 1, 3)

            let attn = MLXFast.scaledDotProductAttention(
                queries: pq,
                keys: pk,
                values: pv,
                scale: scale,
                mask: .array(chunk.attentionMask)
            )
            let unpadded = attn.transposed(0, 2, 1, 3)
                .reshaped([chunk.numCells * chunk.maxLen, numHeads, dimHead])
                .take(chunk.unpadIndices, axis: 0)
            outChunks.append(unpadded)
        }

        let sortedOut = outChunks.count == 1 ? outChunks[0] : concatenated(outChunks, axis: 0)
        return sortedOut.take(plan.backwardIdxs, axis: 0)
    }
}

/// One Perceiver block for `GaussianDecoderXv` matching `MLXSPointPerceiverEncoderBlock`.
public final class SPointPerceiverEncoderBlock: Module {
    @ModuleInfo(key: "kv_linear") public var kvLinear: Linear?
    @ModuleInfo(key: "ca_layer") public var caLayer: SPointCrossAttentionLayer
    @ModuleInfo(key: "ca_ln") public var caLN: LayerNorm
    @ModuleInfo(key: "ca_mlp") public var caMLP: SPointFeedForward
    @ModuleInfo(key: "ln1_layers") public var ln1Layers: [LayerNorm]
    @ModuleInfo(key: "sa_layers") public var saLayers: [SPointSelfAttentionLayer]
    @ModuleInfo(key: "ln2_layers") public var ln2Layers: [LayerNorm]
    @ModuleInfo(key: "mlp_layers") public var mlpLayers: [SPointFeedForward]

    public init(
        dimLatent: Int,
        dimToken: Int,
        dimQKV: Int,
        selfAttnType: String,
        numSelfAttn: Int,
        numSelfHeads: Int,
        numCrossHeads: Int,
        useRMSNorm: Bool = true,
        mlpRatio: Double = 4.0,
        mlpKind: SPointFeedForward.Kind = .swiglu,
        linearInAttnAddBias: Bool = true,
        mlpAddBias: Bool = false,
        addKVLinear: Bool = false
    ) {
        self._kvLinear.wrappedValue = addKVLinear ? Linear(dimToken, dimToken, bias: false) : nil
        self._caLayer.wrappedValue = SPointCrossAttentionLayer(
            dimQ: dimLatent,
            dimKV: dimToken,
            dimQKV: dimQKV,
            numHeads: numCrossHeads,
            useRMSNorm: useRMSNorm,
            addBias: linearInAttnAddBias
        )
        self._caLN.wrappedValue = LayerNorm(dimensions: dimLatent, eps: 1e-6, affine: true, bias: true)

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
            SPointSelfAttentionLayer(
                dimIn: dimLatent,
                dimQKV: dimQKV,
                selfAttnType: selfAttnType,
                numHeads: numSelfHeads,
                useRMSNorm: useRMSNorm,
                addBias: linearInAttnAddBias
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

    public func callAsFunction(
        query: MLXArray,
        keyValue: MLXArray,
        qSeqLens: [Int],
        kvSeqLens: [Int],
        voxelPlans: [VoxelAttentionPlan?]
    ) -> MLXArray {
        let kv = kvLinear?(keyValue) ?? keyValue
        var h = query + caLayer(query: query, keyValue: kv, qSeqLens: qSeqLens, kvSeqLens: kvSeqLens)
        h = h + caMLP(caLN(h))

        for i in 0..<saLayers.count {
            let plan = i < voxelPlans.count ? voxelPlans[i] : nil
            h = h + saLayers[i](ln1Layers[i](h), seqLens: qSeqLens, voxelPlan: plan)
            h = h + mlpLayers[i](ln2Layers[i](h))
        }
        return h
    }
}

/// Stack of `SPointPerceiverEncoderBlock`s matching `MLXSPointPerceiverEncoder`.
public final class SPointPerceiverEncoder: Module {
    @ModuleInfo(key: "blocks") public var blocks: [SPointPerceiverEncoderBlock]

    public init(blocks: [SPointPerceiverEncoderBlock]) {
        self._blocks.wrappedValue = blocks
        super.init()
    }

    public func callAsFunction(
        inputTokens: MLXArray,
        latentTokens: MLXArray,
        qSeqLens: [Int],
        kvSeqLens: [Int],
        voxelPlansPerBlock: [[VoxelAttentionPlan?]]
    ) -> MLXArray {
        var h = latentTokens
        for (i, block) in blocks.enumerated() {
            let plans = i < voxelPlansPerBlock.count ? voxelPlansPerBlock[i] : []
            h = block(
                query: h,
                keyValue: inputTokens,
                qSeqLens: qSeqLens,
                kvSeqLens: kvSeqLens,
                voxelPlans: plans
            )
        }
        return h
    }
}

/// Output MLP head matching `MLXOutputMLP` (`norms`, `mlps`, `final_layer`).
public final class OutputMLP: Module, UnaryLayer {
    @ModuleInfo(key: "norms") public var norms: [LayerNorm]
    @ModuleInfo(key: "mlps") public var mlps: [SPointFeedForward]
    @ModuleInfo(key: "final_layer") public var finalLayer: FLiToFinalLayer

    public init(
        numLayers: Int,
        dimIn: Int,
        dimHidden: Int,
        dimOut: Int,
        mlpKind: SPointFeedForward.Kind = .swiglu,
        mlpAddBias: Bool = false,
        contract: Bool = false
    ) {
        var normList: [LayerNorm] = []
        var mlpList: [SPointFeedForward] = []
        var currentDim = dimIn

        for _ in 0..<numLayers {
            normList.append(LayerNorm(dimensions: currentDim, eps: 1e-6, affine: true, bias: true))
            let outDim = contract ? dimIn : dimHidden
            mlpList.append(
                SPointFeedForward(
                    inFeatures: currentDim,
                    hiddenFeatures: dimHidden,
                    outFeatures: outDim,
                    kind: mlpKind,
                    bias: mlpAddBias
                )
            )
            currentDim = outDim
        }

        self._norms.wrappedValue = normList
        self._mlps.wrappedValue = mlpList
        self._finalLayer.wrappedValue = FLiToFinalLayer(
            dimInput: currentDim,
            dimOutput: dimOut,
            dimCondFeature: 0,
            eps: 1e-6
        )
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for i in 0..<norms.count {
            h = mlps[i](norms[i](h))
        }
        return finalLayer(h)
    }
}

/// Decodes unnormalized latents and occupied voxel coordinates into 3D Gaussian primitives (`GaussianDecoderXv`).
public final class GaussianDecoderXv: Module {
    public let config: GaussianDecoderConfiguration
    public let numShapeDimsPerGaussian: Int
    public let numColorDimsPerGaussian: Int
    public let numSHCoefficients: Int

    private let xyzEncoding: FourierEmbed

    @ModuleInfo(key: "point_linear") public var pointLinear: Linear
    @ModuleInfo(key: "point_mlp") public var pointMLP: OutputMLP?
    @ModuleInfo(key: "perceiver") public var perceiver: SPointPerceiverEncoder
    @ModuleInfo(key: "gs_output_shape_mlp") public var gsOutputShapeMLP: OutputMLP
    @ModuleInfo(key: "gs_output_color_mlp") public var gsOutputColorMLP: OutputMLP

    public init(config: GaussianDecoderConfiguration = GaussianDecoderConfiguration()) {
        self.config = config
        self.numShapeDimsPerGaussian = 3 + 4 + 3
        let shCoeffs = (config.rgbSHDegree + 1) * (config.rgbSHDegree + 1)
        self.numSHCoefficients = shCoeffs
        self.numColorDimsPerGaussian = 1 + shCoeffs * 3

        self.xyzEncoding = FourierEmbed(
            dimPos: 3,
            includeInput: config.posEncIncludeInput,
            minFreqLog2: Float(config.posEncMinFreqLog2),
            maxFreqLog2: Float(config.posEncMaxFreqLog2),
            numFreqs: config.posEncNumFreqs,
            logSampling: config.posEncLogSampling
        )

        var pointInDim = 0
        for item in config.givenPointInputs {
            if item == "xyz" {
                pointInDim += 3
            } else if item == "xyz_encoded" {
                pointInDim += xyzEncoding.dimOut
            }
        }

        let mlpKind: SPointFeedForward.Kind = config.mlpType == .swiglu ? .swiglu : .gelu
        self._pointLinear.wrappedValue = Linear(pointInDim, config.perceiverDim, bias: true)

        if config.numGivenMLPLayers > 0 {
            self._pointMLP.wrappedValue = OutputMLP(
                numLayers: config.numGivenMLPLayers,
                dimIn: config.perceiverDim,
                dimHidden: config.perceiverDim,
                dimOut: config.perceiverDim,
                mlpKind: mlpKind,
                mlpAddBias: config.mlpAddBias,
                contract: false
            )
        } else {
            self._pointMLP.wrappedValue = nil
        }

        let blocks = (0..<config.perceiverNumBlocks).map { _ in
            SPointPerceiverEncoderBlock(
                dimLatent: config.perceiverDim,
                dimToken: config.dimLatent,
                dimQKV: config.perceiverDim,
                selfAttnType: config.selfAttnType,
                numSelfAttn: config.perceiverNumSelfAttn,
                numSelfHeads: config.numHeads,
                numCrossHeads: config.numHeads,
                useRMSNorm: true,
                mlpRatio: config.perceiverMLPRatio,
                mlpKind: mlpKind,
                linearInAttnAddBias: config.linearInAttnAddBias,
                mlpAddBias: config.mlpAddBias,
                addKVLinear: config.addKVLinear
            )
        }
        self._perceiver.wrappedValue = SPointPerceiverEncoder(blocks: blocks)

        self._gsOutputShapeMLP.wrappedValue = OutputMLP(
            numLayers: config.gsNumOutputMLPLayers,
            dimIn: config.perceiverDim,
            dimHidden: config.perceiverDim,
            dimOut: numShapeDimsPerGaussian * config.gsExpansionRatio,
            mlpKind: mlpKind,
            mlpAddBias: config.mlpAddBias,
            contract: false
        )
        self._gsOutputColorMLP.wrappedValue = OutputMLP(
            numLayers: config.gsNumOutputMLPLayers,
            dimIn: config.perceiverDim,
            dimHidden: config.perceiverDim,
            dimOut: numColorDimsPerGaussian * config.gsExpansionRatio,
            mlpKind: mlpKind,
            mlpAddBias: config.mlpAddBias,
            contract: false
        )
        super.init()
    }

    /// Evaluates raw shape and color predictions for packed `(BM, 3)` query coordinates and `(BN, dimLatent)` latents.
    public func forwardRaw(
        latentPacked: MLXArray,
        queryCoordsPacked: MLXArray,
        qSeqLens: [Int],
        kvSeqLens: [Int]
    ) -> (shapeOut: MLXArray, colorOut: MLXArray) {
        var initParts: [MLXArray] = []
        for item in config.givenPointInputs {
            if item == "xyz" {
                initParts.append(queryCoordsPacked)
            } else if item == "xyz_encoded" {
                initParts.append(xyzEncoding(queryCoordsPacked))
            }
        }
        let initRaw = initParts.count == 1 ? initParts[0] : concatenated(initParts, axis: -1)
        var initQuery = pointLinear(initRaw)
        if let pointMLP {
            initQuery = pointMLP(initQuery)
        }

        let plansPerBlock = buildVoxelPlans(coords: queryCoordsPacked, qSeqLens: qSeqLens)
        let queryLatent = perceiver(
            inputTokens: latentPacked,
            latentTokens: initQuery,
            qSeqLens: qSeqLens,
            kvSeqLens: kvSeqLens,
            voxelPlansPerBlock: plansPerBlock
        )
        return (gsOutputShapeMLP(queryLatent), gsOutputColorMLP(queryLatent))
    }

    /// Runs decoding + activation/normalization into `FLiToGaussians` for a single sample `(N_latents, dimLatent)` and `(M, 3)` coordinates.
    public func decode(
        latent: MLXArray,
        regionCoords: MLXArray,
        minOpacity: Float? = nil
    ) -> FLiToGaussians {
        let latent2D = latent.ndim == 3 ? latent.reshaped([latent.shape[0] * latent.shape[1], latent.shape[2]]) : latent
        let m = regionCoords.shape[0]
        let kvLen = latent.ndim == 3 ? latent.shape[1] : latent.shape[0]

        let (shapeRaw, colorRaw) = forwardRaw(
            latentPacked: latent2D,
            queryCoordsPacked: regionCoords,
            qSeqLens: [m],
            kvSeqLens: [kvLen]
        )

        let gaussians = Self.decodeGaussians(
            shapeRaw: shapeRaw,
            colorRaw: colorRaw,
            regionCoords: regionCoords,
            config: config
        )
        let threshold = minOpacity ?? config.clampSplatOpacityMin
        return gaussians.filtered(minOpacity: threshold)
    }

    /// Converts raw MLP predictions `[M, K*dimShape]` and `[M, K*dimColor]` into activated `FLiToGaussians`.
    public static func decodeGaussians(
        shapeRaw: MLXArray,
        colorRaw: MLXArray,
        regionCoords: MLXArray,
        config: GaussianDecoderConfiguration
    ) -> FLiToGaussians {
        let m = regionCoords.shape[0]
        let k = config.gsExpansionRatio
        let total = m * k
        let shCoeffs = (config.rgbSHDegree + 1) * (config.rgbSHDegree + 1)

        let shape3D = shapeRaw.reshaped([m, k, 10]).asType(.float32)
        let rawXYZ = shape3D[0..., 0..., 0..<3]
        let rawQuat = shape3D[0..., 0..., 3..<7]
        let rawScale = shape3D[0..., 0..., 7..<10]

        let colorDim = 1 + shCoeffs * 3
        let color3D = colorRaw.reshaped([m, k, colorDim]).asType(.float32)
        let rawOpacity = color3D[0..., 0..., 0..<1]
        var rawSH = color3D[0..., 0..., 1..<colorDim].reshaped([m, k, shCoeffs, 3])

        let xyzCenter = (MLX.sigmoid(rawXYZ) * 2.0 - 1.0) * config.regionScaling
            + regionCoords.asType(.float32).expandedDimensions(axis: 1)

        let quatNorm = MLX.sqrt(MLX.maximum(MLX.sum(rawQuat * rawQuat, axis: -1, keepDims: true), 1e-12))
        let quat = rawQuat / quatNorm

        let shiftedScale = rawScale + config.scalingLogitBias
        var scaling: MLXArray
        switch config.scalingActivation {
        case .sigmoid:
            scaling = MLX.sigmoid(shiftedScale)
        case .exp:
            scaling = MLX.exp(shiftedScale)
        }
        scaling = scaling * config.scalingScalar
        if config.minScaling > 1e-8 {
            let ms2 = config.minScaling * config.minScaling
            scaling = MLX.sqrt(scaling * scaling + ms2)
        }

        let opacity: MLXArray
        if config.useUnitOpacity {
            opacity = MLXArray.ones([m, k, 1], dtype: .float32)
        } else {
            opacity = MLX.sigmoid(config.opacityLogitScale * rawOpacity + config.opacityLogitBias)
        }

        if config.boundOutputRGB {
            rawSH = FLiToSHConstants.rgbToSH(MLX.sigmoid(rawSH))
        }

        return FLiToGaussians(
            xyz: xyzCenter.reshaped([total, 3]),
            scaling: scaling.reshaped([total, 3]),
            quaternion: quat.reshaped([total, 4]),
            opacity: opacity.reshaped([total, 1]),
            rgbSH: rawSH.reshaped([total, shCoeffs, 3]),
            shDegree: config.rgbSHDegree
        )
    }

    private func buildVoxelPlans(
        coords: MLXArray,
        qSeqLens: [Int]
    ) -> [[VoxelAttentionPlan?]] {
        guard config.selfAttnType == "localized_voxel", !config.selfCellWidths.isEmpty else {
            return Array(repeating: Array(repeating: nil, count: config.perceiverNumSelfAttn), count: config.perceiverNumBlocks)
        }

        struct PlanKey: Hashable {
            let widthBits: UInt32
            let shiftBits: UInt32
        }

        var cache: [PlanKey: VoxelAttentionPlan] = [:]
        var result: [[VoxelAttentionPlan?]] = []
        result.reserveCapacity(config.perceiverNumBlocks)

        for blockIdx in 0..<config.perceiverNumBlocks {
            let cw = config.selfCellWidths[min(blockIdx, config.selfCellWidths.count - 1)]
            var blockPlans: [VoxelAttentionPlan?] = []
            blockPlans.reserveCapacity(config.perceiverNumSelfAttn)
            for saIdx in 0..<config.perceiverNumSelfAttn {
                let shiftRatio: Float = (saIdx % 2 == 1) ? 0.5 : 0.0
                let key = PlanKey(widthBits: cw.bitPattern, shiftBits: shiftRatio.bitPattern)
                if let cached = cache[key] {
                    blockPlans.append(cached)
                } else {
                    let plan = VoxelPartition.buildPlan(
                        coords: coords,
                        seqLens: qSeqLens,
                        cellWidth: cw,
                        shiftRatio: shiftRatio,
                        maxCellsPerChunk: config.maxCellsPerChunk
                    )
                    cache[key] = plan
                    blockPlans.append(plan)
                }
            }
            result.append(blockPlans)
        }
        return result
    }
}
