import CoreGraphics
import Foundation
import ImageIO
import MLX

/// Preprocessed RGBA image tensors formatted for `SpatialDINOv2` in NHWC layout.
public struct FLiToImageInputs {
    /// Premultiplied RGB tensor `[1, imageSize, imageSize, 3]` in `[0, 1]`.
    public let premultipliedRGB: MLXArray
    /// Alpha matte `[1, imageSize, imageSize, 1]` in `[0, 1]`.
    public let alpha: MLXArray
    /// Combined RGBA tensor `[1, imageSize, imageSize, 4]` with premultiplied RGB channels and alpha.
    public let rgba: MLXArray

    public init(premultipliedRGB: MLXArray, alpha: MLXArray, rgba: MLXArray) {
        self.premultipliedRGB = premultipliedRGB
        self.alpha = alpha
        self.rgba = rgba
    }
}

/// CoreGraphics-backed image loader and preprocessor converting images into 518x518 NHWC FLiTo inputs.
public struct FLiToImageProcessor: Sendable {
    public enum FitMode: Sendable, Equatable {
        /// Resize while preserving aspect ratio on a transparent canvas (`alpha = 0` outside bounds).
        case aspectFit
        /// Stretch directly to `(imageSize, imageSize)`.
        case stretch
    }

    public let imageSize: Int
    public let fitMode: FitMode

    public init(imageSize: Int = 518, fitMode: FitMode = .aspectFit) {
        self.imageSize = imageSize
        self.fitMode = fitMode
    }

    /// Loads an image file from `url` and preprocesses it into FLiTo NHWC tensors.
    public func preprocess(imageURL: URL, fitMode overrideFitMode: FitMode? = nil) throws -> FLiToImageInputs {
        guard let source = CGImageSourceCreateWithURL(imageURL as CFURL, nil) else {
            throw FLiToError.imageLoadFailed("Unable to open image source at \(imageURL.path)")
        }
        guard let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw FLiToError.imageLoadFailed("Unable to decode primary image at \(imageURL.path)")
        }
        return try preprocess(cgImage: cgImage, fitMode: overrideFitMode)
    }

    /// Converts a `CGImage` into `[1, imageSize, imageSize, 3]` premultiplied RGB and `[1, imageSize, imageSize, 1]` alpha.
    public func preprocess(cgImage: CGImage, fitMode overrideFitMode: FitMode? = nil) throws -> FLiToImageInputs {
        let size = imageSize
        guard size > 0 else {
            throw FLiToError.imageProcessingFailed("imageSize must be positive, got \(size)")
        }

        let resolvedFitMode = overrideFitMode ?? fitMode
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bytesPerPixel = 4
        let bytesPerRow = size * bytesPerPixel
        var pixels = [UInt8](repeating: 0, count: size * bytesPerRow)

        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        let drew = pixels.withUnsafeMutableBytes { ptr -> Bool in
            guard let baseAddress = ptr.baseAddress,
                  let context = CGContext(
                      data: baseAddress,
                      width: size,
                      height: size,
                      bitsPerComponent: 8,
                      bytesPerRow: bytesPerRow,
                      space: colorSpace,
                      bitmapInfo: bitmapInfo
                  )
            else {
                return false
            }

            context.clear(CGRect(x: 0, y: 0, width: size, height: size))
            context.interpolationQuality = .high

            let drawRect = Self.destinationRect(
                sourceWidth: cgImage.width,
                sourceHeight: cgImage.height,
                targetSize: size,
                fitMode: resolvedFitMode
            )
            context.draw(cgImage, in: drawRect)
            return true
        }

        guard drew else {
            throw FLiToError.imageProcessingFailed("Failed to create CGContext for image resizing")
        }

        return makeInputs(fromPremultipliedRGBA8: pixels, width: size, height: size)
    }

    /// Builds inputs from an in-memory premultiplied RGBA8 buffer of shape `[height, width, 4]`.
    public func makeInputs(
        fromPremultipliedRGBA8 bytes: [UInt8],
        width: Int,
        height: Int
    ) -> FLiToImageInputs {
        let expected = width * height * 4
        precondition(bytes.count == expected, "Expected \(expected) bytes, got \(bytes.count)")

        var floats = [Float](repeating: 0, count: expected)
        let inv255: Float = 1.0 / 255.0
        for i in 0..<expected {
            floats[i] = Float(bytes[i]) * inv255
        }

        let rgba = MLXArray(floats, [1, height, width, 4])
        let rgb = rgba[0..., 0..., 0..., 0..<3]
        let alpha = rgba[0..., 0..., 0..., 3..<4]
        return FLiToImageInputs(premultipliedRGB: rgb, alpha: alpha, rgba: rgba)
    }

    /// Builds inputs from straight RGB `[H, W, 3]` and optional alpha `[H, W, 1]` buffers in `[0, 1]`.
    public func makeInputs(
        fromStraightRGB rgb: MLXArray,
        alpha: MLXArray? = nil
    ) -> FLiToImageInputs {
        let batchedRGB = rgb.ndim == 3 ? rgb.expandedDimensions(axis: 0) : rgb
        let b = batchedRGB.shape[0]
        let h = batchedRGB.shape[1]
        let w = batchedRGB.shape[2]
        let a: MLXArray
        if let alpha {
            let batchedAlpha = alpha.ndim == 3 ? alpha.expandedDimensions(axis: 0) : alpha
            a = batchedAlpha
        } else {
            a = MLXArray.ones([b, h, w, 1], dtype: batchedRGB.dtype)
        }
        let premul = batchedRGB * a
        let rgba = concatenated([premul, a], axis: -1)
        return FLiToImageInputs(premultipliedRGB: premul, alpha: a, rgba: rgba)
    }

    /// Deterministic synthetic RGBA silhouette (opaque centered disk/square gradient) for tests and `--synthetic-smoke`.
    public func syntheticInputs() -> FLiToImageInputs {
        let size = imageSize
        var rgba = [Float](repeating: 0, count: size * size * 4)
        let half = Float(size) * 0.5
        let radius = Float(size) * 0.35

        for y in 0..<size {
            let dy = Float(y) + 0.5 - half
            for x in 0..<size {
                let dx = Float(x) + 0.5 - half
                let dist = sqrtf(dx * dx + dy * dy)
                let idx = (y * size + x) * 4
                if dist <= radius {
                    let u = (dx / radius + 1.0) * 0.5
                    let v = (dy / radius + 1.0) * 0.5
                    let r: Float = 0.25 + 0.65 * u
                    let g: Float = 0.30 + 0.60 * v
                    let b: Float = 0.85 - 0.50 * (u * v)
                    let a: Float = 1.0
                    rgba[idx + 0] = r * a
                    rgba[idx + 1] = g * a
                    rgba[idx + 2] = b * a
                    rgba[idx + 3] = a
                }
            }
        }

        let tensor = MLXArray(rgba, [1, size, size, 4])
        let rgb = tensor[0..., 0..., 0..., 0..<3]
        let alpha = tensor[0..., 0..., 0..., 3..<4]
        return FLiToImageInputs(premultipliedRGB: rgb, alpha: alpha, rgba: tensor)
    }

    private static func destinationRect(
        sourceWidth: Int,
        sourceHeight: Int,
        targetSize: Int,
        fitMode: FitMode
    ) -> CGRect {
        let target = CGFloat(targetSize)
        switch fitMode {
        case .stretch:
            return CGRect(x: 0, y: 0, width: target, height: target)
        case .aspectFit:
            let w = CGFloat(max(sourceWidth, 1))
            let h = CGFloat(max(sourceHeight, 1))
            let scale = min(target / w, target / h)
            let scaledW = w * scale
            let scaledH = h * scale
            let originX = (target - scaledW) * 0.5
            let originY = (target - scaledH) * 0.5
            return CGRect(x: originX, y: originY, width: scaledW, height: scaledH)
        }
    }
}
