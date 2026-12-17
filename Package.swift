// swift-tools-version: 6.3
import PackageDescription

// Standalone package for the FLiTo (Fast High-Fidelity 3D Generation via Image
// Supervision) MLX runtime.
let package = Package(
    name: "FLiTo",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
        .visionOS(.v1),
    ],
    products: [
        .library(
            name: "FLiToRuntime",
            targets: ["FLiToRuntime"]
        ),
        .executable(
            name: "FLiToCLI",
            targets: ["FLiToCLI"]
        ),
    ],
    dependencies: [
        // Accept patch updates in the MLX Swift 0.33 series.
        // 0.33.1 is the minimum supported release.
        .package(url: "https://github.com/ml-explore/mlx-swift", "0.33.1"..<"0.34.0"),
    ],
    targets: [
        .target(
            name: "FLiToRuntime",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]
        ),
        .executableTarget(
            name: "FLiToCLI",
            dependencies: [
                "FLiToRuntime",
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "FLiToRuntimeTests",
            dependencies: [
                "FLiToRuntime",
                "FLiToCLI",
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
    ]
)
