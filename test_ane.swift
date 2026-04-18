// test_ane.swift
//
// Loads `artefacts/hawp_v2_512.mlpackage`, runs one inference on
// `test_images/tecs_el04.png`, and prints backbone latency + tensor shapes.
//
// Usage:
//   swift test_ane.swift                               # default test image + ALL compute
//   swift test_ane.swift test_images/telefono.png      # specific image
//   swift test_ane.swift test_images/telefono.png ane  # force ANE (cpuAndNeuralEngine)
//   swift test_ane.swift test_images/telefono.png cpu  # cpuOnly
//   swift test_ane.swift test_images/telefono.png gpu  # cpuAndGPU
//
// The model outputs four dense tensors (heads, loi_features,
// loi_features_thin, loi_features_aux). Turning them into lines +
// junctions is a post-processing step; see postprocess.py for the
// reference implementation. This script exists only to verify that
// the .mlpackage loads + runs on-device.

import CoreML
import CoreImage
import Foundation

let args = CommandLine.arguments
let imagePath = args.count > 1 ? args[1] : "test_images/tecs_el04.png"
let computeFlag = args.count > 2 ? args[2].lowercased() : "all"

let computeUnits: MLComputeUnits
switch computeFlag {
case "ane", "ne":   computeUnits = .cpuAndNeuralEngine
case "gpu":         computeUnits = .cpuAndGPU
case "cpu":         computeUnits = .cpuOnly
default:            computeUnits = .all
}

let mlpackageURL = URL(fileURLWithPath: "artefacts/hawp_v2_512.mlpackage")
guard FileManager.default.fileExists(atPath: mlpackageURL.path) else {
    FileHandle.standardError.write("Missing \(mlpackageURL.path) — run convert.py first.\n".data(using: .utf8)!)
    exit(1)
}

let compiledURL: URL
do {
    compiledURL = try MLModel.compileModel(at: mlpackageURL)
} catch {
    FileHandle.standardError.write("Failed to compile mlpackage: \(error)\n".data(using: .utf8)!)
    exit(2)
}

let config = MLModelConfiguration()
config.computeUnits = computeUnits

let model: MLModel
do {
    model = try MLModel(contentsOf: compiledURL, configuration: config)
} catch {
    FileHandle.standardError.write("Failed to load model: \(error)\n".data(using: .utf8)!)
    exit(3)
}

guard let cgImage = loadCGImage(from: imagePath) else {
    FileHandle.standardError.write("Failed to load image at \(imagePath)\n".data(using: .utf8)!)
    exit(4)
}

let resized = resizeToRGB(cgImage, width: 512, height: 512)
let pixelBuffer = try pixelBufferFromCGImage(resized)

let inputName = model.modelDescription.inputDescriptionsByName.keys.first!
let featureValue = MLFeatureValue(pixelBuffer: pixelBuffer)
let inputProvider = try MLDictionaryFeatureProvider(dictionary: [inputName: featureValue])

// Warm-up
for _ in 0..<3 {
    _ = try model.prediction(from: inputProvider)
}

let iterations = 20
let start = DispatchTime.now()
var lastOutput: MLFeatureProvider? = nil
for _ in 0..<iterations {
    lastOutput = try model.prediction(from: inputProvider)
}
let end = DispatchTime.now()
let totalMs = Double(end.uptimeNanoseconds - start.uptimeNanoseconds) / 1_000_000.0
let meanMs = totalMs / Double(iterations)

print("compute_units = \(computeFlag)")
print("image         = \(imagePath) (resized to 512x512 RGB)")
print("iterations    = \(iterations)")
print("mean latency  = \(String(format: "%.2f", meanMs)) ms/inference")

if let out = lastOutput {
    for name in out.featureNames {
        guard let value = out.featureValue(for: name) else { continue }
        if let array = value.multiArrayValue {
            let shape = array.shape.map { $0.stringValue }.joined(separator: "x")
            print("output[\(name)] shape=\(shape) dtype=\(array.dataType.rawValue)")
        }
    }
}

// ---- helpers ----------------------------------------------------------

func loadCGImage(from path: String) -> CGImage? {
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
    return CGImageSourceCreateImageAtIndex(src, 0, nil)
}

func resizeToRGB(_ image: CGImage, width: Int, height: Int) -> CGImage {
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bytesPerRow = width * 4
    guard let ctx = CGContext(
        data: nil,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: bytesPerRow,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
    ) else {
        fatalError("CGContext creation failed")
    }
    ctx.interpolationQuality = .high
    ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
    guard let resized = ctx.makeImage() else { fatalError("resize failed") }
    return resized
}

func pixelBufferFromCGImage(_ image: CGImage) throws -> CVPixelBuffer {
    let width = image.width
    let height = image.height
    let attrs: [CFString: Any] = [
        kCVPixelBufferCGImageCompatibilityKey: true,
        kCVPixelBufferCGBitmapContextCompatibilityKey: true,
    ]
    var pb: CVPixelBuffer?
    let status = CVPixelBufferCreate(
        kCFAllocatorDefault,
        width, height,
        kCVPixelFormatType_32BGRA,
        attrs as CFDictionary,
        &pb
    )
    guard status == kCVReturnSuccess, let pixelBuffer = pb else {
        throw NSError(domain: "test_ane", code: Int(status))
    }
    CVPixelBufferLockBaseAddress(pixelBuffer, [])
    defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let ctx = CGContext(
        data: CVPixelBufferGetBaseAddress(pixelBuffer),
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: CVPixelBufferGetBytesPerRow(pixelBuffer),
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
    )!
    ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
    return pixelBuffer
}
