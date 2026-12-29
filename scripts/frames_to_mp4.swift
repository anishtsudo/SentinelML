// Encode a folder of equally sized PNG frames, in name order, as an H.264 .mp4 with the
// encoder built into macOS. Used for docs/demo.mp4 (see scripts/make_demo.py).
//
//   swift scripts/frames_to_mp4.swift <frames folder> <out.mp4> <frames per second>

import AVFoundation
import CoreGraphics
import ImageIO

let arguments = CommandLine.arguments
guard arguments.count == 4, let fps = Int32(arguments[3]) else {
    fatalError("usage: frames_to_mp4.swift <frames folder> <out.mp4> <frames per second>")
}
let folder = URL(fileURLWithPath: arguments[1])
let output = URL(fileURLWithPath: arguments[2])
let frames = try FileManager.default
    .contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
    .filter { $0.pathExtension == "png" }
    .sorted { $0.lastPathComponent < $1.lastPathComponent }

func load(_ url: URL) -> CGImage {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
        let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
    else { fatalError("cannot read \(url.path)") }
    return image
}

guard let first = frames.first.map(load) else { fatalError("no PNG frames in \(folder.path)") }
// The writer can leave a temporary copy beside its output, so work in a scratch folder.
let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
let draft = scratch.appendingPathComponent("video.mp4")
let writer = try AVAssetWriter(outputURL: draft, fileType: .mp4)
writer.shouldOptimizeForNetworkUse = true
let input = AVAssetWriterInput(
    mediaType: .video,
    outputSettings: [
        AVVideoCodecKey: AVVideoCodecType.h264,
        AVVideoWidthKey: first.width,
        AVVideoHeightKey: first.height,
        AVVideoCompressionPropertiesKey: [
            AVVideoAverageBitRateKey: 900_000,
            AVVideoMaxKeyFrameIntervalKey: 10 * fps,
            AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
        ],
    ])
let adaptor = AVAssetWriterInputPixelBufferAdaptor(
    assetWriterInput: input,
    sourcePixelBufferAttributes: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        kCVPixelBufferWidthKey as String: first.width,
        kCVPixelBufferHeightKey as String: first.height,
    ])
writer.add(input)
guard writer.startWriting() else { fatalError("\(String(describing: writer.error))") }
writer.startSession(atSourceTime: .zero)

for (number, url) in frames.enumerated() {
    autoreleasepool {
        while !input.isReadyForMoreMediaData { usleep(1000) }
        var made: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &made)
        guard let buffer = made else { fatalError("out of pixel buffers") }
        CVPixelBufferLockBaseAddress(buffer, [])
        let context = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer), width: first.width, height: first.height,
            bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                | CGBitmapInfo.byteOrder32Little.rawValue)!
        context.draw(load(url), in: CGRect(x: 0, y: 0, width: first.width, height: first.height))
        CVPixelBufferUnlockBaseAddress(buffer, [])
        adaptor.append(buffer, withPresentationTime: CMTime(value: CMTimeValue(number), timescale: fps))
    }
}
input.markAsFinished()
let done = DispatchSemaphore(value: 0)
writer.finishWriting { done.signal() }
done.wait()
guard writer.status == .completed else { fatalError("\(String(describing: writer.error))") }
try? FileManager.default.removeItem(at: output)
try FileManager.default.moveItem(at: draft, to: output)
try FileManager.default.removeItem(at: scratch)
print("\(output.lastPathComponent): \(frames.count) frames")
