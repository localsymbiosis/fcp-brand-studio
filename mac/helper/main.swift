// obcine-helper: small command-line tool that uses Apple's built-in frameworks
// (nothing to download). Compiled by mac/install.sh with swiftc.
//
//   obcine-helper sounds   <audio>            -> JSON: sound classes per window (SoundAnalysis)
//   obcine-helper subjects <video> [every_s]  -> JSON: faces / people / salient boxes (Vision)
//   obcine-helper isolate  <in.wav> <out.wav> -> keeps voices, removes music/noise (AUSoundIsolation)
//   obcine-helper cutout   <in.jpg> <out.png> -> person cut-out with a transparent background (Vision)
//   obcine-helper pdfpages <in.pdf> <outdir> [width] -> page-001.png … one image per page (PDFKit)
//   obcine-helper check                       -> JSON: which features work on this Mac
import AppKit
import AVFoundation
import AudioToolbox
import CoreImage
import CoreMedia
import Foundation
import ImageIO
import PDFKit
import SoundAnalysis
import Vision

func emit(_ obj: Any) {
    let data = try! JSONSerialization.data(withJSONObject: obj, options: [])
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write("\n".data(using: .utf8)!)
}

func fail(_ msg: String, _ code: Int32 = 1) -> Never {
    FileHandle.standardError.write((msg + "\n").data(using: .utf8)!)
    exit(code)
}

func r3(_ x: Double) -> Double { (x * 1000).rounded() / 1000 }

// MARK: sounds ---------------------------------------------------------------

final class SoundObserver: NSObject, SNResultsObserving {
    var windows: [[String: Any]] = []
    var error: Error?
    func request(_ request: SNRequest, didProduce result: SNResult) {
        guard let r = result as? SNClassificationResult else { return }
        let s = r.timeRange.start.seconds
        let e = s + r.timeRange.duration.seconds
        let top = r.classifications.filter { $0.confidence >= 0.15 }.prefix(4)
            .map { [$0.identifier, r3($0.confidence)] as [Any] }
        windows.append(["s": r3(s), "e": r3(e), "labels": Array(top)])
    }
    func request(_ request: SNRequest, didFailWithError error: Error) { self.error = error }
}

func sounds(_ path: String) {
    let url = URL(fileURLWithPath: path)
    do {
        let req = try SNClassifySoundRequest(classifierIdentifier: .version1)
        req.windowDuration = CMTime(seconds: 1.5, preferredTimescale: 48000)
        req.overlapFactor = 0.5
        let analyzer = try SNAudioFileAnalyzer(url: url)
        let obs = SoundObserver()
        try analyzer.add(req, withObserver: obs)
        analyzer.analyze()
        if let e = obs.error { fail("sound analysis failed: \(e)") }
        emit(["windows": obs.windows])
    } catch {
        fail("sound analysis failed: \(error)")
    }
}

// MARK: subjects -------------------------------------------------------------

func box(_ r: CGRect, _ kind: String, _ conf: Float) -> [String: Any] {
    // Vision's origin is bottom-left; report top-left like everything else.
    ["kind": kind, "x": r3(Double(r.minX)), "y": r3(Double(1 - r.maxY)),
     "w": r3(Double(r.width)), "h": r3(Double(r.height)), "c": r3(Double(conf))]
}

func subjects(_ path: String, every: Double) {
    let asset = AVURLAsset(url: URL(fileURLWithPath: path))
    let gen = AVAssetImageGenerator(asset: asset)
    gen.appliesPreferredTrackTransform = true
    gen.maximumSize = CGSize(width: 640, height: 640)
    let tol = CMTime(seconds: every / 2, preferredTimescale: 600)
    gen.requestedTimeToleranceBefore = tol
    gen.requestedTimeToleranceAfter = tol
    let duration = CMTimeGetSeconds(asset.duration)
    if !(duration > 0) { fail("no video") }
    var frames: [[String: Any]] = []
    var aspect = 16.0 / 9.0
    var t = 0.0
    while t < duration {
        var actual = CMTime.zero
        guard let img = try? gen.copyCGImage(at: CMTime(seconds: t, preferredTimescale: 600),
                                             actualTime: &actual) else { t += every; continue }
        aspect = Double(img.width) / Double(max(1, img.height))
        let faces = VNDetectFaceRectanglesRequest()
        let people = VNDetectHumanRectanglesRequest()
        people.upperBodyOnly = false
        let salient = VNGenerateAttentionBasedSaliencyImageRequest()
        let handler = VNImageRequestHandler(cgImage: img, options: [:])
        try? handler.perform([faces, people, salient])
        var boxes: [[String: Any]] = []
        for f in faces.results ?? [] { boxes.append(box(f.boundingBox, "face", f.confidence)) }
        for p in people.results ?? [] { boxes.append(box(p.boundingBox, "person", p.confidence)) }
        if let s = salient.results?.first as? VNSaliencyImageObservation {
            for o in s.salientObjects ?? [] { boxes.append(box(o.boundingBox, "salient", o.confidence)) }
        }
        frames.append(["t": r3(CMTimeGetSeconds(actual)), "boxes": boxes])
        t += every
    }
    emit(["aspect": r3(aspect), "frames": frames])
}

// MARK: isolate --------------------------------------------------------------

func isolationUnit() -> AVAudioUnitEffect {
    var desc = AudioComponentDescription()
    desc.componentType = kAudioUnitType_Effect
    desc.componentSubType = 0x766F_6973  // 'vois' = AUSoundIsolation
    desc.componentManufacturer = kAudioUnitManufacturer_Apple
    return AVAudioUnitEffect(audioComponentDescription: desc)
}

func hasIsolation() -> Bool {
    var desc = AudioComponentDescription()
    desc.componentType = kAudioUnitType_Effect
    desc.componentSubType = 0x766F_6973
    desc.componentManufacturer = kAudioUnitManufacturer_Apple
    return AudioComponentFindNext(nil, &desc) != nil
}

func isolate(_ inPath: String, _ outPath: String) {
    if !hasIsolation() { fail("voice isolation is not available on this Mac", 3) }
    do {
        let file = try AVAudioFile(forReading: URL(fileURLWithPath: inPath))
        let fmt = file.processingFormat
        let engine = AVAudioEngine()
        let player = AVAudioPlayerNode()
        let fx = isolationUnit()
        engine.attach(player)
        engine.attach(fx)
        engine.connect(player, to: fx, format: fmt)
        engine.connect(fx, to: engine.mainMixerNode, format: fmt)
        try engine.enableManualRenderingMode(.offline, format: fmt, maximumFrameCount: 4096)
        // parameter 0 = wet/dry mix percent: fully isolated voice
        AudioUnitSetParameter(fx.audioUnit, 0, kAudioUnitScope_Global, 0, 100, 0)
        try engine.start()
        player.scheduleFile(file, at: nil)
        player.play()
        let outFmt = engine.manualRenderingFormat
        guard let buf = AVAudioPCMBuffer(pcmFormat: outFmt,
                                         frameCapacity: engine.manualRenderingMaximumFrameCount)
        else { fail("buffer") }
        let out = try AVAudioFile(forWriting: URL(fileURLWithPath: outPath), settings: outFmt.settings,
                                  commonFormat: outFmt.commonFormat, interleaved: outFmt.isInterleaved)
        let total = file.length
        while engine.manualRenderingSampleTime < total {
            let left = total - engine.manualRenderingSampleTime
            let n = AVAudioFrameCount(min(Int64(buf.frameCapacity), left))
            let status = try engine.renderOffline(n, to: buf)
            switch status {
            case .success: try out.write(from: buf)
            case .insufficientDataFromInputNode, .cannotDoInCurrentContext: continue
            case .error: fail("render error")
            @unknown default: fail("render error")
            }
        }
        player.stop()
        engine.stop()
        emit(["ok": true, "frames": total])
    } catch {
        fail("isolation failed: \(error)")
    }
}

// MARK: main -----------------------------------------------------------------

// Person cut-out of a still (a selfie from the record studio) as a transparent PNG.
func cutout(_ inPath: String, _ outPath: String) {
    guard let image = CIImage(contentsOf: URL(fileURLWithPath: inPath)) else { fail("cannot read \(inPath)") }
    let req = VNGeneratePersonSegmentationRequest()
    req.qualityLevel = .accurate
    req.outputPixelFormat = kCVPixelFormatType_OneComponent8
    do { try VNImageRequestHandler(ciImage: image, options: [:]).perform([req]) } catch { fail("segmentation failed: \(error)") }
    guard let buf = req.results?.first?.pixelBuffer else { fail("no person found") }
    var mask = CIImage(cvPixelBuffer: buf)
    mask = mask.transformed(by: CGAffineTransform(scaleX: image.extent.width / mask.extent.width,
                                                  y: image.extent.height / mask.extent.height))
    let clear = CIImage(color: CIColor(red: 0, green: 0, blue: 0, alpha: 0)).cropped(to: image.extent)
    guard let blend = CIFilter(name: "CIBlendWithMask", parameters: [
        kCIInputImageKey: image, kCIInputBackgroundImageKey: clear, kCIInputMaskImageKey: mask]),
          let out = blend.outputImage else { fail("blend failed") }
    do {
        try CIContext().writePNGRepresentation(of: out.cropped(to: image.extent), to: URL(fileURLWithPath: outPath),
                                               format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)
    } catch { fail("write failed: \(error)") }
    emit(["ok": true, "path": outPath])
}

// Every page of a PDF (an exported presentation) as a PNG, width px wide, on white.
// thumbnail(of:for:) applies the page's rotation, so turned pages come out upright.
func pdfpages(_ inPath: String, _ outDir: String, width: Int) {
    guard let doc = PDFDocument(url: URL(fileURLWithPath: inPath)) else { fail("cannot read \(inPath)") }
    var written = 0
    for i in 0..<doc.pageCount {
        guard let page = doc.page(at: i) else { continue }
        let box = page.bounds(for: .mediaBox)
        let turned = page.rotation % 180 != 0
        let (bw, bh) = turned ? (box.height, box.width) : (box.width, box.height)
        let size = NSSize(width: CGFloat(width), height: (CGFloat(width) * bh / max(1, bw)).rounded())
        let img = page.thumbnail(of: size, for: .mediaBox)
        var rect = NSRect(origin: .zero, size: size)
        guard let cg = img.cgImage(forProposedRect: &rect, context: nil, hints: nil) else { continue }
        let url = URL(fileURLWithPath: outDir).appendingPathComponent(String(format: "page-%03d.png", i + 1))
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) else { continue }
        CGImageDestinationAddImage(dest, cg, nil)
        if CGImageDestinationFinalize(dest) { written += 1 }
    }
    emit(["ok": written > 0, "pages": written])
}

let args = CommandLine.arguments
guard args.count >= 2 else { fail("usage: obcine-helper sounds|subjects|isolate|cutout|check …") }
switch args[1] {
case "sounds" where args.count >= 3: sounds(args[2])
case "subjects" where args.count >= 3: subjects(args[2], every: args.count >= 4 ? Double(args[3]) ?? 0.5 : 0.5)
case "isolate" where args.count >= 4: isolate(args[2], args[3])
case "cutout" where args.count >= 4: cutout(args[2], args[3])
case "pdfpages" where args.count >= 4: pdfpages(args[2], args[3], width: args.count >= 5 ? Int(args[4]) ?? 1920 : 1920)
case "check":
    var soundOK = false
    if (try? SNClassifySoundRequest(classifierIdentifier: .version1)) != nil { soundOK = true }
    emit(["sounds": soundOK, "subjects": true, "isolate": hasIsolation(), "cutout": true])
default: fail("usage: obcine-helper sounds|subjects|isolate|cutout|check …")
}
