import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count > 1 else {
    fputs("Usage: vision-ocr <image-path>\n", stderr)
    exit(1)
}

let path = CommandLine.arguments[1]
guard let img = NSImage(contentsOfFile: path),
      let cgImg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fputs("Failed to load image: \(path)\n", stderr)
    exit(1)
}

var lines: [[String: Any]] = []
let request = VNRecognizeTextRequest { req, _ in
    guard let obs = req.results as? [VNRecognizedTextObservation] else { return }
    for o in obs {
        guard let top = o.topCandidates(1).first else { continue }
        let b = o.boundingBox
        lines.append([
            "text": top.string,
            "confidence": round(Double(top.confidence) * 1000) / 1000,
            "x": round(Double(b.origin.x) * 1000) / 1000,
            "y": round(Double(1.0 - b.origin.y - b.size.height) * 1000) / 1000,
            "w": round(Double(b.size.width) * 1000) / 1000,
            "h": round(Double(b.size.height) * 1000) / 1000,
        ])
    }
}
request.recognitionLevel = .accurate
request.usesLanguageCorrection = true

let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
try? handler.perform([request])

let payload: [String: Any] = [
    "width": cgImg.width,
    "height": cgImg.height,
    "lineCount": lines.count,
    "lines": lines,
]
if let data = try? JSONSerialization.data(withJSONObject: payload, options: []),
   let str = String(data: data, encoding: .utf8) {
    print(str)
}
