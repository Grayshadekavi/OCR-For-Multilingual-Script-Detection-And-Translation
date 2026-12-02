import Foundation
import Vision
import AppKit

func main() {
    let args = CommandLine.arguments
    if args.count < 2 {
        exit(1)
    }
    let path = args[1]
    guard let img = NSImage(contentsOfFile: path),
          let cgImg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        exit(2)
    }

    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.recognitionLanguages = ["hi-IN", "mr-IN", "en-US", "ar-SA"]
    req.usesLanguageCorrection = false

    let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
    do {
        try handler.perform([req])
    } catch {
        exit(3)
    }

    var out: [[String: Any]] = []
    let w = Double(cgImg.width)
    let h = Double(cgImg.height)
    for obs in req.results ?? [] {
        if let top = obs.topCandidates(1).first {
            let bb = obs.boundingBox
            // Vision bbox origin is bottom-left normalized; convert to top-left pixel coords
            let x = bb.origin.x * w
            let y = (1.0 - bb.origin.y - bb.size.height) * h
            let bw = bb.size.width * w
            let bh = bb.size.height * h
            out.append([
                "text": top.string,
                "confidence": Double(top.confidence),
                "bbox": [Int(x), Int(y), Int(bw), Int(bh)]
            ])
        }
    }

    if let data = try? JSONSerialization.data(withJSONObject: out, options: []),
       let jsonStr = String(data: data, encoding: .utf8) {
        print(jsonStr)
    } else {
        print("[]")
    }
}

main()
