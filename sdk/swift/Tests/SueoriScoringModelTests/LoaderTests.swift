// iOS 로더: 매니페스트 → labels·모델 파일 sha256 → 런타임 생성 → 엔진 연결 (웹 tfjs.test.mjs·Android loader_test.dart와 같은 시나리오)
import CryptoKit
import Foundation
import SueoriScoring
@testable import SueoriScoringModel
import XCTest

private let root = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    .deletingLastPathComponent().deletingLastPathComponent()

private func json(_ path: String) -> [String: Any] {
    try! JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent(path))) as! [String: Any]
}
private func sha(_ d: Data) -> String { SHA256.hash(data: d).map { String(format: "%02x", $0) }.joined() }
private func enc(_ o: Any) -> Data { try! JSONSerialization.data(withJSONObject: o) }

private let cases = json("vectors/model-gate-cases.json")
private let base = (cases["gate"] as! [[String: Any]]).first { $0["name"] as! String == "ios_use_model" }!
private let labelsBytes = enc(base["labels"]!)
private let modelBytes = Data((0..<64).map { UInt8($0) }) // 가짜 .tflite — 런타임은 주입한다

private struct FakeRuntime: ModelRuntime {
    func predict(_ input: [Float]) throws -> [Float] { [5, 0, 0] } // family/mother(index 0) 고득점
}

private final class Site: @unchecked Sendable {
    var files: [String: Data] = [:]
    var seen: [String] = []
    var runtimeBytes: Data?
    let manifestStatus: Int

    init(ios: [String: Any] = [:], labelsSha: String? = nil, modelSha: String? = nil, manifestStatus: Int = 200) {
        self.manifestStatus = manifestStatus
        var manifest = base["manifest"] as! [String: Any]
        manifest["labels_url"] = "v1/labels.json"
        manifest["labels_sha256"] = labelsSha ?? sha(labelsBytes)
        var art: [String: Any] = [
            "url": "v1/ios/model.tflite",
            "files": [["path": "model.tflite", "sha256": modelSha ?? sha(modelBytes)]],
        ]
        art.merge(ios) { $1 }
        manifest["artifacts"] = ["ios": art]
        files = [
            "https://cdn.test/models/manifest.json": enc(manifest),
            "https://cdn.test/models/v1/labels.json": labelsBytes,
            "https://cdn.test/models/v1/ios/model.tflite": modelBytes,
        ]
    }

    func load(appVersion: String? = "1.2.0", createRuntime: ModelLoader.CreateRuntime? = nil) async -> LoadedModel {
        await ModelLoader.loadIOSModel(
            manifestURL: URL(string: "https://cdn.test/models/manifest.json")!, appVersion: appVersion,
            fetch: { url in
                self.seen.append(url.absoluteString)
                guard let b = self.files[url.absoluteString],
                      !(url.lastPathComponent == "manifest.json" && self.manifestStatus != 200) else { throw LoaderError.http(404) }
                return b
            },
            createRuntime: createRuntime ?? { b in
                self.runtimeBytes = b
                return FakeRuntime()
            })
    }
}

// 좌표는 JSONDecoder로 읽는다(JSONSerialization은 1 ulp 오차, Engine.swift 머리말). 매니페스트 조립에만 JSONSerialization을 쓴다
private struct Vectors: Decodable {
    struct Case: Decodable { let name: String; let reference: [Frame]; let candidate: [Frame] }
    let dtw: [Case]
}
private let request: ScoreRequest = {
    let v = try! JSONDecoder().decode(Vectors.self, from: Data(contentsOf: root.appendingPathComponent("vectors/ai-io-v1-vectors.json")))
    let c = v.dtw.first { $0.name == "same_motion_slower_noisy" }!
    return ScoreRequest(
        word: WordReference(wordKey: "family/mother", type: .dynamicSign, referenceFrames: c.reference),
        capture: c.candidate.enumerated().map { CapturedFrame(tMs: Double(33 * $0.offset), hands: [CapturedHand(handedness: "Right", landmarks: $0.element)]) })
}()
private func score(_ m: LoadedModel, appVersion: String? = "1.2.0") throws -> ScoreResult {
    try ScoringEngine(model: m, platform: .ios, appVersion: appVersion).score(request)
}

final class LoaderTests: XCTestCase {
    func testLoadsVerifiedBytesAndScoresWithModel() async throws {
        let s = Site()
        let m = await s.load()
        XCTAssertNil(m.loadError)
        XCTAssertEqual(s.runtimeBytes, modelBytes)
        let r = try score(m)
        XCTAssertEqual(r.method, .model)
        XCTAssertNil(r.fallbackReason)
    }

    func testShaMismatchFallsBack() async throws {
        for s in [Site(labelsSha: String(repeating: "0", count: 64)), Site(modelSha: String(repeating: "0", count: 64))] {
            let m = await s.load()
            XCTAssertEqual(m.loadError, .shaMismatch)
            XCTAssertEqual(try score(m).fallbackReason, .shaMismatch)
        }
        // 매니페스트의 sha256은 대소문자를 가리지 않는다(웹·Android 로더와 같음)
        let upper = await Site(modelSha: sha(modelBytes).uppercased()).load()
        XCTAssertNil(upper.loadError)
    }

    func testLoadFailedCases() async throws {
        let noManifest = await Site(manifestStatus: 404).load()
        XCTAssertEqual(noManifest.loadError, .loadFailed)
        let unlisted = await Site(ios: ["files": [Any]()]).load()
        XCTAssertEqual(unlisted.loadError, .loadFailed)
        XCTAssertEqual(try score(unlisted).fallbackReason, .loadFailed)
        let broken = await Site().load(createRuntime: { _ in throw LoaderError.inputShape([-1, 32, 63]) })
        XCTAssertEqual(broken.loadError, .loadFailed)
    }

    func testDisabledOrOldAppDoesNotDownloadModel() async throws {
        for (o, appVersion, reason): ([String: Any], String, FallbackReason) in [
            (["enabled": false], "1.2.0", .modelDisabled),
            (["min_app_version": "1.2.0"], "1.1.9", .appVersion),
        ] {
            let s = Site(ios: o)
            let m = await s.load(appVersion: appVersion)
            XCTAssertNil(m.runtime)
            XCTAssertNil(m.loadError)
            XCTAssertFalse(s.seen.contains { $0.contains("/ios/") }, s.seen.joined(separator: ","))
            XCTAssertEqual(try score(m, appVersion: appVersion).fallbackReason, reason)
        }
    }
}
