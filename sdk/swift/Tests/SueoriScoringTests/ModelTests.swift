// 모델 사용 판단(§7)·모델 점수(§6) — 세 SDK 공통 케이스 vectors/model-gate-cases.json
import Foundation
import XCTest
import SueoriScoring

struct GateCases: Decodable {
    struct Expect: Decodable {
        let use: Bool
        let reason: String?
        let index: Int?
        let temperature: Double?
        let model_version: String?
    }
    struct Gate: Decodable {
        let name: String
        let manifest: Manifest?
        let labels: Labels?
        let platform: String
        let app_version: String?
        let word_key: String
        let enable_model: Bool
        let load_error: String?
        let expect: Expect
    }
    struct Score: Decodable {
        let name: String
        let logits: [Double]
        let temperature: Double
        let target: Int
        let expected_score: Double
        let expected_pass: Bool
    }
    let score_tolerance: Double
    let gate: [Gate]
    let score: [Score]

    static let shared: GateCases = {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("vectors/model-gate-cases.json")
        return try! JSONDecoder().decode(GateCases.self, from: Data(contentsOf: url))
    }()
}

struct FakeRuntime: ModelRuntime {
    let fn: ([Float]) throws -> [Float]
    func predict(_ input: [Float]) throws -> [Float] { try fn(input) }
}

final class ModelTests: XCTestCase {
    let C = GateCases.shared

    func testGateCases() {
        XCTAssertEqual(C.gate.count, 23)
        for c in C.gate {
            let r = Model.gate(manifest: c.manifest, labels: c.labels, platform: Platform(rawValue: c.platform)!,
                               appVersion: c.app_version, wordKey: c.word_key, enableModel: c.enable_model,
                               loadError: c.load_error.map { FallbackReason(rawValue: $0)! })
            let e = c.expect
            let want: GateResult = e.use
                ? .use(index: e.index!, temperature: e.temperature!, modelVersion: e.model_version!)
                : .fallback(FallbackReason(rawValue: e.reason!)!)
            XCTAssertEqual(r, want, c.name)
        }
    }

    func testScoreCases() {
        for c in C.score {
            let s = Model.score(logits: c.logits, temperature: c.temperature, target: c.target)
            XCTAssertLessThanOrEqual(abs(s - c.expected_score), C.score_tolerance, c.name)
            XCTAssertEqual(s >= 80, c.expected_pass, c.name)
        }
    }

    // ── 엔진 연결(가짜 런타임) ──
    lazy var dtw = Vectors.cases("dtw").first { $0["name"] as? String == "same_motion_slower_noisy" }!
    lazy var base = C.gate.first { $0.name == "ios_use_model" }!

    func req(_ wordKey: String = "family/mother", _ n: Int? = nil) -> ScoreRequest {
        let cand = Vectors.frames(dtw["candidate"]!)
        let fs = n.map { Array(cand.prefix($0)) } ?? cand
        return ScoreRequest(
            word: WordReference(wordKey: wordKey, type: .dynamicSign, referenceFrames: Vectors.frames(dtw["reference"]!)),
            capture: fs.enumerated().map {
                CapturedFrame(tMs: Double(33 * $0.offset), hands: [CapturedHand(handedness: "Right", landmarks: $0.element)])
            })
    }

    func engine(_ runtime: ModelRuntime?, enableModel: Bool = true) -> ScoringEngine {
        ScoringEngine(enableModel: enableModel, model: LoadedModel(manifest: base.manifest, labels: base.labels, runtime: runtime),
                      platform: .ios)
    }

    func testModelPath() throws {
        var seen: [Float] = []
        let logits: [Float] = [5, 0, -1]
        let r = try engine(FakeRuntime { seen = $0; return logits }).score(req())
        XCTAssertEqual(seen.count, 32 * 63)
        XCTAssertEqual(r.method, .model)
        XCTAssertNil(r.fallbackReason)
        XCTAssertEqual(r.modelVersion, "v0.0.0-test")
        XCTAssertLessThanOrEqual(abs(r.score! - Model.score(logits: [5, 0, -1], temperature: 1.5, target: 0)), 1e-12)
        XCTAssertEqual(r.details["targetProbability"], r.score! / 100)
    }

    func testGateFallbackKeepsReason() throws {
        let r = try engine(FakeRuntime { _ in XCTFail("호출되면 안 됨"); return [] }).score(req("family/sister"))
        XCTAssertEqual(r.method, .dtw)
        XCTAssertEqual(r.fallbackReason, .wordDisabled)
        XCTAssertEqual(r.toDictionary()["fallbackReason"] as? String, "word_disabled")
        XCTAssertNil(r.modelVersion)
        let e = dtw["expected"] as! [String: Any]
        XCTAssertLessThanOrEqual(abs(r.score! - Vectors.num(e["score"]!)), 1e-9)
    }

    func testInferenceErrorFallsBack() throws {
        struct Boom: Error {}
        for rt in [FakeRuntime { _ in throw Boom() }, FakeRuntime { _ in [1, 2] }, FakeRuntime { _ in [.nan, 0, 0] }, FakeRuntime { _ in [.infinity, 0, 0] }] {
            let r = try engine(rt).score(req())
            XCTAssertEqual(r.method, .dtw)
            XCTAssertEqual(r.fallbackReason, .loadFailed)
        }
    }

    func testMissingRuntimeAndDisabled() throws {
        XCTAssertEqual(try engine(nil).score(req()).fallbackReason, .loadFailed)
        XCTAssertEqual(try engine(nil).score(req("family/brother")).fallbackReason, .wordNotInModel) // 런타임은 쓸 단어에서만 필요
        XCTAssertEqual(try engine(FakeRuntime { _ in [0, 0, 0] }, enableModel: false).score(req()).fallbackReason, .modelDisabled)
    }

    func testShortCaptureIsInsufficientEvenWithModel() throws {
        XCTAssertEqual(try engine(FakeRuntime { _ in [0, 0, 0] }).score(req("family/mother", 7)).status, .insufficientFrames)
    }
}
