// 통합 테스트 템플릿 — 사용법은 tools/integration/README.md.
// sdk/swift/Tests/SueoriScoringModelTests/에 복사해서 돌리고, 끝나면 지운다(CI에서 돌지 않게).
// 로컬 HTTP 사이트(127.0.0.1:8765) → loadIOSModel → LiteRTRuntime parity + score()
import Foundation
import SueoriScoring
@testable import SueoriScoringModel
import XCTest

final class IntegrationTests: XCTestCase {
    struct Parity: Decodable {
        struct E2E: Decodable {
            let case_: String
            let expected_score: Double
            enum CodingKeys: String, CodingKey { case case_ = "case", expected_score }
        }
        let inputs: [[[Float]]]
        let keras_logits: [[Double]]
        let expected_scores: [[Double]]
        let expected_pass: [[Bool]]
        let temperature: Double
        let e2e: E2E
    }
    struct Vectors: Decodable {
        struct C: Decodable { let name: String; let reference: [Frame]; let candidate: [Frame] }
        let dtw: [C]
    }

    func testSite() async throws {
        let base = URL(string: "http://127.0.0.1:8765/")!
        let get = { (p: String) in try await ModelLoader.httpGet(base.appendingPathComponent(p)) }
        let par = try JSONDecoder().decode(Parity.self, from: try await get("parity.json"))
        let m = await ModelLoader.loadIOSModel(manifestURL: base.appendingPathComponent("manifest.json"), appVersion: "1.0.0")
        XCTAssertNil(m.loadError)
        let rt = try XCTUnwrap(m.runtime)
        var maxLogit = 0.0, maxScore = 0.0, verdict = 0, total = 0
        for (i, x) in par.inputs.enumerated() {
            let y = try rt.predict(x.flatMap { $0 }).map(Double.init)
            maxLogit = max(maxLogit, zip(y, par.keras_logits[i]).map { abs($0 - $1) }.max()!)
            for t in 0..<y.count {
                let s = Model.score(logits: y, temperature: par.temperature, target: t)
                maxScore = max(maxScore, abs(s - par.expected_scores[i][t]))
                if (s >= 80) == par.expected_pass[i][t] { verdict += 1 }
                total += 1
            }
        }
        let v = try JSONDecoder().decode(Vectors.self, from: try await get("ai-io-v1-vectors.json"))
        let c = v.dtw.first { $0.name == par.e2e.case_ }!
        let req = ScoreRequest(
            word: WordReference(wordKey: "family/mother", type: .dynamicSign, referenceFrames: c.reference),
            capture: c.candidate.enumerated().map {
                CapturedFrame(tMs: Double(33 * $0.offset), hands: [CapturedHand(handedness: "Right", landmarks: $0.element)])
            })
        let r = try ScoringEngine(model: m, platform: .ios, appVersion: "1.0.0").score(req)
        let e2eErr = abs((r.score ?? .nan) - par.e2e.expected_score)
        print("IT_RESULT maxLogitErr=\(maxLogit) maxScoreErr=\(maxScore) verdict=\(verdict)/\(total) e2e method=\(r.method?.rawValue ?? "nil") score=\(r.score ?? .nan) expected=\(par.e2e.expected_score) err=\(e2eErr)")
        XCTAssertLessThanOrEqual(maxLogit, 1e-4)
        XCTAssertLessThanOrEqual(maxScore, 0.1)
        XCTAssertEqual(verdict, total)
        XCTAssertEqual(r.method, .model)
        XCTAssertLessThanOrEqual(e2eErr, 0.1)
    }
}
