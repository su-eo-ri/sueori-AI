// 모델 사용 판단(스펙 §7·§7.0·§7.1)과 모델 점수(§6). 외부 의존성 없음.
//
// 매니페스트·labels를 내려받고 sha256을 확인하는 건 로더(런타임 어댑터) 몫이다. 로더가 실패하면 loadError로 알려 준다.
// 매니페스트·labels는 JSONDecoder로 읽는다(JSONSerialization 금지 — Engine.swift 머리말). 판단 결과는 세 SDK가 같아야 한다
// (vectors/model-gate-cases.json).
import Foundation

public enum Platform: String, Sendable {
    case web, android, ios
}

/// 배포 매니페스트(§7.1)
public struct Manifest: Decodable, Sendable {
    public struct Artifact: Decodable, Sendable {
        public let url: String?
        public let enabled: Bool?
        public let minAppVersion: String?
        enum CodingKeys: String, CodingKey { case url, enabled, minAppVersion = "min_app_version" }
    }
    public struct DisabledWord: Decodable, Sendable {
        public let wordKey: String
        enum CodingKeys: String, CodingKey { case wordKey = "word_key" }
    }
    public let specVersion: String
    public let modelVersion: String
    public let enabled: Bool?
    public let disabledWords: [DisabledWord]?
    public let artifacts: [String: Artifact]
    enum CodingKeys: String, CodingKey {
        case specVersion = "spec_version", modelVersion = "model_version", enabled
        case disabledWords = "disabled_words", artifacts
    }
}

/// labels.json(§5)
public struct Labels: Decodable, Sendable {
    public struct Label: Decodable, Sendable {
        public let index: Int
        public let wordKey: String?
        public let name: String?
        enum CodingKeys: String, CodingKey { case index, wordKey = "word_key", name }
    }
    public let specVersion: String
    public let modelVersion: String
    public let temperature: Double
    public let labels: [Label]
    enum CodingKeys: String, CodingKey {
        case specVersion = "spec_version", modelVersion = "model_version", temperature, labels
    }
}

public enum GateResult: Equatable, Sendable {
    case use(index: Int, temperature: Double, modelVersion: String)
    case fallback(FallbackReason)
}

public enum Model {
    /// "1.2.10" → [1, 2, 10]. 숫자·점 외 문자가 있으면 nil(→ 폴백)
    static func parseVersion(_ v: String) -> [Int]? {
        let parts = v.split(separator: ".", omittingEmptySubsequences: false)
        guard !parts.isEmpty, parts.allSatisfy({ !$0.isEmpty && $0.allSatisfy(\.isASCIIDigit) }) else { return nil }
        return parts.map { Int($0)! }
    }

    static func versionAtLeast(_ have: String, _ min: String) -> Bool {
        guard let a = parseVersion(have), let b = parseVersion(min) else { return false }
        for i in 0..<max(a.count, b.count) {
            let x = i < a.count ? a[i] : 0, y = i < b.count ? b[i] : 0
            if x != y { return x > y }
        }
        return true
    }

    /// 모델을 쓸지 판단한다. 순서는 model-gate-cases.json `description`과 같다.
    public static func gate(manifest: Manifest?, labels: Labels?, platform: Platform, appVersion: String?,
                            wordKey: String, enableModel: Bool = true, loadError: FallbackReason? = nil) -> GateResult {
        if !enableModel { return .fallback(.modelDisabled) }
        if let e = loadError { return .fallback(e) }
        guard let manifest, let labels else { return .fallback(.modelNotConfigured) }
        if manifest.specVersion != Spec.specVersion || labels.specVersion != Spec.specVersion { return .fallback(.specMismatch) }
        let tau = labels.temperature
        if labels.modelVersion != manifest.modelVersion || !(tau.isFinite && tau > 0) { return .fallback(.loadFailed) }
        guard manifest.enabled != false, let artifact = manifest.artifacts[platform.rawValue], artifact.enabled != false else {
            return .fallback(.modelDisabled)
        }
        if let min = artifact.minAppVersion, !(appVersion.map { versionAtLeast($0, min) } ?? false) {
            return .fallback(.appVersion)
        }
        if (manifest.disabledWords ?? []).contains(where: { $0.wordKey == wordKey }) { return .fallback(.wordDisabled) }
        guard let label = labels.labels.first(where: { $0.wordKey == wordKey && $0.name != "other" }) else {
            return .fallback(.wordNotInModel)
        }
        return .use(index: label.index, temperature: tau, modelVersion: manifest.modelVersion)
    }

    /// §6 점수: `100 × softmax(logits / τ)[target]` (Double, 최댓값을 빼서 계산)
    public static func score(logits: [Double], temperature: Double, target: Int) -> Double {
        var maxZ = -Double.infinity
        for z in logits { maxZ = max(maxZ, z / temperature) }
        var sum = 0.0
        for z in logits { sum += exp(z / temperature - maxZ) }
        return 100.0 * exp(logits[target] / temperature - maxZ) / sum
    }
}

private extension Character {
    var isASCIIDigit: Bool { ("0"..."9").contains(self) }
}
