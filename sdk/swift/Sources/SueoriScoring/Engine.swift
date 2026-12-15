// 채점 엔진 — 앱이 호출하는 공개 API. 설계: 볼트 `06-AI/수어리 - 채점 SDK 설계 (초안).md`.
//
// 옵션 model이 없으면 폴백 전용(0.1과 같음). 있으면 §7 판단(Model.swift)을 통과한 단어만 모델로 채점하고
// 나머지는 폴백한다. score() 모양은 0.1과 같다.
//
// ⚠️ 기준 데이터(BE 응답 JSON)는 **JSONDecoder**로 읽을 것. Foundation `JSONSerialization`은 일부 실수를 마지막 비트
// 하나 다르게 읽어서(실측 72,468개 중 285개) 다른 플랫폼과 점수가 미세하게 달라질 수 있다(허용 오차 안이지만 비트 일치가 깨짐).

/// 정적(지문자) / 동적(단어). rawValue는 세 SDK 공통 문자열
public enum WordType: String, Sendable {
    case staticSign = "static"
    case dynamicSign = "dynamic"
}

public struct WordReference {
    /// 단어 정본 키(예: "family/husband"). 모델 라벨·disabled_words 대조에 쓴다
    public let wordKey: String
    public let type: WordType
    /// 기준 프레임들. 정적은 길이 1. 각 프레임은 21개 [x, y, z](MediaPipe 이미지 좌표)
    public let referenceFrames: [Frame]
    /// 기준 프레임별 시각(ms). 녹화 길이 계산에 쓴다(없으면 3초)
    public let referenceTMs: [Double]?

    public init(wordKey: String, type: WordType, referenceFrames: [Frame], referenceTMs: [Double]? = nil) {
        self.wordKey = wordKey
        self.type = type
        self.referenceFrames = referenceFrames
        self.referenceTMs = referenceTMs
    }
}

public struct CapturedHand {
    /// MediaPipe handedness 라벨("Left"/"Right"). 없으면 nil
    public let handedness: String?
    public let landmarks: Frame
    public init(handedness: String?, landmarks: Frame) {
        self.handedness = handedness
        self.landmarks = landmarks
    }
}

public struct CapturedFrame {
    /// 프레임 캡처 시각(ms, 추론 완료 시각이 아님)
    public let tMs: Double
    /// 잡힌 손 전부. 손이 없으면 빈 배열
    public let hands: [CapturedHand]
    public init(tMs: Double, hands: [CapturedHand]) {
        self.tMs = tMs
        self.hands = hands
    }
}

public struct FrameSize {
    public let width: Int
    public let height: Int
    public let rotation: Int
    public init(width: Int, height: Int, rotation: Int = 0) {
        self.width = width
        self.height = height
        self.rotation = rotation
    }
}

public struct ScoreRequest {
    public let word: WordReference
    public let capture: [CapturedFrame]
    /// 0.1은 받기만 한다(스펙 TODO-7 종횡비 보정 대비)
    public let frameSize: FrameSize?
    /// 0.1은 받기만 한다
    public let inputMirrored: Bool?

    public init(word: WordReference, capture: [CapturedFrame], frameSize: FrameSize? = nil, inputMirrored: Bool? = nil) {
        self.word = word
        self.capture = capture
        self.frameSize = frameSize
        self.inputMirrored = inputMirrored
    }
}

/// rawValue는 세 SDK 공통 문자열(BE 저장·로그용)
public enum ScoreStatus: String, Sendable {
    case ok
    case noHand = "no_hand"
    case insufficientFrames = "insufficient_frames"
    case invalid
}

public enum ScoreMethod: String, Sendable {
    case model, dtw, distance
}

public enum FallbackReason: String, Sendable {
    case modelNotConfigured = "model_not_configured"
    case modelDisabled = "model_disabled"
    case wordNotInModel = "word_not_in_model"
    case wordDisabled = "word_disabled"
    case loadFailed = "load_failed"
    case shaMismatch = "sha_mismatch"
    case specMismatch = "spec_mismatch"
    case appVersion = "app_version"
}

public struct ScoreResult: Equatable {
    public let status: ScoreStatus
    /// 0~100. status가 ok일 때만
    public let score: Double?
    public var passed: Bool { score.map { $0 >= Spec.passThreshold } ?? false }
    public var threshold: Double { Spec.passThreshold }
    public let method: ScoreMethod?
    /// 모델을 쓰지 않은 이유(모델 채점이면 nil). 옵션 model이 없으면 modelNotConfigured
    public let fallbackReason: FallbackReason?
    /// 폴백에서 좌우 반전 쪽을 썼는지(스펙 §10.5)
    public let mirrored: Bool
    /// 채점에 쓴 손(handedness 라벨, 없으면 "")
    public let track: String?
    public var specVersion: String { Spec.specVersion }
    public let modelVersion: String?
    public var sdkVersion: String { Spec.sdkVersion }
    /// 폴백: "distance" 또는 "avgCost"·"pathLength" / 모델: "targetProbability"(0~1)
    public let details: [String: Double]

    static func empty(_ status: ScoreStatus, _ reason: FallbackReason?) -> ScoreResult {
        ScoreResult(status: status, score: nil, method: nil, fallbackReason: reason,
                    mirrored: false, track: nil, modelVersion: nil, details: [:])
    }

    /// 세 SDK 공통 필드 이름(TS ScoreResult와 같음)
    public func toDictionary() -> [String: Any?] {
        [
            "status": status.rawValue, "score": score, "passed": passed, "threshold": threshold,
            "method": method?.rawValue, "fallbackReason": fallbackReason?.rawValue, "mirrored": mirrored,
            "track": track, "specVersion": specVersion, "modelVersion": modelVersion, "sdkVersion": sdkVersion,
            "details": details,
        ]
    }
}

/// 모델 런타임 어댑터(LiteRT). 입력은 [1, 32, 63] float32를 펼친 것(길이 2016), 출력은 로짓 [K]
public protocol ModelRuntime {
    func predict(_ input: [Float]) throws -> [Float]
}

/// 로더가 준비한 모델. 로더는 sha256까지 확인하고, 실패하면 loadError만 채운다
public struct LoadedModel {
    public let manifest: Manifest?
    public let labels: Labels?
    public let runtime: ModelRuntime?
    public let loadError: FallbackReason?
    public init(manifest: Manifest?, labels: Labels?, runtime: ModelRuntime?, loadError: FallbackReason? = nil) {
        self.manifest = manifest
        self.labels = labels
        self.runtime = runtime
        self.loadError = loadError
    }
}

public final class ScoringEngine {
    let enableModel: Bool
    let model: LoadedModel?
    let platform: Platform
    let appVersion: String?

    /// model이 없으면 폴백 전용. platform은 매니페스트 artifacts 키, appVersion은 min_app_version 비교용.
    /// enableModel이 false면 항상 폴백. manifestURL은 로더(다음 단계)에서 쓰는 자리라 지금은 무시한다
    public init(manifestURL: String? = nil, enableModel: Bool = true, model: LoadedModel? = nil,
                platform: Platform = .ios, appVersion: String? = nil) {
        self.enableModel = enableModel
        self.model = model
        self.platform = platform
        self.appVersion = appVersion
    }

    public var specVersion: String { Spec.specVersion }
    public var sdkVersion: String { Spec.sdkVersion }

    /// 동적 단어 녹화 길이(스펙 §10.3). 기준 시각이 없으면 3000ms
    public func recordingDurationMs(_ word: WordReference) -> Int {
        guard let t = word.referenceTMs, let first = t.first, let last = t.last else { return Spec.defaultRecordingMs }
        return Core.recordingDurationMs(firstTMs: first, lastTMs: last)
    }

    /// 채점. 트랙(손)마다 채점해 최고점을 쓴다(동점이면 먼저 나타난 손).
    /// 정적 단어는 트랙의 가운데 프레임 1장, 동적 단어는 트랙 전체(유효 프레임 8개 이상)를 쓴다.
    /// 기준 데이터가 잘못되면 InvalidInput을 던진다(앱·콘텐츠 오류). 사용자 입력 문제는 status로 돌려준다.
    public func score(_ request: ScoreRequest) throws -> ScoreResult {
        let word = request.word
        guard !word.referenceFrames.isEmpty else { throw InvalidInput(message: "기준 프레임이 없음") }
        try word.referenceFrames.forEach(Core.checkFrame)

        var order: [String] = []
        var byLabel: [String: [Frame]] = [:]
        for fr in request.capture {
            for hand in fr.hands {
                let label = hand.handedness ?? ""
                if byLabel[label] == nil {
                    byLabel[label] = []
                    order.append(label)
                }
                byLabel[label]!.append(hand.landmarks)
            }
        }
        let isDynamic = word.type == .dynamicSign
        var gate: GateResult? = nil
        var reason: FallbackReason?
        if let m = model {
            var g = Model.gate(manifest: m.manifest, labels: m.labels, platform: platform, appVersion: appVersion,
                               wordKey: word.wordKey, enableModel: enableModel, loadError: m.loadError)
            // 로더는 이 플랫폼에서 꺼진 모델을 내려받지 않는다 → 런타임이 없다는 건 모델을 쓸 단어에서만 오류다
            if case .use = g, m.runtime == nil { g = .fallback(.loadFailed) }
            gate = g
            if case let .fallback(r) = g { reason = r }
        } else {
            reason = enableModel ? .modelNotConfigured : .modelDisabled
        }
        if order.isEmpty { return .empty(.noHand, reason) }

        let tracks = order.map { Core.TrackInput(label: $0, frames: byLabel[$0]!) }
        if case let .use(index, tau, modelVersion)? = gate, let m = model {
            do {
                if let best = try scoreModelTracks(tracks, isDynamic, m, index, tau) {
                    return ScoreResult(status: .ok, score: best.score, method: .model, fallbackReason: nil, mirrored: false,
                                       track: best.label, modelVersion: modelVersion,
                                       details: ["targetProbability": best.score / 100])
                }
                // 쓸 수 있는 트랙이 없으면 폴백도 ok가 아니다 → 아래에서 status만 정한다
            } catch {
                reason = .loadFailed  // 추론 오류(§7) → 폴백
            }
        }

        let out = Core.scoreTracks(word.referenceFrames, tracks, dynamic: isDynamic)
        guard let best = out.best else { return .empty(out.sawShort ? .insufficientFrames : .invalid, reason) }

        switch best {
        case let .distance(label, r):
            return ScoreResult(status: .ok, score: r.score, method: .distance, fallbackReason: reason,
                               mirrored: r.mirrored, track: label, modelVersion: nil, details: ["distance": r.distance])
        case let .dtw(label, r):
            return ScoreResult(status: .ok, score: r.score, method: .dtw, fallbackReason: reason,
                               mirrored: r.mirrored, track: label, modelVersion: nil,
                               details: ["avgCost": r.avgCost, "pathLength": Double(r.pathLength)])
        }
    }
}

struct ModelError: Error { let message: String }

/// 트랙별 모델 점수 → 최고점(동점이면 먼저 나타난 트랙). 트랙 거르기는 폴백(scoreTracks)과 같다. 추론 오류는 던진다
func scoreModelTracks(_ tracks: [Core.TrackInput], _ isDynamic: Bool, _ model: LoadedModel, _ target: Int,
                      _ temperature: Double) throws -> (label: String, score: Double)? {
    var best: (label: String, score: Double)? = nil
    let k = model.labels!.labels.count
    for t in tracks where !t.frames.isEmpty {
        guard (try? t.frames.forEach(Core.checkFrame)) != nil else { continue }
        if isDynamic && t.frames.count < Spec.minDynamicFrames { continue }
        let tensor = isDynamic ? try Core.dynamicTensor(t.frames) : try Core.staticTensor(t.frames[t.frames.count / 2])
        let logits = try model.runtime!.predict(tensor.flatMap { $0.map(Float.init) })
        guard logits.count == k else { throw ModelError(message: "로짓 \(logits.count)개 ≠ 라벨 \(k)개") }
        // GPU delegate는 NaN·Infinity를 낼 수 있다 → 추론 오류(§7)로 보고 폴백. labels index가 범위 밖이어도 같다
        guard logits.allSatisfy(\.isFinite), (0..<k).contains(target) else {
            throw ModelError(message: "로짓에 유한수가 아닌 값이 있거나 라벨 index가 범위 밖")
        }
        let score = Model.score(logits: logits.map(Double.init), temperature: temperature, target: target)
        if best == nil || score > best!.score { best = (t.label, score) }
    }
    return best
}
