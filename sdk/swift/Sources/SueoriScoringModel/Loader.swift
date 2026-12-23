// iOS 모델 로더 + LiteRT 런타임 어댑터(SDK 0.2). Apple 전용 — 폴백 SDK(SueoriScoring)는 의존성 0 그대로.
//
//   let model = await ModelLoader.loadIOSModel(manifestURL: url, appVersion: "1.2.0")
//   let engine = ScoringEngine(model: model, appVersion: "1.2.0")
//
// 매니페스트(§7.1) → labels(sha256) → 이 플랫폼에서 모델을 쓸 수 있을 때만 artifacts.ios.files 전부(sha256) → LiteRT 로드.
// 웹(loadWebModel)·Android(loadAndroidModel)와 순서·폴백 이유가 같다. 실패해도 던지지 않고 loadError를 채운다.
import CryptoKit
import Foundation
import LiteRT
import SueoriScoring

/// LiteRT CompiledModel 어댑터. 입력 [1, 32, 63] float32(펼친 2016개) → 로짓 [K]. ARC가 해제하면 네이티브 자원도 풀린다
public final class LiteRTRuntime: ModelRuntime {
    private let environment: Environment
    private let model: CompiledModel
    private let inputs: [TensorBuffer]
    private let outputs: [TensorBuffer]

    public init(modelData: Data) throws {
        environment = try Environment()
        model = try CompiledModel(data: modelData, environment: environment)
        // 배치 1 고정 변환본만 받는다(PR #17). 동적 배치면 createInputBuffers가 실패한다
        let dims = try model.inputTensorType(inputIndex: 0).layout.dimensions
        guard dims == [1, 32, 63] else { throw LoaderError.inputShape(dims) }
        inputs = try model.createInputBuffers()
        outputs = try model.createOutputBuffers()
    }

    public func predict(_ input: [Float]) throws -> [Float] {
        try inputs[0].write(input)
        try model.run(inputs: inputs, outputs: outputs)
        return try outputs[0].read()
    }
}

enum LoaderError: Error {
    case sha, http(Int), inputShape([Int]), missingFile(String)
}

/// 로더가 읽는 매니페스트 필드(코어 Manifest에 없는 것만)
private struct Locations: Decodable {
    struct File: Decodable {
        let path: String
        let sha256: String?
    }
    struct Artifact: Decodable {
        let url: String?
        let files: [File]?
    }
    let labels_url: String
    let labels_sha256: String?
    let artifacts: [String: Artifact]
}

public enum ModelLoader {
    public typealias Fetch = (URL) async throws -> Data
    public typealias CreateRuntime = (Data) throws -> ModelRuntime

    /// 요청 하나의 제한 시간(CTO PR #27 비차단 ③). 모델은 약 200KB라 넉넉하다
    public static let timeout: TimeInterval = 15

    static let session: URLSession = {
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = timeout
        c.timeoutIntervalForResource = timeout
        return URLSession(configuration: c)
    }()

    static func httpGet(_ url: URL) async throws -> Data {
        let (data, res) = try await session.data(from: url)
        let status = (res as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status) else { throw LoaderError.http(status) }
        return data
    }

    /// appVersion은 min_app_version 비교용. 꺼진 플랫폼·버전이면 모델 파일을 내려받지 않는다.
    /// fetch·createRuntime은 테스트용 주입점(기본: URLSession, LiteRTRuntime).
    public static func loadIOSModel(manifestURL: URL, appVersion: String? = nil,
                                    fetch: Fetch? = nil, createRuntime: CreateRuntime? = nil) async -> LoadedModel {
        let get = fetch ?? httpGet
        func verified(_ url: URL, _ want: String?) async throws -> Data {
            let data = try await get(url)
            let hex = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            guard let want, hex == want.lowercased() else { throw LoaderError.sha }
            return data
        }
        func resolve(_ s: String, _ base: URL) throws -> URL {
            guard let u = URL(string: s, relativeTo: base)?.absoluteURL else { throw LoaderError.missingFile(s) }
            return u
        }

        var manifest: Manifest?
        var labels: Labels?
        do {
            let manifestData = try await get(manifestURL)
            manifest = try JSONDecoder().decode(Manifest.self, from: manifestData)
            let loc = try JSONDecoder().decode(Locations.self, from: manifestData)
            labels = try JSONDecoder().decode(
                Labels.self, from: try await verified(try resolve(loc.labels_url, manifestURL), loc.labels_sha256))

            // 단어와 무관한 판단(enabled·spec_version·min_app_version 등)에서 막히면 모델 파일은 받지 않는다
            let pre = Model.gate(manifest: manifest, labels: labels, platform: .ios, appVersion: appVersion, wordKey: "\u{0}")
            if case .fallback(let r) = pre, r != .wordNotInModel {
                return LoadedModel(manifest: manifest, labels: labels, runtime: nil)
            }

            guard let art = loc.artifacts["ios"], let artURL = art.url else { throw LoaderError.missingFile("artifacts.ios.url") }
            let base = try resolve(artURL, manifestURL)
            var files: [String: Data] = [:]
            for f in art.files ?? [] { files[f.path] = try await verified(try resolve(f.path, base), f.sha256) }
            // sha256으로 확인하지 않은 파일은 쓰지 않는다
            guard let bytes = files["model.tflite"] else { throw LoaderError.missingFile("model.tflite") }
            let runtime = try (createRuntime ?? { try LiteRTRuntime(modelData: $0) })(bytes)
            return LoadedModel(manifest: manifest, labels: labels, runtime: runtime)
        } catch LoaderError.sha {
            return LoadedModel(manifest: manifest, labels: labels, runtime: nil, loadError: .shaMismatch)
        } catch {
            return LoadedModel(manifest: manifest, labels: labels, runtime: nil, loadError: .loadFailed)
        }
    }
}
