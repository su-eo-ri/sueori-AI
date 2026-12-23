# 수어리 채점 SDK (`sueori-scoring`)

앱은 **`score()` 하나만 호출**하고, 채점(트랙 선택·정규화·폴백·좌우 반전·모델)은 SDK가 맡는다. 채점은 기기 안에서 하며 손 좌표를 서버로 보내지 않는다.

| 언어 | 패키지 | 위치 |
|---|---|---|
| TypeScript (웹, React) | `sueori-scoring` | `sdk/ts` |
| Dart (Android, Flutter) | `sueori_scoring` | `sdk/dart/sueori_scoring` |
| Dart 모델 로더 (Android, 0.2) | `sueori_scoring_tflite` | `sdk/dart/sueori_scoring_tflite` |
| Swift (iOS) | `SueoriScoring` | `sdk/swift` (루트 `Package.swift`) |
| Swift 모델 로더 (iOS, 0.2) | `SueoriScoringModel` | `sdk/swift/Sources/SueoriScoringModel` (Apple 전용) |

- 스펙: `ai-io-v1` (볼트 `06-AI/수어리 - 모델 입출력 스펙.md`)
- 세 SDK는 **같은 버전으로 함께 올린다**(lockstep). 레포 태그 `v0.1.0` 하나가 세 SDK의 버전이다
- **0.1 = 폴백 전용**(DTW/거리, v1 좌우 반전). 0.2에서 모델 추론을 추가해도 API는 그대로다

## 설치

**TypeScript** — GitHub Release에 첨부된 tarball(npm 레지스트리에 공개하지 않음)
```bash
npm install https://github.com/su-eo-ri/sueori-AI/releases/download/v0.1.0/sueori-scoring-0.1.0.tgz
```

**Dart / Flutter** — `pubspec.yaml`
```yaml
dependencies:
  sueori_scoring:
    git:
      url: https://github.com/su-eo-ri/sueori-AI.git
      ref: v0.1.0
      path: sdk/dart/sueori_scoring
```
모델 채점(0.2)을 쓰는 Android 앱은 `sueori_scoring_tflite`를 같은 `ref`로 추가한다(`path: sdk/dart/sueori_scoring_tflite`). 코어는 같은 커밋에서 함께 받아진다.

**Swift** — Xcode "Add Package Dependency" → `https://github.com/su-eo-ri/sueori-AI.git`, 버전 `0.1.0`
```swift
.package(url: "https://github.com/su-eo-ri/sueori-AI.git", from: "0.1.0")
// target: .product(name: "SueoriScoring", package: "sueori-AI")
```
모델 채점(0.2)을 쓰는 iOS 앱은 같은 패키지의 `SueoriScoringModel` product를 추가한다. LiteRT-Swift 2.3.0이 함께 받아진다. 폴백만 쓰는 앱도 SwiftPM이 LiteRT 패키지를 resolve한다(빌드에는 들어가지 않음).

## 사용법

```ts
import { ScoringEngine } from "sueori-scoring";

const engine = new ScoringEngine();

// 동적 단어는 녹화 길이를 SDK에서 받는다(기준 동작 길이 × 1.2, 2~8초)
const ms = engine.recordingDurationMs({ referenceTMs });

const result = engine.score({
  word: { wordKey: "family/husband", type: "dynamic", referenceFrames, referenceTMs },
  capture: frames.map((f) => ({ tMs: f.captureTimeMs, hands: f.hands })), // 손이 없는 프레임은 hands: []
  frameSize: { width: 1280, height: 720, rotation: 0 }, // 0.1은 받기만 함
  inputMirrored: false,                                 // 0.1은 받기만 함
});

if (result.status === "ok") show(result.score, result.passed);
else showRetry(result.status); // "no_hand" | "insufficient_frames" | "invalid"
```

Dart(`ScoringEngine().score(ScoreRequest(...))`)와 Swift(`try ScoringEngine().score(ScoreRequest(...))`)도 같은 모양이다.

### 앱이 지킬 것 (캡처 규칙)
- 약 **33ms 간격(약 30fps)** 으로 캡처하고, `tMs`는 **프레임을 캡처한 시각**을 넣는다(추론이 끝난 시각이 아님). 같은 프레임을 두 번 넣지 않는다
- MediaPipe가 잡은 **손을 전부** 넣는다(`handedness` 포함). 손 고르기는 SDK가 한다
- 좌표는 MediaPipe `landmarks`(이미지 좌표) **그대로** 넣는다. 화면 표시용 좌우 반전을 좌표에 적용하지 않는다
- 정적 단어는 손모양을 유지하는 동안 여러 장을 넣어도 된다(SDK가 가운데 프레임을 쓴다)
- **iOS**: 기준 데이터(BE JSON)는 **`JSONDecoder`로 읽는다.** `JSONSerialization`은 일부 실수를 마지막 비트 하나 다르게 읽는다(실측 72,468개 중 285개)
  - SDK가 `ReferenceJSON.frames(from:)` / `ReferenceJSON.word(wordKey:type:framesJSON:)`을 제공한다(숫자 배열 `[[[x,y,z]]]`과 MVP 객체 형식 `[{"landmarks":[{"x","y","z"}],"tMs"}]`을 모두 받음). 이것을 쓰면 함정을 피할 수 있다

### ScoreResult
| 필드 | 뜻 |
|---|---|
| `status` | `ok` / `no_hand` / `insufficient_frames`(동적 유효 프레임 < 8) / `invalid`(좌표 이상) |
| `score`, `passed`, `threshold` | 0~100, `score ≥ 80`, 80 |
| `method` | `dtw` / `distance` (0.2부터 `model`) |
| `fallbackReason` | 모델을 쓰지 않은 이유(모델 채점이면 `null`). 옵션 `model`이 없으면 `model_not_configured` |
| `mirrored` | 좌우 반전 쪽으로 채점했는지(왼손) |
| `track` | 채점에 쓴 손(handedness 라벨) |
| `specVersion`, `modelVersion`, `sdkVersion` | 결과 저장(BE)용 |
| `details` | `distance` 또는 `avgCost`·`pathLength` / 모델: `targetProbability` |

### 모델 채점 (0.2 준비 — 미출시)
엔진에 로더가 준비한 모델을 넘기면, 스펙 §7 판단을 통과한 단어만 모델로 채점하고 나머지는 폴백한다(`fallbackReason`에 이유).
웹은 `sueori-scoring/tfjs`의 `loadWebModel`, Android는 `sueori_scoring_tflite`의 `loadAndroidModel`, iOS는 `SueoriScoringModel`의 `ModelLoader.loadIOSModel`이 로더와 런타임 어댑터를 함께 맡는다.
- 모델을 쓰지 않는 앱(`enableModel: false`)은 로더를 호출하지 않는다. 매니페스트와 모델 파일을 받을 이유가 없다.
- 런타임이 없으면 **모델을 쓸 단어에서만** `load_failed`다. 꺼진 플랫폼·앱 버전 미달·labels에 없는 단어는 그 이유로 폴백한다.

```ts
import * as tf from "@tensorflow/tfjs";      // optional peer dependency(^4.22). 0.1만 쓰는 앱은 설치하지 않아도 된다
import { loadWebModel } from "sueori-scoring/tfjs";
const model = await loadWebModel({ manifestUrl, tf, appVersion: "1.2.0" }); // 던지지 않는다. 실패는 model.loadError
```
- 순서: 매니페스트 → labels(sha256) → 이 플랫폼에서 쓸 수 있을 때만 `artifacts.web.files` 전부(sha256) → TF.js 로드. 꺼져 있으면 모델 파일을 받지 않는다
- sha256 불일치 → `sha_mismatch`, 네트워크·파싱·`files`에 없는 샤드 → `load_failed`
- Android도 순서와 폴백 이유가 같다(`artifacts.android.files`에 `model.tflite` 필수):
  ```dart
  import 'package:sueori_scoring_tflite/sueori_scoring_tflite.dart';
  final model = await loadAndroidModel(manifestUrl: Uri.parse(url), appVersion: '1.2.0'); // 던지지 않는다
  final engine = ScoringEngine(appVersion: '1.2.0', model: model);
  ```
  LiteRT는 `flutter_litert` 4.3.0(Google 공식, `tflite_flutter` 후속)을 쓴다. 입력이 `[1, 32, 63]`이 아닌 변환본은 `load_failed`다
- iOS도 순서와 폴백 이유가 같다(`artifacts.ios.files`에 `model.tflite` 필수):
  ```swift
  import SueoriScoringModel
  let model = await ModelLoader.loadIOSModel(manifestURL: url, appVersion: "1.2.0") // 던지지 않는다
  let engine = ScoringEngine(model: model, appVersion: "1.2.0")
  ```
  LiteRT-Swift 2.3.0 `CompiledModel`을 쓴다. 입력이 `[1, 32, 63]`이 아닌 변환본은 `load_failed`다
- **런타임 수명**: 런타임은 `LoadedModel`을 넘긴 엔진을 쓰는 동안 살아 있어야 한다. Android `LiteRtRuntime`은 네이티브 메모리를 쥐고 있으니 엔진을 버릴 때 `close()`를 한 번 호출한다(그 뒤에 `score()`를 부르면 추론 오류 → `load_failed`). iOS `LiteRTRuntime`은 마지막 참조가 사라지면 ARC가 해제한다. 웹은 TF.js 모델을 앱이 수명 동안 유지한다
- **타임아웃**: 세 로더 모두 요청 하나에 15초(`LOAD_TIMEOUT_MS`·`loadTimeout`·`ModelLoader.timeout`). 넘으면 `load_failed`로 폴백한다. 웹은 앱이 넘긴 `fetch`에도 `AbortSignal`을 붙이고, Android·iOS는 기본 HTTP 클라이언트에만 적용한다
- sha256은 Web Crypto를 쓴다(브라우저는 https·localhost 보안 컨텍스트, Node ≥19 — Node 18은 `globalThis.crypto = require("node:crypto").webcrypto`)
- 추론이 던지거나, 로짓 개수가 라벨 수와 다르거나, 로짓에 NaN·Infinity가 있거나(GPU delegate), labels index가 로짓 범위 밖이면 `load_failed`로 폴백한다.
- 판단을 통과했지만 쓸 수 있는 트랙이 없으면(손 없음·프레임 부족 등) 폴백하지 않으므로 `fallbackReason`은 `null`이고, 이유는 `status`로 본다.

```ts
const engine = new ScoringEngine({
  platform: "web",            // 매니페스트 artifacts 키. Dart 기본 "android", Swift 기본 .ios
  appVersion: "1.2.0",        // min_app_version 비교용
  model: { manifest, labels, runtime }, // runtime.predict(Float32Array(32×63)) → 로짓. 로더 실패면 { loadError: "sha_mismatch" }
});
```
판단 순서와 케이스: `vectors/model-gate-cases.json`(세 SDK 공통).

기준 데이터가 잘못되면(빈 배열, 좌표 21개가 아님, NaN) 예외를 던진다(TS·Swift `InvalidInput`, Dart `InvalidInput`). 사용자 입력 문제는 예외가 아니라 `status`로 돌려준다.

## 검증
세 SDK 모두 `vectors/ai-io-v1-vectors.json`(Python 기준 구현이 만든 답안지)을 테스트에서 통과해야 한다. 2026-10-18 기준 **세 SDK 모두 Python과 비트 단위로 같다**(정적·동적 점수 18/18).

| 환경 | 결과 |
|---|---|
| Node 26 (TS, CI는 Node 18·22) | 18/18 |
| Chrome 155 headless (TS) | 22/22 (정규화 포함) |
| Dart VM (macOS) | 18/18 |
| Android 17 에뮬레이터, Flutter release (Dart) | 18/18 |
| macOS (Swift) | 18/18 |
| iOS 26.5 시뮬레이터 (Swift) | 18/18 |

```bash
(cd sdk/ts && npm ci && npm test)
(cd sdk/dart/sueori_scoring && dart pub get && dart test)
swift test
```
