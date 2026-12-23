# Changelog

채점 SDK(TS·Dart·Swift)는 같은 버전으로 함께 올린다(lockstep). 바뀌지 않은 언어는 "변경 없음"으로 적는다.

## v0.2.0 — 2026-12-24

온디바이스 모델 채점 경로(세 SDK 공통 판단·점수 + 웹·Android·iOS 로더). 학습된 모델은 아직 없으므로 배포 매니페스트가 없으면 0.1과 똑같이 폴백한다. 웹은 FE 연동 확인 전까지 `artifacts.web.enabled=false`(CTO 조건).

- **통합 테스트(2026-12-24)**: 더미 모델(배치 1 TFLite)을 로컬 HTTP로 서빙해 iOS 26.5 시뮬레이터·Android 17 에뮬레이터에서 로더 → LiteRT → `score()`까지 실행. Python 대비 로짓 최대 오차 1.5e-7, 점수 1.7e-6, 판정 12/12 일치

모델 채점 코어 + 웹·Android·iOS 로더.

- **Swift(새 product)**: `SueoriScoringModel` — `ModelLoader.loadIOSModel(manifestURL:appVersion:fetch:createRuntime:)`, `LiteRTRuntime`. 웹·Android 로더와 같은 순서·폴백 이유. LiteRT-Swift 2.3.0 `CompiledModel` 정확 고정. `Package.swift`가 Apple 호스트에서만 이 target을 추가하므로 Linux에서는 폴백 SDK만 빌드된다. 폴백 `SueoriScoring`은 의존성 0 그대로
- **로더 타임아웃(세 로더)**: 요청 하나에 15초, 넘으면 `load_failed`(PR #27 CTO 비차단 ③)
- **문서**: 런타임 수명(Android `close()`, iOS ARC)(PR #27 CTO 비차단 ④)

- **Dart(새 패키지)**: `sueori_scoring_tflite` — `loadAndroidModel({manifestUrl, appVersion?, fetch?, createRuntime?})`. 웹 로더와 같은 순서로 매니페스트·labels·`artifacts.android.files` sha256을 확인하고 LiteRT(`flutter_litert` 4.3.0 고정) Interpreter로 로드한다. 실패는 `loadError`(`sha_mismatch`/`load_failed`)로 알리고, 꺼진 플랫폼이면 모델 파일을 받지 않는다. 입력 `[1, 32, 63]`이 아니면 `load_failed`. 코어 `sueori_scoring`은 의존성 0 그대로
- **문서**: 모델을 쓰지 않는 앱(`enableModel: false`)은 로더를 호출하지 않는다(PR #21 CTO 비차단 의견)

- **TS**: 엔트리 `sueori-scoring/tfjs` — `loadWebModel({ manifestUrl, tf, appVersion?, fetch? })`. 매니페스트·labels·`artifacts.web.files` sha256 확인 후 TF.js로 로드, 실패는 `loadError`(`sha_mismatch`/`load_failed`). 꺼진 플랫폼이면 모델 파일을 받지 않는다. `@tensorflow/tfjs` ^4.22는 optional peer dependency
- **공통(동작 변화)**: 런타임 없는 `LoadedModel`은 모델을 쓸 단어에서만 `load_failed`. 그 밖의 단어는 원래 이유(`model_disabled`·`app_version`·`word_not_in_model` 등)로 폴백

- **공통**: 모델 사용 판단(스펙 §7·§7.0·§7.1 — enabled, spec_version, min_app_version, disabled_words, labels에 없는 단어)과 모델 점수(§6 `100·softmax(z/τ)[target]`). 엔진 옵션 `model`(manifest·labels·runtime·loadError)·`platform`·`appVersion`. 판단을 통과한 단어만 `method: "model"`, 나머지는 폴백하고 `fallbackReason`에 이유. 추론 오류·로짓 개수 불일치·로짓의 NaN·Infinity·labels index 범위 밖은 `load_failed`로 폴백. `model`이 없으면 0.1과 같음(단, `enableModel: false`면 이유가 `model_disabled`)
- 세 SDK 공통 케이스 `vectors/model-gate-cases.json`(판단 23개, 점수 5개, 합성)
- **TS**: `modelGate`·`modelScore`, `ModelRuntime`·`LoadedModel` 타입. 플랫폼 기본값 `web`
- **Dart**: `modelGate`·`modelScore`, `ModelRuntime`·`LoadedModel`. `FallbackReason`에 공통 문자열 `wire`. 플랫폼 기본값 `android`
- **Swift**: `Model.gate`·`Model.score`, `Manifest`·`Labels`(Decodable), `ModelRuntime`·`LoadedModel`. 플랫폼 기본값 `.ios`

## v0.1.0 — 2026-10-18

첫 릴리스. 폴백 전용(모델 추론 없음), 스펙 `ai-io-v1`.

- **공통**: `ScoringEngine.score(request) → ScoreResult`, `recordingDurationMs`. 트랙 선택(§3), 유효성(§10.0), 정규화(§2), 텐서(§4, 0.2 대비), 정적 거리·DTW 폴백(§10) + v1 좌우 반전(§10.5), 녹화 길이(§10.3). 입력 `frameSize`·`inputMirrored`는 받기만 함
- **TS** (`sueori-scoring`): 의존성 없음. GitHub Release tarball로 배포
- **Dart** (`sueori_scoring`): 순수 Dart, 의존성 없음
- **Swift** (`SueoriScoring`): Foundation만 사용. iOS 15+, macOS 12+. 기준 데이터 JSON을 JSONDecoder로 읽는 `ReferenceJSON` 포함(JSONSerialization 1 ulp 함정 방지)
- 공통 테스트 벡터 v1에 정적 다중 프레임 트랙(가운데 프레임 규칙) 케이스 2개 추가(스펙 버전 유지, 규칙 변경 없음)
- 세 SDK 모두 공통 테스트 벡터 v1에서 Python 기준 구현과 비트 단위 일치(Node·Chrome·Dart VM·Android 에뮬레이터·macOS·iOS 시뮬레이터)
