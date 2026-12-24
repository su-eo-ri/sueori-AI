# SDK 통합 테스트 (실제 LiteRT 런타임)

CI는 로더를 가짜 런타임으로만 검사한다. 이 도구는 **실제 기기 런타임**(iOS 시뮬레이터·Android 에뮬레이터)에서
로더 → sha256 → LiteRT 추론 → `score()`까지 돌려 Python(Keras) 기대값과 비교한다. SDK를 바꾸거나 LiteRT 버전을 올릴 때,
첫 실제 모델을 배포하기 전에 돌린다.

모델 바이너리는 커밋하지 않는다. 사이트는 매번 `build/integration/`(gitignore)에 새로 만든다. 입력은 합성 데이터뿐이다.

## 1. 사이트 만들기 · 서빙

```bash
uv run python tools/integration/build_site.py          # → build/integration/site
cd build/integration/site && python3 -m http.server 8765 --bind 0.0.0.0
```

`site/`에는 매니페스트(android·ios 사용, web은 꺼짐), labels, `v1/{android,ios}/model.tflite`, `parity.json`(고정 입력 4개 × 클래스별 기대 로짓·점수·판정, 끝단 요청 1건의 기대 점수), 공통 벡터 파일이 들어간다.

## 2. iOS (시뮬레이터)

```bash
cp tools/integration/ios/IntegrationTests.swift sdk/swift/Tests/SueoriScoringModelTests/
xcodebuild test -scheme SueoriScoring-Package -only-testing:SueoriScoringModelTests/IntegrationTests \
  -destination 'platform=iOS Simulator,id=<시뮬레이터 UDID>'   # xcrun simctl list devices available
rm sdk/swift/Tests/SueoriScoringModelTests/IntegrationTests.swift   # 로컬 swift test에 섞이지 않게 지운다(.gitignore가 커밋은 막는다)
```

macOS에서는 `swift test --filter IntegrationTests`로도 돈다. 시뮬레이터는 호스트의 `127.0.0.1:8765`에 접근한다.

## 3. Android (에뮬레이터)

레포 밖 임시 디렉토리에 Flutter 앱을 만들어 돌린다(레포에 앱을 두지 않는다).

```bash
flutter create --platforms android it_app && cd it_app
flutter pub add 'sueori_scoring_tflite:{"path":"<레포>/sdk/dart/sueori_scoring_tflite"}' 'sueori_scoring:{"path":"<레포>/sdk/dart/sueori_scoring"}'
flutter pub add 'dev:integration_test:{"sdk":"flutter"}'
```

- `android/app/build.gradle.kts`: `minSdk = 24`(flutter_litert 요구)
- `android/app/src/main/AndroidManifest.xml`: `<uses-permission android:name="android.permission.INTERNET"/>`, `<application android:usesCleartextTraffic="true" …>`(로컬 HTTP)

```bash
mkdir -p integration_test && cp <레포>/tools/integration/android/it_test.dart integration_test/
flutter emulators --launch <에뮬레이터 ID>
flutter test integration_test/it_test.dart -d emulator-5554
```

에뮬레이터는 호스트를 `10.0.2.2:8765`로 접근한다.

## 4. 판정 기준과 기록

출력의 `IT_RESULT` 줄을 기록한다. 기준(스펙 §8): 로짓 최대 오차 ≤ 1e-4, 점수 ≤ 0.1점, 80점 판정 전부 일치, 끝단 `method=model`이고 기대 점수와 0.1점 이내.

| 날짜 | 환경 | 로짓 | 점수 | 판정 | 끝단 |
|---|---|---|---|---|---|
| 2026-12-24 | iOS 26.5 시뮬레이터 (iPhone 17 Pro), LiteRT-Swift 2.3.0 | 8.2e-8 | 1.7e-6 | 12/12 | 41.592612 (오차 1.4e-7) |
| 2026-12-24 | Android 17 (API 37) 에뮬레이터 arm64, flutter_litert 4.3.0 | 1.5e-7 | 1.7e-6 | 12/12 | 41.592613 (오차 1.1e-6) |

웹(TF.js)은 `artifacts.web.enabled=false`인 동안 범위 밖이다(FE 연동 때 확인).
