# sueori_scoring_tflite

수어리 채점 SDK의 Android 모델 로더와 LiteRT 런타임 어댑터다(0.2). 코어 `sueori_scoring`은 의존성 0을 유지하고, Flutter·LiteRT가 필요한 부분만 이 패키지에 둔다.

```dart
final model = await loadAndroidModel(manifestUrl: Uri.parse(url), appVersion: '1.2.0'); // 던지지 않는다
final engine = ScoringEngine(appVersion: '1.2.0', model: model);
```

순서, 폴백 이유, 주의점은 `sdk/README.md`의 "모델 채점" 절을 본다.
