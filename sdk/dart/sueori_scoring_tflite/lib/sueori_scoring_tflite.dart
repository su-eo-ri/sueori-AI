/// sueori_scoring_tflite — Android 모델 로더 + LiteRT(TFLite) 런타임 어댑터(SDK 0.2).
///
/// ```dart
/// final model = await loadAndroidModel(manifestUrl: Uri.parse(url), appVersion: '1.2.0');
/// final engine = ScoringEngine(appVersion: '1.2.0', model: model);
/// ```
///
/// 코어(`sueori_scoring`)는 의존성 0을 유지하고, Flutter·LiteRT가 필요한 부분만 이 패키지에 둔다.
library sueori_scoring_tflite;

export 'src/loader.dart';
