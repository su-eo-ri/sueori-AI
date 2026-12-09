/// 모델 사용 판단(스펙 §7·§7.0·§7.1)과 모델 점수(§6). 외부 의존성 없음.
///
/// 매니페스트·labels를 내려받고 sha256을 확인하는 건 로더(런타임 어댑터) 몫이다. 로더가 실패하면 `loadError`로 알려 준다.
/// 매니페스트·labels는 파싱한 JSON(Map) 그대로 받는다. 판단 결과는 세 SDK가 같아야 한다(vectors/model-gate-cases.json).
library;

import 'dart:math' as math;

import 'spec.dart' as s;

/// 모델을 쓰지 않은 이유. 세 SDK 공통 문자열은 [wire]
enum FallbackReason {
  modelNotConfigured('model_not_configured'),
  modelDisabled('model_disabled'),
  wordNotInModel('word_not_in_model'),
  wordDisabled('word_disabled'),
  loadFailed('load_failed'),
  shaMismatch('sha_mismatch'),
  specMismatch('spec_mismatch'),
  appVersion('app_version');

  const FallbackReason(this.wire);
  final String wire;
}

class GateResult {
  const GateResult.use(this.index, this.temperature, this.modelVersion) : reason = null;
  const GateResult.fallback(FallbackReason this.reason)
      : index = null,
        temperature = null,
        modelVersion = null;

  bool get use => reason == null;
  final int? index;
  final double? temperature;
  final String? modelVersion;
  final FallbackReason? reason;
}

/// "1.2.10" → [1, 2, 10]. 숫자·점 외 문자가 있으면 null(→ 폴백)
List<int>? _parseVersion(String v) =>
    RegExp(r'^\d+(\.\d+)*$').hasMatch(v) ? [for (final p in v.split('.')) int.parse(p)] : null;

bool _versionAtLeast(String have, String min) {
  final a = _parseVersion(have), b = _parseVersion(min);
  if (a == null || b == null) return false;
  for (var i = 0; i < math.max(a.length, b.length); i++) {
    final x = i < a.length ? a[i] : 0, y = i < b.length ? b[i] : 0;
    if (x != y) return x > y;
  }
  return true;
}

/// 모델을 쓸지 판단한다. 순서는 model-gate-cases.json `description`과 같다.
/// [platform]은 "web" / "android" / "ios"(매니페스트 artifacts 키).
GateResult modelGate({
  Map<String, Object?>? manifest,
  Map<String, Object?>? labels,
  required String platform,
  String? appVersion,
  required String wordKey,
  bool enableModel = true,
  FallbackReason? loadError,
}) {
  if (!enableModel) return const GateResult.fallback(FallbackReason.modelDisabled);
  if (loadError != null) return GateResult.fallback(loadError);
  if (manifest == null || labels == null) return const GateResult.fallback(FallbackReason.modelNotConfigured);
  if (manifest['spec_version'] != s.specVersion || labels['spec_version'] != s.specVersion) {
    return const GateResult.fallback(FallbackReason.specMismatch);
  }
  final tau = labels['temperature'];
  if (labels['model_version'] != manifest['model_version'] || tau is! num || !tau.isFinite || tau <= 0) {
    return const GateResult.fallback(FallbackReason.loadFailed);
  }
  final artifact = (manifest['artifacts'] as Map?)?[platform] as Map?;
  if (manifest['enabled'] == false || artifact == null || artifact['enabled'] == false) {
    return const GateResult.fallback(FallbackReason.modelDisabled);
  }
  final minApp = artifact['min_app_version'] as String?;
  if (minApp != null && (appVersion == null || !_versionAtLeast(appVersion, minApp))) {
    return const GateResult.fallback(FallbackReason.appVersion);
  }
  final disabled = (manifest['disabled_words'] as List?) ?? const [];
  if (disabled.any((w) => (w as Map)['word_key'] == wordKey)) return const GateResult.fallback(FallbackReason.wordDisabled);
  for (final l in (labels['labels'] as List).cast<Map>()) {
    if (l['word_key'] == wordKey && l['name'] != 'other') {
      return GateResult.use(l['index'] as int, tau.toDouble(), manifest['model_version'] as String);
    }
  }
  return const GateResult.fallback(FallbackReason.wordNotInModel);
}

/// §6 점수: `100 × softmax(logits / τ)[target]` (Float64, 최댓값을 빼서 계산)
double modelScore(List<num> logits, double temperature, int target) {
  var max = double.negativeInfinity;
  for (final z in logits) {
    max = math.max(max, z / temperature);
  }
  var sum = 0.0;
  for (final z in logits) {
    sum += math.exp(z / temperature - max);
  }
  return 100.0 * math.exp(logits[target] / temperature - max) / sum;
}
