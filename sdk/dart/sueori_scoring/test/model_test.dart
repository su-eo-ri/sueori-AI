// 모델 사용 판단(§7)·모델 점수(§6) — 세 SDK 공통 케이스 vectors/model-gate-cases.json
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:sueori_scoring/sueori_scoring.dart';
import 'package:test/test.dart';

final Map<String, dynamic> cases =
    jsonDecode(File('../../../vectors/model-gate-cases.json').readAsStringSync()) as Map<String, dynamic>;
final Map<String, dynamic> v =
    jsonDecode(File('../../../vectors/ai-io-v1-vectors.json').readAsStringSync()) as Map<String, dynamic>;

FallbackReason? reasonOf(Object? wire) =>
    wire == null ? null : FallbackReason.values.firstWhere((r) => r.wire == wire);
List<List<List<double>>> frames(Object? fs) => [
      for (final f in fs as List) [for (final p in f as List) [for (final c in p as List) (c as num).toDouble()]]
    ];

class FakeRuntime implements ModelRuntime {
  FakeRuntime(this.fn);
  final List<num> Function(Float32List) fn;
  @override
  List<num> predict(Float32List input) => fn(input);
}

void main() {
  for (final c in (cases['gate'] as List).cast<Map<String, dynamic>>()) {
    test('gate: ${c['name']}', () {
      final r = modelGate(
        manifest: c['manifest'] as Map<String, Object?>?,
        labels: c['labels'] as Map<String, Object?>?,
        platform: c['platform'] as String,
        appVersion: c['app_version'] as String?,
        wordKey: c['word_key'] as String,
        enableModel: c['enable_model'] as bool,
        loadError: reasonOf(c['load_error']),
      );
      final e = c['expect'] as Map<String, dynamic>;
      expect(r.use, e['use']);
      if (r.use) {
        expect(r.index, e['index']);
        expect(r.temperature, (e['temperature'] as num).toDouble());
        expect(r.modelVersion, e['model_version']);
      } else {
        expect(r.reason!.wire, e['reason']);
      }
    });
  }

  for (final c in (cases['score'] as List).cast<Map<String, dynamic>>()) {
    test('score: ${c['name']}', () {
      final s = modelScore((c['logits'] as List).cast<num>(), (c['temperature'] as num).toDouble(), c['target'] as int);
      expect((s - (c['expected_score'] as num)).abs(), lessThanOrEqualTo(cases['score_tolerance'] as num));
      expect(s >= 80, c['expected_pass']);
    });
  }

  // ── 엔진 연결(가짜 런타임) ──
  final dtw = (v['dtw'] as List).cast<Map<String, dynamic>>().firstWhere((c) => c['name'] == 'same_motion_slower_noisy');
  final base = (cases['gate'] as List).cast<Map<String, dynamic>>().firstWhere((c) => c['name'] == 'ios_use_model');
  List<CapturedFrame> capture(List<List<List<double>>> fs) => [
        for (var k = 0; k < fs.length; k++)
          CapturedFrame(tMs: 33 * k, hands: [CapturedHand(handedness: 'Right', landmarks: fs[k])])
      ];
  ScoreRequest req([String wordKey = 'family/mother', int? n]) {
    final cand = frames(dtw['candidate']);
    return ScoreRequest(
      word: WordReference(wordKey: wordKey, type: WordType.dynamicSign, referenceFrames: frames(dtw['reference'])),
      capture: capture(n == null ? cand : cand.sublist(0, n)),
    );
  }

  ScoringEngine engineWith(ModelRuntime? runtime, {bool enableModel = true}) => ScoringEngine(
        platform: 'ios',
        enableModel: enableModel,
        model: LoadedModel(
          manifest: base['manifest'] as Map<String, Object?>,
          labels: base['labels'] as Map<String, Object?>,
          runtime: runtime,
        ),
      );

  test('engine: 판단 통과 → method=model, 점수 = modelScore, 입력은 [1,32,63] 펼침', () {
    Float32List? seen;
    const logits = [5.0, 0.0, -1.0];
    final r = engineWith(FakeRuntime((x) {
      seen = x;
      return logits;
    })).score(req());
    expect(seen!.length, 32 * 63);
    expect(r.method, ScoreMethod.model);
    expect(r.fallbackReason, isNull);
    expect(r.modelVersion, 'v0.0.0-test');
    expect((r.score! - modelScore(logits, 1.5, 0)).abs(), lessThanOrEqualTo(1e-12));
    expect(r.toJson()['fallbackReason'], isNull);
    expect(r.details['targetProbability'], r.score! / 100);
  });

  test('engine: 판단 실패 단어는 폴백 + 이유, 모델 버전은 비움', () {
    final r = engineWith(FakeRuntime((_) => fail('호출되면 안 됨'))).score(req('family/sister'));
    expect(r.method, ScoreMethod.dtw);
    expect(r.fallbackReason, FallbackReason.wordDisabled);
    expect(r.toJson()['fallbackReason'], 'word_disabled');
    expect(r.modelVersion, isNull);
    expect((r.score! - ((dtw['expected'] as Map)['score'] as num)).abs(), lessThanOrEqualTo(1e-9));
  });

  test('engine: 추론 오류·로짓 개수 불일치 → loadFailed 폴백', () {
    for (final rt in [FakeRuntime((_) => throw Exception('boom')), FakeRuntime((_) => [1, 2]), FakeRuntime((_) => [double.nan, 0, 0]), FakeRuntime((_) => [double.infinity, 0, 0])]) {
      final r = engineWith(rt).score(req());
      expect(r.method, ScoreMethod.dtw);
      expect(r.fallbackReason, FallbackReason.loadFailed);
    }
  });

  test('engine: 런타임 없이 매니페스트만 있으면 loadFailed, enableModel=false면 modelDisabled', () {
    expect(engineWith(null).score(req()).fallbackReason, FallbackReason.loadFailed);
    expect(engineWith(null).score(req('family/brother')).fallbackReason, FallbackReason.wordNotInModel); // 런타임은 쓸 단어에서만 필요
    expect(engineWith(FakeRuntime((_) => [0, 0, 0]), enableModel: false).score(req()).fallbackReason,
        FallbackReason.modelDisabled);
  });

  test('engine: 프레임이 모자라면 모델이어도 insufficientFrames', () {
    expect(engineWith(FakeRuntime((_) => [0, 0, 0])).score(req('family/mother', 7)).status,
        ScoreStatus.insufficientFrames);
  });
}
