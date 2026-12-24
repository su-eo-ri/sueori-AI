// 통합 테스트 템플릿 — 사용법은 tools/integration/README.md. 호스트 HTTP 사이트(10.0.2.2) → loadAndroidModel → LiteRtRuntime parity + score()
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:sueori_scoring/sueori_scoring.dart';
import 'package:sueori_scoring_tflite/sueori_scoring_tflite.dart';

Future<Map<String, dynamic>> getJson(Uri u) async {
  final c = HttpClient();
  final r = await (await c.getUrl(u)).close();
  final s = await r.transform(utf8.decoder).join();
  c.close();
  return jsonDecode(s) as Map<String, dynamic>;
}

List<List<List<double>>> frames(Object? fs) => [
      for (final f in fs as List) [for (final p in f as List) [for (final c in p as List) (c as num).toDouble()]]
    ];

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  testWidgets('site', (_) async {
    final base = Uri.parse('http://10.0.2.2:8765/');
    final par = await getJson(base.resolve('parity.json'));
    final m = await loadAndroidModel(manifestUrl: base.resolve('manifest.json'), appVersion: '1.0.0');
    expect(m.loadError, isNull);
    final rt = m.runtime!;
    final tau = (par['temperature'] as num).toDouble();
    var maxLogit = 0.0, maxScore = 0.0, verdict = 0, total = 0;
    final inputs = par['inputs'] as List;
    for (var i = 0; i < inputs.length; i++) {
      final x = Float32List.fromList([for (final row in inputs[i] as List) for (final v in row as List) (v as num).toDouble()]);
      final y = rt.predict(x);
      final want = (par['keras_logits'] as List)[i] as List;
      for (var t = 0; t < y.length; t++) {
        maxLogit = math.max(maxLogit, (y[t] - (want[t] as num)).abs().toDouble());
        final s = modelScore(y, tau, t);
        maxScore = math.max(maxScore, (s - (((par['expected_scores'] as List)[i] as List)[t] as num)).abs().toDouble());
        if ((s >= 80) == (((par['expected_pass'] as List)[i] as List)[t] as bool)) verdict++;
        total++;
      }
    }
    final v = await getJson(base.resolve('ai-io-v1-vectors.json'));
    final e2e = par['e2e'] as Map<String, dynamic>;
    final c = (v['dtw'] as List).cast<Map<String, dynamic>>().firstWhere((c) => c['name'] == e2e['case']);
    final cand = frames(c['candidate']);
    final r = ScoringEngine(platform: 'android', appVersion: '1.0.0', model: m).score(ScoreRequest(
      word: WordReference(wordKey: 'family/mother', type: WordType.dynamicSign, referenceFrames: frames(c['reference'])),
      capture: [for (var k = 0; k < cand.length; k++) CapturedFrame(tMs: 33 * k, hands: [CapturedHand(handedness: 'Right', landmarks: cand[k])])],
    ));
    final err = ((r.score ?? double.nan) - (e2e['expected_score'] as num)).abs();
    // ignore: avoid_print
    print('IT_RESULT maxLogitErr=$maxLogit maxScoreErr=$maxScore verdict=$verdict/$total e2e method=${r.method} score=${r.score} expected=${e2e['expected_score']} err=$err');
    expect(maxLogit, lessThanOrEqualTo(1e-4));
    expect(maxScore, lessThanOrEqualTo(0.1));
    expect(verdict, total);
    expect(r.method, ScoreMethod.model);
    expect(err, lessThanOrEqualTo(0.1));
    (rt as LiteRtRuntime).close();
  });
}
