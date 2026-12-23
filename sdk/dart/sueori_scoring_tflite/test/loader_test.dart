// Android 로더: 매니페스트 → labels·모델 파일 sha256 → 런타임 생성 → 엔진 연결 (웹 tfjs.test.mjs와 같은 시나리오)
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:sueori_scoring/sueori_scoring.dart';
import 'package:sueori_scoring_tflite/sueori_scoring_tflite.dart';

final Map<String, dynamic> cases =
    jsonDecode(File('../../../vectors/model-gate-cases.json').readAsStringSync()) as Map<String, dynamic>;
final Map<String, dynamic> v =
    jsonDecode(File('../../../vectors/ai-io-v1-vectors.json').readAsStringSync()) as Map<String, dynamic>;
final base = (cases['gate'] as List).cast<Map<String, dynamic>>().firstWhere((c) => c['name'] == 'ios_use_model');

String sha(List<int> b) => sha256.convert(b).toString();
Uint8List enc(Object o) => Uint8List.fromList(utf8.encode(jsonEncode(o)));

final labelsBytes = enc(base['labels'] as Object);
final modelBytes = Uint8List.fromList(List.generate(64, (i) => i)); // 가짜 .tflite — 런타임은 주입한다

class FakeRuntime implements ModelRuntime {
  @override
  List<num> predict(Float32List input) => [5, 0, 0]; // family/mother(index 0) 고득점
}

class Site {
  Site({Map<String, Object?> android = const {}, String? labelsSha, String? modelSha, this.manifestStatus = 200}) {
    final manifest = {
      ...(base['manifest'] as Map<String, dynamic>),
      'labels_url': 'v1/labels.json',
      'labels_sha256': labelsSha ?? sha(labelsBytes),
      'artifacts': {
        'android': {
          'url': 'v1/android/model.tflite',
          'min_app_version': '1.2.0',
          'files': [
            {'path': 'model.tflite', 'sha256': modelSha ?? sha(modelBytes)}
          ],
          ...android,
        },
      },
    };
    files = {
      'https://cdn.test/models/manifest.json': enc(manifest),
      'https://cdn.test/models/v1/labels.json': labelsBytes,
      'https://cdn.test/models/v1/android/model.tflite': modelBytes,
    };
  }

  final int manifestStatus;
  late final Map<String, Uint8List> files;
  final seen = <String>[];
  Uint8List? runtimeBytes;

  Future<Uint8List> fetch(Uri url) async {
    seen.add('$url');
    final b = files['$url'];
    if (b == null || (url.path.endsWith('manifest.json') && manifestStatus != 200)) throw HttpException('404', uri: url);
    return b;
  }

  Future<LoadedModel> load({String? appVersion = '1.2.0', CreateRuntime? createRuntime}) => loadAndroidModel(
        manifestUrl: Uri.parse('https://cdn.test/models/manifest.json'),
        appVersion: appVersion,
        fetch: fetch,
        createRuntime: createRuntime ??
            (b) {
              runtimeBytes = b;
              return FakeRuntime();
            },
      );
}

List<List<List<double>>> frames(Object? fs) => [
      for (final f in fs as List) [for (final p in f as List) [for (final c in p as List) (c as num).toDouble()]]
    ];
final dtw = (v['dtw'] as List).cast<Map<String, dynamic>>().firstWhere((c) => c['name'] == 'same_motion_slower_noisy');
final cand = frames(dtw['candidate']);
final req = ScoreRequest(
  word: WordReference(wordKey: 'family/mother', type: WordType.dynamicSign, referenceFrames: frames(dtw['reference'])),
  capture: [
    for (var k = 0; k < cand.length; k++)
      CapturedFrame(tMs: 33 * k, hands: [CapturedHand(handedness: 'Right', landmarks: cand[k])])
  ],
);
ScoreResult score(LoadedModel m, {String? appVersion = '1.2.0'}) =>
    ScoringEngine(platform: 'android', appVersion: appVersion, model: m).score(req);

void main() {
  test('정상 로드 → sha256 확인한 바이트로 런타임 생성, 엔진이 method=model로 채점', () async {
    final s = Site();
    final m = await s.load();
    expect(m.loadError, isNull);
    expect(s.runtimeBytes, modelBytes);
    final r = score(m);
    expect(r.method, ScoreMethod.model);
    expect(r.fallbackReason, isNull);
  });

  test('labels·모델 sha256 불일치 → sha_mismatch 폴백', () async {
    for (final s in [Site(labelsSha: '0' * 64), Site(modelSha: '0' * 64)]) {
      final m = await s.load();
      expect(m.loadError, FallbackReason.shaMismatch);
      expect(score(m).fallbackReason, FallbackReason.shaMismatch);
    }
    // 매니페스트의 sha256은 대소문자를 가리지 않는다(웹 로더와 같음)
    expect((await Site(modelSha: sha(modelBytes).toUpperCase()).load()).loadError, isNull);
  });

  test('매니페스트 없음·files에 model.tflite 없음·런타임 생성 실패 → load_failed 폴백', () async {
    expect((await Site(manifestStatus: 404).load()).loadError, FallbackReason.loadFailed);
    final unlisted = await Site(android: {'files': <Object>[]}).load();
    expect(unlisted.loadError, FallbackReason.loadFailed);
    expect(score(unlisted).fallbackReason, FallbackReason.loadFailed);
    final broken = await Site().load(createRuntime: (_) => throw StateError('입력 shape'));
    expect(broken.loadError, FallbackReason.loadFailed);
  });

  test('android 꺼짐·앱 버전 미달이면 모델 파일을 받지 않고 그 이유로 폴백', () async {
    for (final (o, appVersion, reason) in [
      (<String, Object?>{'enabled': false}, '1.2.0', FallbackReason.modelDisabled),
      (<String, Object?>{}, '1.1.9', FallbackReason.appVersion),
    ]) {
      final s = Site(android: o);
      final m = await s.load(appVersion: appVersion);
      expect(m.runtime, isNull);
      expect(m.loadError, isNull);
      expect(s.seen.where((u) => u.contains('/android/')), isEmpty);
      expect(score(m, appVersion: appVersion).fallbackReason, reason);
    }
  });
}
