/// 매니페스트(§7.1) → labels(sha256) → 이 플랫폼에서 모델을 쓸 수 있을 때만 artifacts.android.files 전부(sha256) → LiteRT 로드.
/// 웹 로더(`sueori-scoring/tfjs` loadWebModel)와 순서·폴백 이유가 같다. 실패해도 던지지 않고 [LoadedModel.loadError]를 채운다.
library;

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:flutter_litert/flutter_litert.dart';
import 'package:sueori_scoring/sueori_scoring.dart';

/// URL → 바이트. 2xx가 아니면 던진다
typedef Fetch = Future<Uint8List> Function(Uri url);

/// sha256을 확인한 `.tflite` 바이트 → 런타임
typedef CreateRuntime = ModelRuntime Function(Uint8List modelBytes);

const _platform = 'android';
const _modelFile = 'model.tflite';

/// 요청 하나의 제한 시간(CTO PR #27 비차단 ③). 세 로더가 같은 값을 쓴다
const loadTimeout = Duration(seconds: 15);

class _Sha implements Exception {}

/// LiteRT Interpreter 어댑터. 입력 [1, 32, 63] float32(펼친 2016개) → 로짓 [K]
class LiteRtRuntime implements ModelRuntime {
  LiteRtRuntime(Uint8List modelBytes) : _net = Interpreter.fromBuffer(modelBytes) {
    final shape = _net.getInputTensor(0).shape;
    // 배치 1 고정 변환본만 받는다(PR #17). 동적 배치면 입력 버퍼를 만들 수 없다
    if (shape.length != 3 || shape[0] != 1 || shape[1] != 32 || shape[2] != 63) {
      _net.close();
      throw StateError('입력 shape $shape ≠ [1, 32, 63]');
    }
    _out = Float32List(_net.getOutputTensor(0).shape.last);
  }

  final Interpreter _net;
  late final Float32List _out;

  @override
  List<num> predict(Float32List input) {
    _net.run(input, _out);
    return Float32List.fromList(_out); // 다음 추론이 덮어쓰지 않게 복사
  }

  void close() => _net.close();
}

Future<Uint8List> _httpGet(Uri url) => _httpGetNoTimeout(url).timeout(loadTimeout);

Future<Uint8List> _httpGetNoTimeout(Uri url) async {
  final client = HttpClient()..connectionTimeout = loadTimeout;
  try {
    final res = await (await client.getUrl(url)).close();
    if (res.statusCode < 200 || res.statusCode >= 300) throw HttpException('HTTP ${res.statusCode}', uri: url);
    final b = BytesBuilder(copy: false);
    await res.forEach(b.add);
    return b.takeBytes();
  } finally {
    client.close();
  }
}

/// [appVersion]은 min_app_version 비교용. 꺼진 플랫폼·버전이면 모델 파일을 내려받지 않는다.
/// [fetch]·[createRuntime]은 테스트용 주입점(기본: dart:io HttpClient, [LiteRtRuntime]).
Future<LoadedModel> loadAndroidModel({
  required Uri manifestUrl,
  String? appVersion,
  Fetch? fetch,
  CreateRuntime? createRuntime,
}) async {
  final get = fetch ?? _httpGet;
  Future<Uint8List> verified(Uri url, Object? want) async {
    final b = await get(url);
    if (want is! String || sha256.convert(b).toString() != want.toLowerCase()) throw _Sha();
    return b;
  }

  Map<String, Object?>? manifest, labels;
  try {
    manifest = jsonDecode(utf8.decode(await get(manifestUrl))) as Map<String, Object?>;
    final labelsUrl = manifestUrl.resolve(manifest['labels_url'] as String);
    labels = jsonDecode(utf8.decode(await verified(labelsUrl, manifest['labels_sha256']))) as Map<String, Object?>;

    // 단어와 무관한 판단(enabled·spec_version·min_app_version 등)에서 막히면 모델 파일은 받지 않는다
    final pre = modelGate(manifest: manifest, labels: labels, platform: _platform, appVersion: appVersion, wordKey: '\u0000');
    if (!pre.use && pre.reason != FallbackReason.wordNotInModel) return LoadedModel(manifest: manifest, labels: labels);

    final art = (manifest['artifacts'] as Map)[_platform] as Map;
    final base = manifestUrl.resolve(art['url'] as String);
    final files = <String, Uint8List>{};
    for (final f in ((art['files'] as List?) ?? const []).cast<Map>()) {
      final path = f['path'] as String;
      files[path] = await verified(base.resolve(path), f['sha256']);
    }
    final bytes = files[_modelFile];
    if (bytes == null) throw StateError('매니페스트 files에 $_modelFile 없음'); // sha256으로 확인하지 않은 파일은 쓰지 않는다
    return LoadedModel(manifest: manifest, labels: labels, runtime: (createRuntime ?? LiteRtRuntime.new)(bytes));
  } on _Sha {
    return LoadedModel(manifest: manifest, labels: labels, loadError: FallbackReason.shaMismatch);
  } catch (_) {
    return LoadedModel(manifest: manifest, labels: labels, loadError: FallbackReason.loadFailed);
  }
}
