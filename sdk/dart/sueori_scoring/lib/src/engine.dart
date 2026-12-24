/// 채점 엔진 — 앱이 호출하는 공개 API. 설계: 볼트 `06-AI/수어리 - 채점 SDK 설계 (초안).md`.
///
/// 옵션 `model`이 없으면 폴백 전용(0.1과 같음). 있으면 §7 판단(model.dart)을 통과한 단어만 모델로 채점하고
/// 나머지는 폴백한다. score() 모양은 0.1과 같다.
library;

import 'dart:typed_data';

import 'core.dart';
import 'model.dart';
import 'spec.dart' as s;

export 'model.dart' show FallbackReason, GateResult, modelGate, modelScore;

/// 정적(지문자) / 동적(단어). 세 SDK 공통 문자열은 [wire]("static"/"dynamic")
enum WordType {
  staticSign('static'),
  dynamicSign('dynamic');

  const WordType(this.wire);
  final String wire;
}

class WordReference {
  const WordReference({
    required this.wordKey,
    required this.type,
    required this.referenceFrames,
    this.referenceTMs,
  });

  /// 단어 정본 키(예: "family/husband"). 모델 라벨·disabled_words 대조에 쓴다
  final String wordKey;
  final WordType type;

  /// 기준 프레임들. 정적은 길이 1. 각 프레임은 21개 [x, y, z](MediaPipe 이미지 좌표)
  final List<Frame> referenceFrames;

  /// 기준 프레임별 시각(ms). 녹화 길이 계산에 쓴다(없으면 3초)
  final List<num>? referenceTMs;
}

class CapturedHand {
  const CapturedHand({this.handedness, required this.landmarks});

  /// MediaPipe handedness 라벨("Left"/"Right"). 없으면 null
  final String? handedness;
  final Frame landmarks;
}

class CapturedFrame {
  const CapturedFrame({required this.tMs, required this.hands});

  /// 프레임 캡처 시각(ms, 추론 완료 시각이 아님)
  final num tMs;

  /// 잡힌 손 전부. 손이 없으면 빈 리스트
  final List<CapturedHand> hands;
}

class FrameSize {
  const FrameSize({required this.width, required this.height, this.rotation = 0});
  final int width;
  final int height;
  final int rotation;
}

class ScoreRequest {
  const ScoreRequest({required this.word, required this.capture, this.frameSize, this.inputMirrored});
  final WordReference word;
  final List<CapturedFrame> capture;

  /// 0.1은 받기만 한다(스펙 TODO-7 종횡비 보정 대비)
  final FrameSize? frameSize;

  /// 0.1은 받기만 한다
  final bool? inputMirrored;
}

enum ScoreStatus { ok, noHand, insufficientFrames, invalid }

enum ScoreMethod { model, dtw, distance }

/// 세 SDK 공통 문자열 값(BE 저장·로그용)
const _statusWire = {
  ScoreStatus.ok: 'ok',
  ScoreStatus.noHand: 'no_hand',
  ScoreStatus.insufficientFrames: 'insufficient_frames',
  ScoreStatus.invalid: 'invalid',
};

/// 모델 런타임 어댑터(TFLite). 입력은 [1, 32, 63] float32를 펼친 것(길이 2016), 출력은 로짓 [K]
abstract interface class ModelRuntime {
  List<num> predict(Float32List input);
}

/// 로더가 준비한 모델. 로더는 sha256까지 확인하고, 실패하면 [loadError]만 채운다.
/// [manifest]·[labels]는 파싱한 JSON 그대로(스펙 §7.1·§5)
class LoadedModel {
  const LoadedModel({this.manifest, this.labels, this.runtime, this.loadError});
  final Map<String, Object?>? manifest;
  final Map<String, Object?>? labels;
  final ModelRuntime? runtime;
  final FallbackReason? loadError;
}

class ScoreResult {
  const ScoreResult({
    required this.status,
    this.score,
    this.method,
    this.fallbackReason = FallbackReason.modelNotConfigured,
    this.mirrored = false,
    this.track,
    this.modelVersion,
    this.details = const {},
  });

  final ScoreStatus status;

  /// 0~100. status가 ok일 때만
  final double? score;
  bool get passed => score != null && score! >= s.passThreshold;
  double get threshold => s.passThreshold;
  final ScoreMethod? method;

  /// 모델을 쓰지 않은 이유(모델 채점이면 null). 옵션 model이 없으면 modelNotConfigured
  final FallbackReason? fallbackReason;

  /// 폴백에서 좌우 반전 쪽을 썼는지(스펙 §10.5)
  final bool mirrored;

  /// 채점에 쓴 손(handedness 라벨, 없으면 "")
  final String? track;
  String get specVersion => s.specVersion;
  final String? modelVersion;
  String get sdkVersion => s.sdkVersion;

  /// 폴백: distance 또는 avgCost·pathLength / 모델: targetProbability(0~1)
  final Map<String, num> details;

  /// 세 SDK 공통 필드 이름(TS ScoreResult와 같음)
  Map<String, Object?> toJson() => {
        'status': _statusWire[status],
        'score': score,
        'passed': passed,
        'threshold': threshold,
        'method': method?.name,
        'fallbackReason': fallbackReason?.wire,
        'mirrored': mirrored,
        'track': track,
        'specVersion': specVersion,
        'modelVersion': modelVersion,
        'sdkVersion': sdkVersion,
        'details': details,
      };
}

class ScoringEngine {
  /// [model]이 없으면 폴백 전용. [platform]은 매니페스트 artifacts 키("web"/"android"/"ios"),
  /// [appVersion]은 min_app_version 비교용. [enableModel]이 false면 항상 폴백.
  /// [manifestUrl]은 로더(다음 단계)에서 쓰는 자리라 지금은 무시한다
  ScoringEngine({
    String? manifestUrl,
    this.enableModel = true,
    this.model,
    this.platform = 'android',
    this.appVersion,
  });

  final bool enableModel;
  final LoadedModel? model;
  final String platform;
  final String? appVersion;

  String get specVersion => s.specVersion;
  String get sdkVersion => s.sdkVersion;

  /// 동적 단어 녹화 길이(스펙 §10.3). 기준 시각이 없으면 3000ms
  int recordingDurationMs(WordReference word) {
    final t = word.referenceTMs;
    if (t == null || t.isEmpty) return s.defaultRecordingMs;
    return recordingDurationMsFromTMs(t.first, t.last);
  }

  /// 채점. 트랙(손)마다 채점해 최고점을 쓴다(동점이면 먼저 나타난 손).
  /// 정적 단어는 트랙의 가운데 프레임 1장, 동적 단어는 트랙 전체(유효 프레임 8개 이상)를 쓴다.
  /// 기준 데이터가 잘못되면 [InvalidInput]을 던진다(앱·콘텐츠 오류). 사용자 입력 문제는 status로 돌려준다.
  ScoreResult score(ScoreRequest request) {
    final word = request.word;
    if (word.referenceFrames.isEmpty) throw InvalidInput('기준 프레임이 없음');
    word.referenceFrames.forEach(checkFrame);

    final byLabel = <String, List<Frame>>{};
    for (final fr in request.capture) {
      for (final hand in fr.hands) {
        byLabel.putIfAbsent(hand.handedness ?? '', () => []).add(hand.landmarks);
      }
    }
    final isDynamic = word.type == WordType.dynamicSign;
    final m = model;
    GateResult? gate;
    FallbackReason? reason;
    if (m == null) {
      reason = enableModel ? FallbackReason.modelNotConfigured : FallbackReason.modelDisabled;
    } else {
      gate = modelGate(
        manifest: m.manifest,
        labels: m.labels,
        platform: platform,
        appVersion: appVersion,
        wordKey: word.wordKey,
        enableModel: enableModel,
        loadError: m.loadError,
      );
      // 로더는 이 플랫폼에서 꺼진 모델을 내려받지 않는다 → 런타임이 없다는 건 모델을 쓸 단어에서만 오류다
      if (gate.reason == null && m.runtime == null) gate = const GateResult.fallback(FallbackReason.loadFailed);
      reason = gate.reason;
    }
    if (byLabel.isEmpty) return ScoreResult(status: ScoreStatus.noHand, fallbackReason: reason);

    final tracks = [for (final e in byLabel.entries) TrackInput(e.key, e.value)];
    if (gate != null && gate.use) {
      try {
        final best = _scoreModelTracks(tracks, isDynamic, m!, gate.index!, gate.temperature!);
        if (best != null) {
          return ScoreResult(
            status: ScoreStatus.ok,
            score: best.score,
            method: ScoreMethod.model,
            fallbackReason: null,
            track: best.label,
            modelVersion: gate.modelVersion,
            details: {'targetProbability': best.score / 100},
          );
        }
        // 쓸 수 있는 트랙이 없으면 폴백도 ok가 아니다 → 아래에서 status만 정한다
      } catch (_) {
        reason = FallbackReason.loadFailed; // 추론 오류(§7) → 폴백
      }
    }

    final out = scoreTracks(word.referenceFrames, tracks, dynamic: isDynamic);
    final best = out.best;
    if (best == null) {
      return ScoreResult(
          status: out.sawShort ? ScoreStatus.insufficientFrames : ScoreStatus.invalid, fallbackReason: reason);
    }
    final st = best.staticResult;
    final dt = best.dtwResult;
    return ScoreResult(
      status: ScoreStatus.ok,
      score: best.score,
      method: st != null ? ScoreMethod.distance : ScoreMethod.dtw,
      fallbackReason: reason,
      mirrored: best.mirrored,
      track: best.label,
      details: st != null ? {'distance': st.distance} : {'avgCost': dt!.avgCost, 'pathLength': dt.pathLength},
    );
  }
}

/// 트랙별 모델 점수 → 최고점(동점이면 먼저 나타난 트랙). 트랙 거르기는 폴백(scoreTracks)과 같다. 추론 오류는 던진다
({String label, double score})? _scoreModelTracks(
    List<TrackInput> tracks, bool isDynamic, LoadedModel model, int target, double temperature) {
  ({String label, double score})? best;
  final k = (model.labels!['labels'] as List).length;
  for (final t in tracks) {
    if (t.frames.isEmpty) continue;
    try {
      t.frames.forEach(checkFrame);
    } on InvalidInput {
      continue;
    }
    if (isDynamic && t.frames.length < s.minDynamicFrames) continue;
    final tensor = isDynamic ? dynamicTensor(t.frames) : staticTensor(t.frames[t.frames.length ~/ 2]);
    final logits = model.runtime!.predict(Float32List.fromList([for (final v in tensor) ...v]));
    if (logits.length != k) throw StateError('로짓 ${logits.length}개 ≠ 라벨 $k개');
    // GPU delegate는 NaN·Infinity를 낼 수 있다 → 추론 오류(§7)로 보고 폴백. labels index가 범위 밖이어도 같다
    if (logits.any((v) => !v.isFinite) || target < 0 || target >= k) {
      throw StateError('로짓에 유한수가 아닌 값이 있거나 라벨 index가 범위 밖');
    }
    final score = modelScore(logits, temperature, target);
    if (best == null || score > best.score) best = (label: t.label, score: score);
  }
  return best;
}

/// [recordingDurationMs] 코어 함수의 별칭(엔진 메서드와 이름이 겹치지 않게)
int recordingDurationMsFromTMs(num? firstTMs, num? lastTMs) => recordingDurationMs(firstTMs, lastTMs);
