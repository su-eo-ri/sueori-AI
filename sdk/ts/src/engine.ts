/**
 * 채점 엔진 — 앱이 호출하는 공개 API. 설계: 볼트 `06-AI/수어리 - 채점 SDK 설계 (초안).md`.
 *
 * 옵션 `model`이 없으면 폴백 전용(0.1과 같음). 있으면 §7 판단(model.ts)을 통과한 단어만 모델로 채점하고
 * 나머지는 폴백한다. score() 모양은 0.1과 같다.
 */
import {
  type Frame,
  type TrackInput,
  InvalidInput,
  checkFrame,
  dynamicTensor,
  recordingDurationMs as durationFromTMs,
  scoreTracks,
  staticTensor,
} from "./core.js";
import { type GateReason, type Labels, type LoadError, type Manifest, type Platform, modelGate, modelScore } from "./model.js";
import * as S from "./spec.js";

export type WordType = "static" | "dynamic";

export interface WordReference {
  /** 단어 정본 키(예: "family/husband"). 모델 라벨·disabled_words 대조에 쓴다 */
  wordKey: string;
  type: WordType;
  /** 기준 프레임들. 정적은 길이 1. 각 프레임은 21개 [x, y, z](MediaPipe 이미지 좌표) */
  referenceFrames: readonly Frame[];
  /** 기준 프레임별 시각(ms). 녹화 길이 계산에 쓴다(없으면 3초) */
  referenceTMs?: readonly number[] | null;
}

export interface CapturedHand {
  /** MediaPipe handedness 라벨("Left"/"Right"). 없으면 null */
  handedness?: string | null;
  landmarks: Frame;
}

export interface CapturedFrame {
  /** 프레임 캡처 시각(ms, 추론 완료 시각이 아님) */
  tMs: number;
  /** 잡힌 손 전부. 손이 없으면 빈 배열 */
  hands: readonly CapturedHand[];
}

export interface FrameSize {
  width: number;
  height: number;
  rotation: number;
}

export interface ScoreRequest {
  word: WordReference;
  capture: readonly CapturedFrame[];
  /** 0.1은 받기만 한다(스펙 TODO-7 종횡비 보정 대비) */
  frameSize?: FrameSize | null;
  /** 0.1은 받기만 한다 */
  inputMirrored?: boolean | null;
}

export type ScoreStatus = "ok" | "no_hand" | "insufficient_frames" | "invalid";
export type ScoreMethod = "model" | "dtw" | "distance";
export type FallbackReason = GateReason;

export interface ScoreResult {
  status: ScoreStatus;
  /** 0~100. status가 "ok"일 때만 */
  score: number | null;
  passed: boolean;
  threshold: number;
  method: ScoreMethod | null;
  /** 모델을 쓰지 않은 이유(모델 채점이면 null). 옵션 model이 없으면 "model_not_configured" */
  fallbackReason: FallbackReason | null;
  /** 폴백에서 좌우 반전 쪽을 썼는지(스펙 §10.5) */
  mirrored: boolean;
  /** 채점에 쓴 손(handedness 라벨, 없으면 "") */
  track: string | null;
  specVersion: string;
  modelVersion: string | null;
  sdkVersion: string;
  /** 폴백: distance 또는 avgCost·pathLength / 모델: targetProbability(0~1) */
  details: { distance?: number; avgCost?: number; pathLength?: number; targetProbability?: number };
}

/** 모델 런타임 어댑터(TF.js·TFLite). 입력은 [1, 32, 63] float32를 펼친 것(길이 2016), 출력은 로짓 [K] */
export interface ModelRuntime {
  predict(input: Float32Array): ArrayLike<number>;
}

/** 로더가 준비한 모델. 로더는 sha256까지 확인하고, 실패하면 loadError만 채운다 */
export interface LoadedModel {
  manifest?: Manifest | null;
  labels?: Labels | null;
  runtime?: ModelRuntime | null;
  loadError?: LoadError | null;
}

export interface ScoringEngineOptions {
  /** 쓰지 않는다(0.1 호환용). 원격 모델은 `sueori-scoring/tfjs`의 `loadWebModel`로 받아 `model`에 넘긴다 */
  manifestUrl?: string;
  /** false면 항상 폴백(디버깅·비교용) */
  enableModel?: boolean;
  /** 없으면 폴백 전용 */
  model?: LoadedModel | null;
  /** 매니페스트 artifacts에서 고를 플랫폼(기본 "web") */
  platform?: Platform;
  /** min_app_version 비교용 앱 버전("1.2.0") */
  appVersion?: string | null;
}

/** 스펙 §3: handedness 라벨별 트랙(처음 나타난 순서). 손이 없는 프레임은 버린다. */
function splitTracks(capture: readonly CapturedFrame[]): TrackInput[] {
  const byLabel = new Map<string, Frame[]>();
  for (const fr of capture) {
    for (const hand of fr.hands ?? []) {
      const label = hand.handedness ?? "";
      let frames = byLabel.get(label);
      if (!frames) byLabel.set(label, (frames = []));
      frames.push(hand.landmarks);
    }
  }
  return [...byLabel].map(([label, frames]) => ({ label, frames }));
}

function emptyResult(status: ScoreStatus, fallbackReason: FallbackReason | null = "model_not_configured"): ScoreResult {
  return {
    status,
    score: null,
    passed: false,
    threshold: S.PASS_THRESHOLD,
    method: null,
    fallbackReason,
    mirrored: false,
    track: null,
    specVersion: S.SPEC_VERSION,
    modelVersion: null,
    sdkVersion: S.SDK_VERSION,
    details: {},
  };
}

export class ScoringEngine {
  readonly specVersion = S.SPEC_VERSION;
  readonly sdkVersion = S.SDK_VERSION;

  constructor(private readonly options: ScoringEngineOptions = {}) {}

  /** 동적 단어 녹화 길이(스펙 §10.3). 기준 시각이 없으면 3000ms */
  recordingDurationMs(word: Pick<WordReference, "referenceTMs">): number {
    const t = word.referenceTMs;
    if (!t || t.length === 0) return S.DEFAULT_RECORDING_MS;
    return durationFromTMs(t[0], t[t.length - 1]);
  }

  /**
   * 채점. 트랙(손)마다 채점해 최고점을 쓴다(동점이면 먼저 나타난 손).
   * 정적 단어는 트랙의 가운데 프레임 1장, 동적 단어는 트랙 전체(유효 프레임 8개 이상)를 쓴다.
   * 기준 데이터가 잘못되면 InvalidInput을 던진다(앱·콘텐츠 오류). 사용자 입력 문제는 status로 돌려준다.
   */
  score(request: ScoreRequest): ScoreResult {
    const { word } = request;
    if (word.type !== "static" && word.type !== "dynamic") throw new InvalidInput(`word.type 값 이상: ${word.type}`);
    if (!word.referenceFrames || word.referenceFrames.length === 0) throw new InvalidInput("기준 프레임이 없음");
    word.referenceFrames.forEach(checkFrame);

    const tracks = splitTracks(request.capture ?? []);
    let reason = this.modelReason(word.wordKey);
    if (tracks.length === 0) return emptyResult("no_hand", reason.fallbackReason);

    if (reason.gate?.use) {
      try {
        const m = scoreModelTracks(tracks, word.type === "dynamic", this.options.model!, reason.gate.index, reason.gate.temperature);
        if (m) {
          return {
            ...emptyResult("ok", null),
            score: m.score,
            passed: m.score >= S.PASS_THRESHOLD,
            method: "model",
            track: m.label,
            modelVersion: reason.gate.modelVersion,
            details: { targetProbability: m.score / 100 },
          };
        }
        // 쓸 수 있는 트랙이 없으면 폴백도 ok가 아니다 → 아래에서 status만 정한다
      } catch {
        reason = { gate: null, fallbackReason: "load_failed" }; // 추론 오류(§7) → 폴백
      }
    }

    const { best, sawShort } = scoreTracks(word.referenceFrames, tracks, word.type === "dynamic");
    if (best) {
      const score = best.result.score;
      const details =
        best.kind === "distance"
          ? { distance: best.result.distance }
          : { avgCost: best.result.avgCost, pathLength: best.result.pathLength };
      return {
        ...emptyResult("ok", reason.fallbackReason),
        score,
        passed: score >= S.PASS_THRESHOLD,
        method: best.kind,
        mirrored: best.result.mirrored,
        track: best.label,
        details,
      };
    }
    return emptyResult(sawShort ? "insufficient_frames" : "invalid", reason.fallbackReason);
  }

  private modelReason(wordKey: string): { gate: ReturnType<typeof modelGate> | null; fallbackReason: FallbackReason | null } {
    const { model, platform, appVersion, enableModel } = this.options;
    if (!model) return { gate: null, fallbackReason: enableModel === false ? "model_disabled" : "model_not_configured" };
    let gate = modelGate({
      manifest: model.manifest,
      labels: model.labels,
      platform: platform ?? "web",
      appVersion,
      wordKey,
      enableModel,
      loadError: model.loadError ?? null,
    });
    // 로더는 이 플랫폼에서 꺼진 모델을 내려받지 않는다 → 런타임이 없다는 건 모델을 쓸 단어에서만 오류다
    if (gate.use && !model.runtime) gate = { use: false, reason: "load_failed" };
    return { gate, fallbackReason: gate.use ? null : gate.reason };
  }
}

/** 트랙별 모델 점수 → 최고점(동점이면 먼저 나타난 트랙). 트랙 거르기는 폴백(scoreTracks)과 같다. 추론 오류는 던진다 */
function scoreModelTracks(
  tracks: readonly TrackInput[],
  dynamic: boolean,
  model: LoadedModel,
  target: number,
  temperature: number,
): { label: string; score: number } | null {
  let best: { label: string; score: number } | null = null;
  for (const t of tracks) {
    if (t.frames.length === 0) continue;
    try {
      t.frames.forEach(checkFrame);
    } catch {
      continue;
    }
    if (dynamic && t.frames.length < S.MIN_DYNAMIC_FRAMES) continue;
    const tensor = dynamic ? dynamicTensor(t.frames) : staticTensor(t.frames[Math.floor(t.frames.length / 2)]);
    const logits = model.runtime!.predict(Float32Array.from(tensor.flat()));
    if (logits.length !== model.labels!.labels.length) throw new Error(`로짓 ${logits.length}개 ≠ 라벨 ${model.labels!.labels.length}개`);
    // GPU delegate는 NaN·Infinity를 낼 수 있다 → 추론 오류(§7)로 보고 폴백. labels index가 범위 밖이어도 같다
    if (!Array.prototype.every.call(logits, Number.isFinite) || !(target >= 0 && target < logits.length)) {
      throw new Error("로짓에 유한수가 아닌 값이 있거나 라벨 index가 범위 밖");
    }
    const score = modelScore(logits, temperature, target);
    if (best === null || score > best.score) best = { label: t.label, score };
  }
  return best;
}
