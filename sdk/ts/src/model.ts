/**
 * 모델 사용 판단(스펙 §7·§7.0·§7.1)과 모델 점수(§6). 외부 의존성 없음.
 *
 * 매니페스트·labels를 내려받고 sha256을 확인하는 건 로더(런타임 어댑터) 몫이다. 로더가 실패하면 `loadError`로 알려 준다.
 * 판단 결과는 세 SDK가 같아야 한다(vectors/model-gate-cases.json).
 */
import * as S from "./spec.js";

export type Platform = "web" | "android" | "ios";
export type LoadError = "load_failed" | "sha_mismatch";
export type GateReason =
  | "model_not_configured"
  | "model_disabled"
  | "word_not_in_model"
  | "word_disabled"
  | "load_failed"
  | "sha_mismatch"
  | "spec_mismatch"
  | "app_version";

export interface ManifestArtifact {
  url?: string;
  files?: readonly { path: string; sha256: string }[];
  enabled?: boolean;
  min_app_version?: string;
}

/** 배포 매니페스트(§7.1) */
export interface Manifest {
  spec_version: string;
  model_version: string;
  enabled?: boolean;
  labels_url?: string;
  labels_sha256?: string;
  disabled_words?: readonly { word_key: string; word_id?: string | null }[];
  artifacts: Partial<Record<Platform, ManifestArtifact>>;
}

/** labels.json(§5) */
export interface Labels {
  spec_version: string;
  model_version: string;
  temperature: number;
  labels: readonly { index: number; word_key: string | null; word_id?: string | null; name?: string }[];
}

export interface GateInput {
  manifest?: Manifest | null;
  labels?: Labels | null;
  platform: Platform;
  /** 앱 버전("1.2.0"). min_app_version이 있는데 없으면 폴백 */
  appVersion?: string | null;
  wordKey: string;
  enableModel?: boolean;
  loadError?: LoadError | null;
}

export type GateResult =
  | { use: true; index: number; temperature: number; modelVersion: string }
  | { use: false; reason: GateReason };

/** "1.2.10" → [1, 2, 10]. 숫자·점 외 문자가 있으면 null(→ 폴백) */
function parseVersion(v: string): number[] | null {
  return /^\d+(\.\d+)*$/.test(v) ? v.split(".").map(Number) : null;
}

function versionAtLeast(have: string, min: string): boolean {
  const a = parseVersion(have);
  const b = parseVersion(min);
  if (!a || !b) return false;
  for (let i = 0; i < Math.max(a.length, b.length); i++) {
    const x = a[i] ?? 0;
    const y = b[i] ?? 0;
    if (x !== y) return x > y;
  }
  return true;
}

/** 모델을 쓸지 판단한다. 순서는 model-gate-cases.json `description`과 같다. */
export function modelGate(input: GateInput): GateResult {
  const { manifest, labels } = input;
  if (input.enableModel === false) return { use: false, reason: "model_disabled" };
  if (input.loadError) return { use: false, reason: input.loadError };
  if (!manifest || !labels) return { use: false, reason: "model_not_configured" };
  if (manifest.spec_version !== S.SPEC_VERSION || labels.spec_version !== S.SPEC_VERSION) {
    return { use: false, reason: "spec_mismatch" };
  }
  const tau = labels.temperature;
  if (labels.model_version !== manifest.model_version || !(Number.isFinite(tau) && tau > 0)) {
    return { use: false, reason: "load_failed" };
  }
  const artifact = manifest.artifacts?.[input.platform];
  if (manifest.enabled === false || !artifact || artifact.enabled === false) return { use: false, reason: "model_disabled" };
  if (artifact.min_app_version != null && !(input.appVersion && versionAtLeast(input.appVersion, artifact.min_app_version))) {
    return { use: false, reason: "app_version" };
  }
  if ((manifest.disabled_words ?? []).some((w) => w.word_key === input.wordKey)) return { use: false, reason: "word_disabled" };
  const label = labels.labels.find((l) => l.word_key === input.wordKey && l.name !== "other");
  if (!label) return { use: false, reason: "word_not_in_model" };
  return { use: true, index: label.index, temperature: tau, modelVersion: manifest.model_version };
}

/** §6 점수: `100 × softmax(logits / τ)[target]` (Float64, 최댓값을 빼서 계산) */
export function modelScore(logits: ArrayLike<number>, temperature: number, target: number): number {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i] / temperature);
  let sum = 0.0;
  for (let i = 0; i < logits.length; i++) sum += Math.exp(logits[i] / temperature - max);
  return (100.0 * Math.exp(logits[target] / temperature - max)) / sum;
}
