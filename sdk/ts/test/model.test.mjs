// 모델 사용 판단(§7)·모델 점수(§6) — 세 SDK 공통 케이스 vectors/model-gate-cases.json
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { ScoringEngine, modelGate, modelScore } from "../dist/index.js";

const C = JSON.parse(readFileSync(new URL("../../../vectors/model-gate-cases.json", import.meta.url), "utf8"));

for (const c of C.gate) {
  test(`gate: ${c.name}`, () => {
    const r = modelGate({
      manifest: c.manifest,
      labels: c.labels,
      platform: c.platform,
      appVersion: c.app_version,
      wordKey: c.word_key,
      enableModel: c.enable_model,
      loadError: c.load_error,
    });
    const e = c.expect;
    if (e.use) assert.deepEqual(r, { use: true, index: e.index, temperature: e.temperature, modelVersion: e.model_version });
    else assert.deepEqual(r, { use: false, reason: e.reason });
  });
}

for (const c of C.score) {
  test(`score: ${c.name}`, () => {
    const s = modelScore(c.logits, c.temperature, c.target);
    assert.ok(Math.abs(s - c.expected_score) <= C.score_tolerance, `${s} vs ${c.expected_score}`);
    assert.equal(s >= 80, c.expected_pass);
  });
}

// ── 엔진 연결(가짜 런타임) ──
const V = JSON.parse(readFileSync(new URL("../../../vectors/ai-io-v1-vectors.json", import.meta.url), "utf8"));
const dtw = V.dtw.find((c) => c.name === "same_motion_slower_noisy");
const capture = (frames, handedness = "Right") => frames.map((lm, k) => ({ tMs: 33 * k, hands: [{ handedness, landmarks: lm }] }));
const base = C.gate.find((c) => c.name === "ios_use_model");
const req = (wordKey = "family/mother") => ({ word: { wordKey, type: "dynamic", referenceFrames: dtw.reference }, capture: capture(dtw.candidate) });
const engineWith = (runtime, extra = {}) =>
  new ScoringEngine({ platform: "ios", model: { manifest: base.manifest, labels: base.labels, runtime }, ...extra });

test("engine: 판단 통과 → method=model, 점수 = modelScore, 입력은 [1,32,63] 펼침", () => {
  let seen;
  const logits = [5.0, 0.0, -1.0];
  const r = engineWith({ predict: (x) => ((seen = x), logits) }).score(req());
  assert.equal(seen.length, 32 * 63);
  assert.ok(seen instanceof Float32Array);
  assert.equal(r.method, "model");
  assert.equal(r.fallbackReason, null);
  assert.equal(r.modelVersion, "v0.0.0-test");
  assert.ok(Math.abs(r.score - modelScore(logits, 1.5, 0)) <= 1e-12);
  assert.equal(r.passed, r.score >= 80);
  assert.ok(Math.abs(r.details.targetProbability - r.score / 100) <= 1e-15);
});

test("engine: 판단 실패 단어는 폴백 + 이유, 모델 버전은 비움", () => {
  const r = engineWith({ predict: () => assert.fail("호출되면 안 됨") }).score(req("family/sister"));
  assert.equal(r.method, "dtw");
  assert.equal(r.fallbackReason, "word_disabled");
  assert.equal(r.modelVersion, null);
  assert.ok(Math.abs(r.score - dtw.expected.score) <= 1e-9);
});

test("engine: 추론 오류·로짓 개수 불일치 → load_failed 폴백", () => {
  for (const predict of [() => { throw new Error("boom"); }, () => [1, 2], () => [NaN, 0, 0], () => [Infinity, 0, 0]]) {
    const r = engineWith({ predict }).score(req());
    assert.equal(r.method, "dtw");
    assert.equal(r.fallbackReason, "load_failed");
  }
});

test("engine: labels index가 로짓 범위 밖 → load_failed 폴백", () => {
  const labels = { ...base.labels, labels: base.labels.labels.map((l) => (l.word_key === "family/mother" ? { ...l, index: 99 } : l)) };
  const r = new ScoringEngine({ platform: "ios", model: { manifest: base.manifest, labels, runtime: { predict: () => [0, 0, 0] } } }).score(req());
  assert.equal(r.method, "dtw");
  assert.equal(r.fallbackReason, "load_failed");
});

test("engine: 런타임 없이 매니페스트만 있으면 load_failed, enableModel=false면 model_disabled", () => {
  assert.equal(engineWith(null).score(req()).fallbackReason, "load_failed");
  assert.equal(engineWith(null).score(req("family/brother")).fallbackReason, "word_not_in_model"); // 런타임은 쓸 단어에서만 필요
  assert.equal(engineWith({ predict: () => [0, 0, 0] }, { enableModel: false }).score(req()).fallbackReason, "model_disabled");
});

test("engine: 프레임이 모자라면 모델이어도 insufficient_frames", () => {
  const r = engineWith({ predict: () => [0, 0, 0] }).score({ ...req(), capture: capture(dtw.candidate.slice(0, 7)) });
  assert.equal(r.status, "insufficient_frames");
});
