// 웹 로더(sueori-scoring/tfjs): 매니페스트 → labels·모델 파일 sha256 → TF.js 로드 → 엔진 연결
import assert from "node:assert/strict";
import { createHash, webcrypto } from "node:crypto";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import * as tf from "@tensorflow/tfjs";
import { ScoringEngine } from "../dist/index.js";
import { loadWebModel } from "../dist/tfjs.js";

globalThis.crypto ??= webcrypto; // Node 18
await tf.setBackend("cpu");

const C = JSON.parse(readFileSync(new URL("../../../vectors/model-gate-cases.json", import.meta.url), "utf8"));
const V = JSON.parse(readFileSync(new URL("../../../vectors/ai-io-v1-vectors.json", import.meta.url), "utf8"));
const base = C.gate.find((c) => c.name === "ios_use_model");
const sha = (b) => createHash("sha256").update(b).digest("hex");
const enc = (o) => Buffer.from(JSON.stringify(o));

// 실제 v0 구조(1D-CNN, 입력 [32,63] → 로짓 K개)를 닮은 작은 모델
const K = base.labels.labels.length;
const net = tf.sequential({
  layers: [
    tf.layers.conv1d({ inputShape: [32, 63], filters: 4, kernelSize: 3, activation: "relu" }),
    tf.layers.globalAveragePooling1d(),
    tf.layers.dense({ units: K }),
  ],
});
let art;
await net.save(tf.io.withSaveHandler(async (a) => ((art = a), { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: "JSON" } })));
const shard = Buffer.from(art.weightData);
const modelJson = enc({
  format: "layers-model",
  modelTopology: art.modelTopology,
  weightsManifest: [{ paths: ["group1-shard1of1.bin"], weights: art.weightSpecs }],
});
const labelsBytes = enc(base.labels);

function site({ web = {}, labelsSha = sha(labelsBytes), shardSha = sha(shard), manifestStatus = 200 } = {}) {
  const manifest = {
    ...base.manifest,
    labels_url: "v1/labels.json",
    labels_sha256: labelsSha,
    artifacts: {
      web: {
        url: "v1/web/model.json",
        files: [
          { path: "model.json", sha256: sha(modelJson) },
          { path: "group1-shard1of1.bin", sha256: shardSha },
        ],
        ...web,
      },
    },
  };
  const files = {
    "https://cdn.test/models/manifest.json": enc(manifest),
    "https://cdn.test/models/v1/labels.json": labelsBytes,
    "https://cdn.test/models/v1/web/model.json": modelJson,
    "https://cdn.test/models/v1/web/group1-shard1of1.bin": shard,
  };
  const seen = [];
  const fetch = async (url) => {
    seen.push(url);
    const b = files[url];
    const status = url.endsWith("manifest.json") ? manifestStatus : b ? 200 : 404;
    return new Response(status === 200 ? b : null, { status });
  };
  return { fetch, seen, load: (o = {}) => loadWebModel({ manifestUrl: "https://cdn.test/models/manifest.json", tf, fetch, ...o }) };
}

const dtw = V.dtw.find((c) => c.name === "same_motion_slower_noisy");
const req = { word: { wordKey: "family/mother", type: "dynamic", referenceFrames: dtw.reference }, capture: dtw.candidate.map((lm, k) => ({ tMs: 33 * k, hands: [{ handedness: "Right", landmarks: lm }] })) };
const engine = (model) => new ScoringEngine({ platform: "web", model });

test("tfjs: 정상 로드 → 로짓이 원 모델과 같고, 엔진이 method=model로 채점", async () => {
  const m = await (site().load());
  assert.equal(m.loadError, undefined);
  const x = Float32Array.from({ length: 32 * 63 }, (_, i) => Math.sin(i));
  const want = net.predict(tf.tensor(x, [1, 32, 63])).dataSync();
  assert.deepEqual(Array.from(m.runtime.predict(x)), Array.from(want));
  const r = engine(m).score(req);
  assert.equal(r.method, "model");
  assert.equal(r.fallbackReason, null);
});

test("tfjs: labels·샤드 sha256 불일치 → sha_mismatch 폴백", async () => {
  for (const o of [{ labelsSha: "0".repeat(64) }, { shardSha: "0".repeat(64) }]) {
    const m = await site(o).load();
    assert.equal(m.loadError, "sha_mismatch");
    assert.equal(engine(m).score(req).fallbackReason, "sha_mismatch");
  }
});

test("tfjs: 매니페스트 없음·files에 없는 샤드 → load_failed 폴백", async () => {
  const noManifest = await site({ manifestStatus: 404 }).load();
  assert.equal(noManifest.loadError, "load_failed");
  const unlisted = await site({ web: { files: [{ path: "model.json", sha256: sha(modelJson) }] } }).load();
  assert.equal(unlisted.loadError, "load_failed");
  assert.equal(engine(unlisted).score(req).fallbackReason, "load_failed");
});

test("tfjs: web 꺼짐·앱 버전 미달이면 모델 파일을 받지 않고 그 이유로 폴백", async () => {
  for (const [o, appVersion, reason] of [[{ enabled: false }, null, "model_disabled"], [{ min_app_version: "2.0.0" }, "1.0.0", "app_version"]]) {
    const s = site({ web: o });
    const m = await s.load({ appVersion });
    assert.equal(m.runtime, null);
    assert.ok(!s.seen.some((u) => u.includes("/web/")), s.seen.join());
    assert.equal(new ScoringEngine({ platform: "web", appVersion, model: m }).score(req).fallbackReason, reason);
  }
});
