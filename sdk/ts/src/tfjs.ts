/**
 * sueori-scoring/tfjs — 웹 모델 로더 + TF.js 런타임 어댑터(SDK 0.2).
 *
 *   import * as tf from "@tensorflow/tfjs";
 *   import { ScoringEngine } from "sueori-scoring";
 *   import { loadWebModel } from "sueori-scoring/tfjs";
 *   const model = await loadWebModel({ manifestUrl, tf, appVersion: "1.2.0" });
 *   const engine = new ScoringEngine({ platform: "web", appVersion: "1.2.0", model });
 *
 * 매니페스트(§7.1) → labels(sha256) → 이 플랫폼에서 모델을 쓸 수 있을 때만 artifacts.web.files 전부(sha256) → TF.js 로드.
 * 실패해도 던지지 않고 `loadError`를 채워 돌려준다(엔진이 §7 폴백). sha256은 Web Crypto를 쓴다(브라우저 보안 컨텍스트, Node ≥19).
 * `tf`는 앱이 넘긴다 — 0.1만 쓰는 앱은 TF.js를 번들하지 않는다.
 */
import type * as TF from "@tensorflow/tfjs";
import type { LoadedModel } from "./engine.js";
import { modelGate, type Labels, type Manifest } from "./model.js";
import * as S from "./spec.js";

export interface LoadWebModelOptions {
  manifestUrl: string;
  tf: Pick<typeof TF, "loadLayersModel" | "tensor" | "tidy">;
  /** min_app_version 비교용. 꺼진 플랫폼·버전이면 모델 파일을 내려받지 않는다 */
  appVersion?: string | null;
  fetch?: typeof globalThis.fetch;
}

class Sha extends Error {}

/** 요청 하나의 제한 시간(CTO PR #27 비차단 ③). 세 로더가 같은 값을 쓴다 */
export const LOAD_TIMEOUT_MS = 15_000;

async function hex(buf: ArrayBuffer): Promise<string> {
  const d = new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256", buf));
  return Array.from(d, (b) => b.toString(16).padStart(2, "0")).join("");
}

export async function loadWebModel(options: LoadWebModelOptions): Promise<LoadedModel> {
  const fetch = options.fetch ?? globalThis.fetch;
  const get = async (url: string): Promise<ArrayBuffer> => {
    const r = await fetch(url, { signal: AbortSignal.timeout(LOAD_TIMEOUT_MS) });
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    return r.arrayBuffer();
  };
  const verified = async (url: string, sha256: string | undefined): Promise<ArrayBuffer> => {
    const buf = await get(url);
    if (!sha256 || (await hex(buf)) !== sha256.toLowerCase()) throw new Sha();
    return buf;
  };

  let manifest: Manifest | null = null;
  let labels: Labels | null = null;
  try {
    manifest = JSON.parse(new TextDecoder().decode(await get(options.manifestUrl))) as Manifest;
    const labelsUrl = new URL(manifest.labels_url!, options.manifestUrl).href;
    labels = JSON.parse(new TextDecoder().decode(await verified(labelsUrl, manifest.labels_sha256))) as Labels;

    // 단어와 무관한 판단(enabled·spec_version·min_app_version 등)에서 막히면 모델 파일은 받지 않는다
    const pre = modelGate({ manifest, labels, platform: "web", appVersion: options.appVersion, wordKey: "\u0000" });
    if (!pre.use && pre.reason !== "word_not_in_model") return { manifest, labels, runtime: null };

    const art = manifest.artifacts.web!;
    const base = new URL(art.url!, options.manifestUrl);
    const files = new Map<string, ArrayBuffer>();
    for (const f of art.files ?? []) files.set(f.path, await verified(new URL(f.path, base).href, f.sha256));

    const modelJson = JSON.parse(new TextDecoder().decode(files.get("model.json"))) as TF.io.ModelJSON;
    const weightSpecs: TF.io.WeightsManifestEntry[] = [];
    const shards: Uint8Array[] = [];
    for (const group of modelJson.weightsManifest) {
      weightSpecs.push(...group.weights);
      for (const p of group.paths) {
        const b = files.get(p);
        if (!b) throw new Error(`매니페스트 files에 없는 샤드: ${p}`); // sha256으로 확인하지 않은 파일은 쓰지 않는다
        shards.push(new Uint8Array(b));
      }
    }
    const weightData = new Uint8Array(shards.reduce((n, s) => n + s.length, 0));
    shards.reduce((off, s) => (weightData.set(s, off), off + s.length), 0);

    const tf = options.tf;
    const net = await tf.loadLayersModel({
      load: async () => ({
        modelTopology: modelJson.modelTopology,
        format: modelJson.format,
        generatedBy: modelJson.generatedBy,
        convertedBy: modelJson.convertedBy,
        weightSpecs,
        weightData: weightData.buffer,
      }),
    });
    const runtime = {
      predict: (input: Float32Array) =>
        tf.tidy(() => (net.predict(tf.tensor(input, [1, S.SEQUENCE_LENGTH, S.FEATURES])) as TF.Tensor).dataSync()),
    };
    return { manifest, labels, runtime };
  } catch (e) {
    return { manifest, labels, loadError: e instanceof Sha ? "sha_mismatch" : "load_failed" };
  }
}
