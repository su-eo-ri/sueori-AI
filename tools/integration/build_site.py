"""SDK 통합 테스트 사이트를 만든다(CTO PR #31 비차단). 사용법은 tools/integration/README.md.

더미 모델(합성, 시드 고정) → 배치 1 TFLite + 매니페스트·labels(sha256) + Python 기대값(parity.json).
산출물은 build/integration/site(gitignore). 모델 바이너리는 커밋하지 않는다.

    uv run python tools/integration/build_site.py [출력 디렉토리]
"""
import hashlib, json, shutil, sys
from pathlib import Path
import numpy as np, tensorflow as tf
from sueori_ai import reference as ref
from sueori_ai.model import build_cnn
from sueori_ai.convert import to_tflite, tflite_predict, fixed_inputs, parity_vectors, scores

repo = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else repo / "build/integration"
tf.keras.utils.set_random_seed(7)
TAU, MV = 1.5, "v0.0.0-it"
m = build_cnn(3)
site = out / "site"; (site / "v1/android").mkdir(parents=True, exist_ok=True); (site / "v1/ios").mkdir(parents=True, exist_ok=True)
p, msg = to_tflite(m, site / "v1/android/model.tflite"); assert p, msg
(site / "v1/ios/model.tflite").write_bytes(p.read_bytes())
sha = lambda b: hashlib.sha256(b).hexdigest()

x = fixed_inputs()
keras = m.predict(x, verbose=0)
par = parity_vectors(x, keras, tau=TAU, model_version=MV)
par["python_tflite_max_err"] = float(np.abs(np.concatenate([tflite_predict(p, x[i:i+1]) for i in range(len(x))]) - keras).max())

# 끝단: 공통 벡터 dtw same_motion_slower_noisy 후보 전체 → 동적 텐서 → family/mother(index 0) 점수
V = json.loads((repo / "vectors/ai-io-v1-vectors.json").read_text())
c = next(c for c in V["dtw"] if c["name"] == "same_motion_slower_noisy")
t = np.asarray([ref.dynamic_tensor(c["candidate"])], dtype=np.float32)
par["e2e"] = {"case": c["name"], "word_key": "family/mother", "target": 0,
              "keras_logits": m.predict(t, verbose=0)[0].tolist(),
              "expected_score": float(scores(m.predict(t, verbose=0), TAU)[0][0])}

labels = json.loads((repo / "vectors/model-gate-cases.json").read_text())
labels = next(g for g in labels["gate"] if g["name"] == "ios_use_model")["labels"]
labels = {**labels, "model_version": MV, "temperature": TAU}
lb = json.dumps(labels).encode(); (site / "v1/labels.json").write_bytes(lb)
mb = p.read_bytes()
art = lambda plat: {"url": f"v1/{plat}/model.tflite", "files": [{"path": "model.tflite", "sha256": sha(mb)}]}
manifest = {"spec_version": "ai-io-v1", "model_version": MV, "enabled": True,
            "labels_url": "v1/labels.json", "labels_sha256": sha(lb), "disabled_words": [],
            "artifacts": {"web": {"url": "v1/web/model.json", "enabled": False, "files": []},
                          "android": art("android"), "ios": art("ios")}}
(site / "manifest.json").write_text(json.dumps(manifest))
(site / "parity.json").write_text(json.dumps(par))
shutil.copy(repo / "vectors/ai-io-v1-vectors.json", site)  # Android 테스트가 HTTP로 읽는다
print("site:", site)
print("ok", len(mb), "bytes; python tflite err", par["python_tflite_max_err"], "; e2e expected", par["e2e"]["expected_score"])
