"""Modal で ENTREC / CNSTSCORE の測定を回す。コンテナは同時に 1 つだけ(runs を順番に呼ぶ)。

  MODAL_PROFILE=modal-lab modal run latent_mini/modal_app.py --models Qwen/Qwen2.5-0.5B --limit 150 --tag pilot
  MODAL_PROFILE=modal-lab modal run latent_mini/modal_app.py --models Qwen/Qwen2.5-1.5B,Qwen/Qwen2.5-3B --tag main
  MODAL_PROFILE=modal-lab modal run latent_mini/modal_app.py --models Qwen/Qwen2.5-0.5B --random-init --tag main

事前に `python latent_mini/data.py` で latent_mini/work/sample.jsonl を作っておく。結果は latent_mini/results/<tag>_<モデル>.json に保存する。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
SAMPLE = HERE / "work" / "sample.jsonl"

app = modal.App("latent-multihop-mini")
vol = modal.Volume.from_name("latent-multihop-mini-cache", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.8.0", "transformers==4.57.1", "accelerate==1.10.1", "numpy==2.2.6", "sentencepiece==0.2.1")
         .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_file(SAMPLE, "/root/pkg/sample.jsonl")
         .add_local_dir(HERE.parent / "src", "/root/pkg/src", ignore=["__pycache__"])
         .add_local_file(HERE / "probe.py", "/root/pkg/latent_mini/probe.py"))

# 速度の目安(秒あたりの単価。Modal の公開価格を 1 時間あたりの値から割ったもの。README の費用の節を参照)
GPU_SMALL, GPU_MID, GPU_BIG = "A10G", "L40S", "A100-80GB"


def _impl(model: str, dtype: str, random_init: bool, limit: int, tag: str) -> dict:
    sys.path.insert(0, "/root/pkg/latent_mini")
    import probe
    rows = [json.loads(l) for l in open("/root/pkg/sample.jsonl", encoding="utf-8")]
    t = time.time()
    res = probe.run(model, rows, dtype, random_init, limit or None, log=lambda s: print(s, flush=True))
    res["sec_total"] = round(time.time() - t, 1)
    text = json.dumps(probe.compact(res))
    name = f"{tag}_{model.split('/')[-1]}{'_random' if random_init else ''}{'_' + dtype if dtype != 'float32' else ''}.json"
    Path("/cache/out").mkdir(parents=True, exist_ok=True)
    Path("/cache/out", name).write_text(text, encoding="utf-8")
    vol.commit()
    return {"name": name, "json": text}


KW = dict(image=image, cpu=4, memory=65536, volumes={"/cache": vol}, timeout=3 * 3600,
          secrets=[modal.Secret.from_name("huggingface-secret")])


@app.function(gpu=GPU_SMALL, **KW)
def run_small(model: str, dtype: str = "float32", random_init: bool = False, limit: int = 0, tag: str = "main"):
    return _impl(model, dtype, random_init, limit, tag)


@app.function(gpu=GPU_MID, **KW)
def run_mid(model: str, dtype: str = "float32", random_init: bool = False, limit: int = 0, tag: str = "main"):
    return _impl(model, dtype, random_init, limit, tag)


@app.function(gpu=GPU_BIG, **{**KW, "memory": 98304})
def run_big(model: str, dtype: str = "float32", random_init: bool = False, limit: int = 0, tag: str = "main"):
    return _impl(model, dtype, random_init, limit, tag)


FN = {"small": run_small, "mid": run_mid, "big": run_big}
SIZE_OF = {"Qwen/Qwen2.5-0.5B": "small", "Qwen/Qwen2.5-1.5B": "small", "Qwen/Qwen2.5-3B": "small",
           "Qwen/Qwen2.5-7B": "mid", "Qwen/Qwen2.5-14B": "big"}


@app.local_entrypoint()
def main(models: str = "Qwen/Qwen2.5-0.5B", limit: int = 0, tag: str = "main", dtype: str = "float32", random_init: bool = False, size: str = ""):
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    for m in [x for x in models.split(",") if x]:
        fn = FN[size or SIZE_OF[m]]
        r = fn.remote(m, dtype, random_init, limit, tag)
        (out / r["name"]).write_text(r["json"], encoding="utf-8")
        print("saved", r["name"], flush=True)
