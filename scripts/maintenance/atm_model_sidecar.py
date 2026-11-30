"""Serve one pinned local model on loopback. No model imports during discovery or --help."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
import os
import threading
from pathlib import Path

WEMM = "tencent/WeMM-Embedding-9B"
RERANKER = "Qwen/Qwen3-VL-Reranker-2B"


def model_fingerprint(weights: Path) -> str:
    from embedding_identity import canonical_sha, file_identity, implementation_sha, runtime_versions

    files = sorted(
        p
        for p in weights.rglob("*")
        if p.is_file()
        and p.suffix
        in {
            ".safetensors",
            ".json",
            ".py",
            ".jinja",
            ".txt",
            ".model",
        }
        and ".cache" not in p.relative_to(weights).parts
    )
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("local safetensors model weights required")
    return canonical_sha(
        {
            "files": {str(p.relative_to(weights)): file_identity(p)["sha256"] for p in files},
            "encoder": implementation_sha(Path(__file__), ["load_wemm"]),
            "runtime": runtime_versions(["torch", "transformers", "qwen-vl-utils", "tokenizers"]),
        }
    )


def load_wemm(weights, device):
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(str(weights), trust_remote_code=True, local_files_only=True)
    processor.tokenizer.padding_side = "right"
    model = AutoModel.from_pretrained(
        str(weights),
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
        device_map={"": device},
        attn_implementation="sdpa",
    ).eval()
    model.config.use_cache = False

    def encode(text="", image=""):
        content = (
            [{"type": "image", "image": image, "min_pixels": 65536, "max_pixels": 262144}]
            if image
            else [{"type": "text", "text": text}]
        )
        messages = [{"role": "user", "content": content}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        images, _, kwargs = process_vision_info(
            messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True
        )
        inputs = processor(text=prompt, images=images, videos=None, return_tensors="pt", **kwargs)
        token = processor.tokenizer.convert_ids_to_tokens(int(inputs.input_ids[0, -1]))
        if token != "<embedding>":
            raise ValueError("WeMM tokenizer did not append the embedding token")
        with torch.inference_mode():
            vector = torch.nn.functional.normalize(
                model.embedding(**inputs.to(device), use_cache=False).float(), dim=-1
            )[0].cpu()
        if tuple(vector.shape) != (4096,) or not torch.isfinite(vector).all():
            raise ValueError("invalid WeMM-9B output")
        return vector.tolist()

    return encode


def load_reranker(weights, device):
    # The original model script selects its own device. Hide CUDA before importing torch for CPU mode.
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    script = weights / "scripts/qwen3_vl_reranker.py"
    spec = importlib.util.spec_from_file_location("atm_local_qwen_reranker", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ranker = module.Qwen3VLReranker(
        str(weights),
        local_files_only=True,
        max_length=32768,
        torch_dtype=torch.float32 if device == "cpu" else torch.bfloat16,
        attn_implementation="sdpa",
    )
    if ranker.model.device.type != device.split(":")[0]:
        raise RuntimeError(f"reranker loaded on unexpected device {ranker.model.device}")

    def rank(query, documents):
        scores = ranker.process({"query": {"text": query}, "documents": [{"text": doc} for doc in documents]})
        if len(scores) != len(documents) or not all(math.isfinite(s) for s in scores):
            raise ValueError("invalid reranker output")
        return sorted(
            ({"index": i, "relevance_score": float(s)} for i, s in enumerate(scores)),
            key=lambda row: (-row["relevance_score"], row["index"]),
        )

    return rank


def create_app(role, weights, device):
    from fastapi import FastAPI, HTTPException

    app = FastAPI()
    lock = threading.Lock()
    identity = {
        "model": str(weights),
        "model_id": WEMM if role == "wemm9b" else RERANKER,
        "device": device,
        "status": "ok",
    }
    if role == "wemm9b":
        # Include dtype/device policy in the namespace; switching precision requires a fresh index.
        digest = hashlib.sha256(f"{model_fingerprint(weights)}:{device.split(':')[0]}".encode()).hexdigest()
        identity.update(dimension=4096, model_fingerprint=digest)
        encode = load_wemm(weights, device)

        @app.post("/embed_text")
        def embed_text(body: dict):
            text = body.get("text")
            if not isinstance(text, str) or not text.strip():
                raise HTTPException(422, "nonempty text required")
            with lock:
                return {**identity, "vector": encode(text=text)}

        @app.post("/embed_image")
        def embed_image(body: dict):
            path = body.get("path")
            if not isinstance(path, str) or not Path(path).is_file():
                raise HTTPException(422, "local image file required")
            with lock:
                return {**identity, "vector": encode(image=path)}

    else:
        rank = load_reranker(weights, device)

        @app.post("/rerank")
        def rerank(body: dict):
            docs, query = body.get("documents"), body.get("query")
            if (
                body.get("model") != RERANKER
                or not isinstance(query, str)
                or not query.strip()
                or not isinstance(docs, list)
                or not docs
                or not all(isinstance(doc, str) and doc.strip() for doc in docs)
            ):
                raise HTTPException(422, "expected Qwen reranker, query and nonempty text documents")
            with lock:
                return {"model": RERANKER, "results": rank(query, docs)}

    @app.get("/health")
    def health():
        return identity

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("wemm9b", "reranker"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"))
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import uvicorn

    device = args.device or ("cuda:0" if args.role == "wemm9b" else "cpu")
    port = args.port or (19841 if args.role == "wemm9b" else 19842)
    uvicorn.run(create_app(args.role, args.model.resolve(strict=True), device), host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
