"""ONNX export and int8 quantization of the encoder, and encoding with ONNX Runtime (phase 8).

The fine-tuned model (paper_radar.embedding_model, source finetuned) is exported to ONNX in
float32 with dynamic batch and sequence axes; the graph returns the last hidden state. It is
then prepared (shape inference and graph optimization, as ONNX Runtime advises before
quantization) and quantized with dynamic int8 quantization of ONNX Runtime (weights int8 per
channel, activations quantized at run time). CLS pooling and L2 normalization are applied
in numpy, as in paper_radar.embed.encoder. Needs the onnx group (and the encode group for
the export).
"""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from paper_radar.embed.shards import batches_by_tokens, file_sha256
from paper_radar.embedding_model import INDEX_MODEL_DIR

FLOAT_FILE = "model_fp32.onnx"
PREPARED_FILE = "model_fp32_prepared.onnx"
INT8_FILE = "model_int8.onnx"
MANIFEST_FILE = "onnx.json"
OPSET = 18
INPUTS = ("input_ids", "attention_mask", "token_type_ids")
OUTPUT = "last_hidden_state"
DEFAULT_DIR = Path("data/onnx")
TOKEN_BUDGET = 8192
MAX_BATCH = 64


def export_float(model_dir: Path, path: Path) -> None:
    """Export the fine-tuned model (sha256 checked) to ONNX in float32."""
    import torch

    from paper_radar.embed import encoder

    tokenizer, model = encoder.load_source("finetuned", "cpu", model_dir)
    sample = tokenizer(
        ["a short text", "a somewhat longer text for the export"],
        padding=True,
        return_tensors="pt",
    )
    arguments = []
    for name in INPUTS:
        arguments.append(sample[name])
    batch = torch.export.Dim("batch")
    sequence = torch.export.Dim("sequence", max=512)
    shapes = {}
    for name in INPUTS:
        shapes[name] = {0: batch, 1: sequence}
    torch.onnx.export(
        model,
        tuple(arguments),
        str(path),
        input_names=list(INPUTS),
        output_names=[OUTPUT],
        opset_version=OPSET,
        dynamic_shapes=shapes,
        dynamo=True,
        external_data=False,
    )


def quantize(float_path: Path, prepared_path: Path, int8_path: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    # Symbolic shape inference does not complete on this graph; ONNX shape inference runs.
    quant_pre_process(str(float_path), str(prepared_path), skip_symbolic_shape=True)
    # Per channel: cosine to torch of 0.989 (median) against 0.966 per tensor, on 200 corpus
    # documents drawn with seed 777, before any measure on A2 or A.
    quantize_dynamic(
        str(prepared_path), str(int8_path), weight_type=QuantType.QInt8, per_channel=True
    )


def session(path: Path, threads: int | None = None) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads is not None:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def load_tokenizer(model_dir: Path) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model_dir))


def encode(
    runner: Any,
    tokenizer: Any,
    texts: list[str],
    max_length: int,
    token_budget: int = TOKEN_BUDGET,
    max_batch: int = MAX_BATCH,
) -> np.ndarray:
    """float32 unit vectors, one row per text in input order. Batches group similar lengths."""
    lengths = []
    for ids in tokenizer(texts, truncation=True, max_length=max_length)["input_ids"]:
        lengths.append(len(ids))
    order = sorted(range(len(texts)), key=lambda position: lengths[position])
    dimension = None
    vectors = None
    for positions in batches_by_tokens(lengths, order, token_budget, max_batch):
        batch_texts = []
        for position in positions:
            batch_texts.append(texts[position])
        batch = tokenizer(
            batch_texts,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="np",
        )
        feed = {}
        for name in INPUTS:
            feed[name] = batch[name].astype(np.int64)
        hidden = runner.run([OUTPUT], feed)[0][:, 0].astype(np.float32)
        hidden /= np.linalg.norm(hidden, axis=1, keepdims=True)
        if vectors is None:
            dimension = hidden.shape[1]
            vectors = np.empty((len(texts), dimension), dtype=np.float32)
        vectors[positions] = hidden
    if vectors is None:
        return np.empty((0, 0), dtype=np.float32)
    return vectors


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export the encoder to ONNX and quantize it.")
    parser.add_argument("--model-dir", type=Path, default=INDEX_MODEL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)
    float_path = args.output / FLOAT_FILE
    prepared_path = args.output / PREPARED_FILE
    int8_path = args.output / INT8_FILE
    export_float(args.model_dir, float_path)
    quantize(float_path, prepared_path, int8_path)
    manifest = {
        "weights_sha256": file_sha256(args.model_dir / "model.safetensors"),
        "opset": OPSET,
        "files": {
            FLOAT_FILE: {
                "sha256": file_sha256(float_path),
                "bytes": float_path.stat().st_size,
            },
            INT8_FILE: {
                "sha256": file_sha256(int8_path),
                "bytes": int8_path.stat().st_size,
            },
        },
        "torch": version("torch"),
        "onnx": version("onnx"),
        "onnxruntime": version("onnxruntime"),
        "onnxscript": version("onnxscript"),
    }
    (args.output / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
