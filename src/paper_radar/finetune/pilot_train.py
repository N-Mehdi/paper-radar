"""Training worker of the phase 7b pilot and of the last run (7d): one process per GPU,
started by torchrun.

It reads train.json and validation.json written by paper_radar.finetune.pilot.prepare (or
prepare_final: hard negative columns, no validation C) and
fine-tunes bge-base with SentenceTransformerTrainer and CachedMultipleNegativesRankingLoss
(embeddings gathered over the processes, so every query sees the 512 positives of the step).
Evaluation runs in a callback, before training and at the steps of
pilot.evaluation_steps: each process encodes half of the texts with the shared encoder
(CLS, L2 norm, fp16 autocast on CUDA), the vectors are gathered and the first process ranks
and scores. After each evaluation a trainer checkpoint is saved and the previous one is
deleted, and the best model so far is written to best/.

Outputs in --output-dir: history.json (one entry per evaluation), base_scores.json and
best_scores.json (per-query scores of step 0 and of the retained step), best/ (the retained
model, Sentence Transformers format, loadable by the shared encoder), checkpoints/ (the last
trainer checkpoint, to resume) and run_state.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from paper_radar.embed import encoder
from paper_radar.embedding_model import MODEL_ID, MODEL_REVISION
from paper_radar.finetune import pilot

HISTORY = "history.json"
BASE_SCORES = "base_scores.json"
BEST_SCORES = "best_scores.json"
BEST_DIR = "best"
BEST_STAGING = "best.next"
BEST_MARKER = "selected.json"
CHECKPOINTS = "checkpoints"
RUN_STATE = "run_state.json"
# Every step: the evaluation at a step sees the losses of the steps before it.
LOGGING_STEPS = 1


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pilot fine-tuning worker.")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=MODEL_REVISION, help="'none' for a local model")
    parser.add_argument("--epochs", type=int, default=pilot.EPOCHS)
    parser.add_argument("--per-device-batch", type=int, default=pilot.PER_DEVICE_BATCH)
    parser.add_argument("--mini-batch", type=int, default=pilot.MINI_BATCH)
    parser.add_argument("--document-tokens", type=int, default=pilot.DOCUMENT_MAX_TOKENS)
    parser.add_argument("--eval-document-tokens", type=int, default=pilot.EVAL_DOCUMENT_MAX_TOKENS)
    parser.add_argument("--evals-per-epoch", type=int, default=pilot.EVALS_PER_EPOCH)
    parser.add_argument("--deadline", type=float, default=math.inf, help="epoch seconds")
    parser.add_argument("--stop-after-evals", type=int, default=None, help="tests of resuming")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args(argv)


def rank_and_world() -> tuple[int, int]:
    return int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))


def build_model(name: str, revision: str | None, document_tokens: int) -> Any:
    """bge as Transformer, CLS pooling and L2 norm, built explicitly: a cache without the
    Sentence Transformers files would otherwise give mean pooling."""
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Normalize, Pooling, Transformer

    kwargs = {} if revision is None else {"revision": revision}
    transformer = Transformer(
        name,
        max_seq_length=document_tokens,
        model_kwargs=kwargs,
        processor_kwargs=kwargs,
        config_kwargs=kwargs,
    )
    size = transformer.auto_model.config.hidden_size
    model = SentenceTransformer(
        modules=[transformer, Pooling(size, pooling_mode="cls"), Normalize()]
    )
    # The BERT pooler is not used by CLS pooling: frozen, so DDP needs no unused-parameter search.
    for parameter_name, parameter in model.named_parameters():
        if ".pooler." in parameter_name:
            parameter.requires_grad_(False)
    return model


def encode_shared(model: Any, texts: list[str], max_length: int, rank: int, world: int) -> Any:
    """Unit vectors of all texts on every process; each process encodes one contiguous part."""
    import numpy as np
    import torch
    import torch.distributed as dist

    device = model.device
    network = model[0].auto_model
    size = math.ceil(len(texts) / world)
    mine = texts[rank * size : (rank + 1) * size]
    dimension = network.config.hidden_size
    autocast = (
        torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
    )
    if mine:
        with autocast:
            vectors = encoder.encode(network, model.tokenizer, mine, max_length, str(device))
    else:
        vectors = np.empty((0, dimension), dtype=np.float32)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    local = torch.from_numpy(vectors).to(device=device, dtype=dtype)
    if world == 1:
        return local
    padded = torch.zeros((size, dimension), dtype=dtype, device=device)
    padded[: local.shape[0]] = local
    gathered = []
    for _ in range(world):
        gathered.append(torch.empty_like(padded))
    dist.all_gather(gathered, padded)
    return torch.cat(gathered)[: len(texts)]


def evaluate(
    model: Any, data: dict[str, Any], args: argparse.Namespace, rank: int, world: int
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """(summary, per-query scores) on the first process, None on the others."""
    was_training = model.training
    model.eval()
    queries = []
    offsets = {}
    for name in data["sets"]:
        offsets[name] = (len(queries), len(queries) + len(data["sets"][name]["queries"]))
        queries.extend(data["sets"][name]["queries"])
    doc_vectors = encode_shared(model, data["doc_texts"], args.eval_document_tokens, rank, world)
    query_vectors = encode_shared(model, queries, pilot.EVAL_QUERY_MAX_TOKENS, rank, world)
    if was_training:
        model.train()
    if rank != 0:
        return None
    per_query = {}
    scores = {}
    for name in data["sets"]:
        item = data["sets"][name]
        start, end = offsets[name]
        ranked = pilot.exact_top(
            query_vectors[start:end], doc_vectors, item["ranges"], item["exclude"]
        )
        found = pilot.set_scores(ranked, data["doc_ids"], item["gold"])
        scores[name] = found
        per_query[name] = {"ids": item["ids"], **found}
    return pilot.summarize(scores), per_query


def max_allocated_mib(world: int) -> list[int]:
    import torch
    import torch.distributed as dist

    value = 0
    if torch.cuda.is_available():
        value = round(torch.cuda.max_memory_allocated() / 2**20)
    if world == 1:
        return [value]
    values: list[Any] = [None] * world
    dist.all_gather_object(values, value)
    return values


def broadcast(value: Any, world: int) -> Any:
    import torch.distributed as dist

    if world == 1:
        return value
    holder = [value]
    dist.broadcast_object_list(holder, src=0)
    return holder[0]


def latest_checkpoint(directory: Path) -> Path | None:
    found = None
    best = -1
    if not directory.exists():
        return None
    for child in directory.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-"):
            step = checkpoint_step(child)
            if step > best:
                best = step
                found = child
    return found


def checkpoint_step(path: Path) -> int:
    return int(path.name.split("-")[1])


def recent_loss(log_history: list[dict[str, Any]], after_step: int) -> float | None:
    """Mean training loss of the steps from after_step on. A step logs its loss after its
    callbacks, so an evaluation counts the losses of the previous evaluation step to the step
    before its own: each step is counted once."""
    values = []
    for entry in log_history:
        if "loss" in entry and entry.get("step", 0) >= after_step:
            values.append(entry["loss"])
    if not values:
        return None
    return round(sum(values) / len(values), 5)


def make_callback(
    data: dict[str, Any],
    args: argparse.Namespace,
    rank: int,
    world: int,
    steps: list[int],
    total: int,
    history: dict[int, dict[str, Any]],
) -> Any:
    from transformers import TrainerCallback

    output_dir = args.output_dir

    class PilotCallback(TrainerCallback):
        def __init__(self) -> None:
            self.evaluations = 0
            self.segment_started = time.time()
            self.last_segment = 0.0

        def run(self, model: Any, state: Any) -> None:
            started = time.time()
            result = evaluate(model, data, args, rank, world)
            memory = max_allocated_mib(world)
            self.evaluations += 1
            if rank != 0:
                return
            summary, per_query = result
            step = state.global_step
            record = {
                "step": step,
                "epoch": round(state.epoch or 0.0, 4),
                "score": pilot.checkpoint_score(summary),
                "eval_seconds": round(time.time() - started, 1),
                "loss": recent_loss(state.log_history, steps_before(steps, step)),
                "max_allocated_mib": memory,
            }
            for name in summary:
                record[name] = summary[name]
            history[step] = record
            entries = sorted(history.values(), key=lambda item: item["step"])
            pilot.write_json(output_dir / HISTORY, entries)
            print(json.dumps(record), flush=True)
            if step == 0:
                pilot.write_json(output_dir / BASE_SCORES, {"step": 0, **per_query})
                return
            best = pilot.best_entry(entries)
            if best is not None and best["step"] == step:
                save_best(model, output_dir, step, record["score"])
                pilot.write_json(output_dir / BEST_SCORES, {"step": step, **per_query})

        def on_train_begin(self, train_args, state, control, model=None, **kwargs):
            if state.max_steps != total:
                raise RuntimeError(f"trainer plans {state.max_steps} steps, expected {total}")
            if state.global_step == 0 and 0 not in history:
                self.run(model, state)
            self.segment_started = time.time()
            return control

        def on_step_end(self, train_args, state, control, model=None, **kwargs):
            if state.global_step not in steps:
                return control
            self.run(model, state)
            control.should_save = True
            now = time.time()
            self.last_segment = now - self.segment_started
            self.segment_started = now
            stop = False
            if state.global_step < steps[-1]:
                early = args.stop_after_evals is not None
                if early and self.evaluations >= args.stop_after_evals:
                    stop = True
                if now + self.last_segment > args.deadline:
                    stop = True
            if broadcast(stop, world):
                control.should_training_stop = True
            return control

        def on_save(self, train_args, state, control, **kwargs):
            if rank == 0:
                keep = f"checkpoint-{state.global_step}"
                for child in sorted((output_dir / CHECKPOINTS).iterdir()):
                    if child.name.startswith("checkpoint-") and child.name != keep:
                        pilot.remove_run_dir(child)
            return control

    return PilotCallback()


def steps_before(steps: list[int], step: int) -> int:
    """The evaluation step preceding step (0 for the first one)."""
    previous = 0
    for value in steps:
        if value < step:
            previous = value
    return previous


def save_best(model: Any, output_dir: Path, step: int, score: float) -> None:
    """Write the model to best.next, then put it in place of best."""
    staging = output_dir / BEST_STAGING
    target = output_dir / BEST_DIR
    pilot.remove_run_dir(staging)
    model.save_pretrained(str(staging), create_model_card=False)
    pilot.write_json(staging / BEST_MARKER, {"step": step, "score": score})
    pilot.remove_run_dir(target)
    os.replace(staging, target)


def load_history(output_dir: Path, up_to: int) -> dict[int, dict[str, Any]]:
    """Evaluations of a previous run up to the resumed step; later ones are done again."""
    history: dict[int, dict[str, Any]] = {}
    path = output_dir / HISTORY
    if path.exists():
        for entry in json.loads(path.read_text(encoding="utf-8")):
            if entry["step"] <= up_to:
                history[entry["step"]] = entry
    return history


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    import datasets
    from sentence_transformers import (
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.base.sampler import BatchSamplers
    from sentence_transformers.sentence_transformer.losses import (
        CachedMultipleNegativesRankingLoss,
    )

    rank, world = rank_and_world()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    staging = args.output_dir / BEST_STAGING
    if rank == 0 and staging.exists() and not (args.output_dir / BEST_DIR).exists():
        os.replace(staging, args.output_dir / BEST_DIR)
    train = json.loads((args.work_dir / "train.json").read_text(encoding="utf-8"))
    data = json.loads((args.work_dir / "validation.json").read_text(encoding="utf-8"))
    per_epoch = pilot.steps_per_epoch(len(train["query"]), args.per_device_batch, world)
    steps = pilot.evaluation_steps(per_epoch, args.epochs, args.evals_per_epoch)
    total = per_epoch * args.epochs
    resume = latest_checkpoint(args.output_dir / CHECKPOINTS)
    history = load_history(args.output_dir, -1 if resume is None else checkpoint_step(resume))

    revision = None if args.revision == "none" else args.revision
    model = build_model(args.model, revision, args.document_tokens)
    dataset = datasets.Dataset.from_dict(pilot.ordered_columns(train))
    loss = CachedMultipleNegativesRankingLoss(
        model,
        scale=1.0 / pilot.TEMPERATURE,
        mini_batch_size=args.mini_batch,
        gather_across_devices=True,
    )
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(args.output_dir / CHECKPOINTS),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_batch,
        learning_rate=pilot.LEARNING_RATE,
        lr_scheduler_type="linear",
        warmup_steps=pilot.warmup_steps(total),
        weight_decay=pilot.WEIGHT_DECAY,
        fp16=not args.cpu,
        use_cpu=args.cpu,
        seed=pilot.SEED,
        data_seed=pilot.SEED,
        dataloader_drop_last=True,
        batch_sampler=BatchSamplers.BATCH_SAMPLER,
        eval_strategy="no",
        save_strategy="no",
        logging_steps=LOGGING_STEPS,
        report_to="none",
        disable_tqdm=True,
        ddp_find_unused_parameters=False,
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        loss=loss,
        callbacks=[make_callback(data, args, rank, world, steps, total, history)],
    )
    started = time.time()
    trainer.train(resume_from_checkpoint=None if resume is None else str(resume))
    if rank == 0:
        entries = sorted(history.values(), key=lambda item: item["step"])
        best = pilot.best_entry(entries)
        marker = args.output_dir / BEST_DIR / BEST_MARKER
        saved = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else None
        state = {
            "status": "complete" if trainer.state.global_step >= total else "stopped",
            "global_step": trainer.state.global_step,
            "total_steps": total,
            "steps_per_epoch": per_epoch,
            "evaluation_steps": steps,
            "resumed_from": None if resume is None else resume.name,
            "best_step": None if best is None else best["step"],
            "best_saved_step": None if saved is None else saved["step"],
            "train_seconds": round(time.time() - started, 1),
            "world_size": world,
            "settings": {
                "epochs": args.epochs,
                "per_device_batch": args.per_device_batch,
                "global_batch": args.per_device_batch * world,
                "mini_batch": args.mini_batch,
                "temperature": pilot.TEMPERATURE,
                "learning_rate": pilot.LEARNING_RATE,
                "warmup_steps": pilot.warmup_steps(total),
                "weight_decay": pilot.WEIGHT_DECAY,
                "document_tokens": args.document_tokens,
                "eval_document_tokens": args.eval_document_tokens,
                "eval_query_tokens": pilot.EVAL_QUERY_MAX_TOKENS,
                "fp16": not args.cpu,
                "seed": pilot.SEED,
                "negatives_per_query": len(train) - 2,
            },
        }
        pilot.write_json(args.output_dir / RUN_STATE, state)
        print(json.dumps(state), flush=True)


if __name__ == "__main__":
    main()
