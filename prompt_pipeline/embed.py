"""Select WebShop prompts and generate local MiniLM embeddings."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re


SOURCE = Path(__file__).resolve().parents[1] / "data" / "human_goals.json"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SEED = 4212
RUNS_DIR = Path(__file__).resolve().parent / "prompt_pipeline_runs"
EMBEDDINGS_FILENAME = "prompt_embeddings.jsonl"
LABELS_FILENAME = "prompt_labels.jsonl"
MANIFEST_FILENAME = "run_manifest.json"


def select_prompts(limit):
    if limit < 1:
        raise ValueError("Limit must be at least 1")
    source = SOURCE.read_bytes()
    instructions = json.loads(source)
    # Shuffle once so a larger limit extends the same seeded selection.
    order = random.Random(SEED).sample(range(len(instructions)), len(instructions))
    records = []
    seen = set()
    for index in order:
        text = instructions[index]
        key = text.strip().casefold()
        if not key or key in seen:
            continue
        seen.add(key)
        records.append({
            "prompt_id": f"human_goals:{index}",
            "source_index": index,
            "instruction_text": text,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        })
        if len(records) == limit:
            return records, hashlib.sha256(source).hexdigest()
    raise ValueError(f"Limit must be between 1 and {len(records)} unique prompts")


def read_selection(args):
    if args.limit is not None:
        records, source_hash = select_prompts(args.limit)
        return records, {
            "selection_mode": "seeded",
            "source": "data/human_goals.json",
            "source_sha256": source_hash,
            "seed": SEED,
        }

    path = args.prompt_ids if args.prompt_ids is not None else args.prompts
    contents = path.read_bytes()
    items = json.loads(contents)
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path} must contain a nonempty JSON array")

    records = []
    seen = set()
    if args.prompt_ids is not None:
        dataset = SOURCE.read_bytes()
        instructions = json.loads(dataset)
        metadata = {
            "selection_mode": "selected-ids",
            "source": "data/human_goals.json",
            "source_sha256": hashlib.sha256(dataset).hexdigest(),
            "selection_file": str(path),
            "selection_file_sha256": hashlib.sha256(contents).hexdigest(),
        }
    else:
        metadata = {
            "selection_mode": "custom-prompts",
            "source": str(path),
            "source_sha256": hashlib.sha256(contents).hexdigest(),
        }
    for position, item in enumerate(items, start=1):
        if args.prompt_ids is not None:
            match = re.fullmatch(r"human_goals:(0|[1-9][0-9]*)", item) if isinstance(item, str) else None
            if match is None or (index := int(match[1])) >= len(instructions):
                raise ValueError(f"Invalid WebShop prompt ID at array entry {position}: {item!r}")
            record = {"prompt_id": item, "source_index": index, "instruction_text": instructions[index]}
        else:
            if not isinstance(item, dict) or not all(
                isinstance(item.get(key), str) and item[key].strip()
                for key in ("prompt_id", "instruction_text")
            ):
                raise ValueError(f"Custom prompt {position} needs nonempty prompt_id and instruction_text strings")
            record = {key: item[key] for key in ("prompt_id", "instruction_text")}
            if record["prompt_id"] != record["prompt_id"].strip():
                raise ValueError(f"Custom prompt ID at entry {position} has surrounding whitespace")
        prompt_id = record["prompt_id"]
        if prompt_id in seen:
            raise ValueError(f"Duplicate prompt ID: {prompt_id}")
        seen.add(prompt_id)
        record["text_sha256"] = hashlib.sha256(record["instruction_text"].encode("utf-8")).hexdigest()
        records.append(record)
    return records, metadata


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, allow_nan=False) + "\n")


def embed(records, model_dir):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    # Run the tokenizer and sentence encoder locally using the downloaded files.
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding()
    session = ort.InferenceSession(
        str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    batches = []
    for start in range(0, len(records), 32):
        encodings = tokenizer.encode_batch(
            [row["instruction_text"] for row in records[start:start + 32]]
        )
        inputs = {
            "input_ids": np.array([item.ids for item in encodings], dtype=np.int64),
            "attention_mask": np.array([item.attention_mask for item in encodings], dtype=np.int64),
            "token_type_ids": np.array([item.type_ids for item in encodings], dtype=np.int64),
        }
        token_vectors = session.run(
            ["last_hidden_state"], {item.name: inputs[item.name] for item in session.get_inputs()}
        )[0]
        mask = inputs["attention_mask"][..., None].astype(np.float32)
        # Average real tokens only and normalize so dot products equal cosine similarity.
        pooled = (token_vectors * mask).sum(axis=1) / mask.sum(axis=1)
        batches.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
    vectors = np.concatenate(batches)
    if vectors.shape != (len(records), 384) or not np.isfinite(vectors).all():
        raise ValueError("Expected one finite 384-dimensional vector per prompt")
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    return vectors


def add_selection_arguments(parser):
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--limit", type=int, help="Number of unique prompts to sample using the fixed seed")
    selection.add_argument("--prompt-ids", type=Path, help="JSON file containing a list of WebShop prompt IDs")
    selection.add_argument("--prompts", type=Path, help="JSON file containing custom prompt records")
    parser.add_argument("--model-dir", type=Path, required=True)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--run-name", help="Optional short description to include in the run folder name")
    destination.add_argument("--output-dir", type=Path, help="Override the default pipeline runs location")


def resolve_output_dir(args, count, metadata):
    if args.output_dir is not None:
        return args.output_dir

    # Use UTC and filesystem-safe names so run folders sort chronologically.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    model_name = MODEL.split("/")[-1]
    selection = f"seed-{metadata['seed']}" if "seed" in metadata else metadata["selection_mode"]
    folder_name = f"{timestamp}_{model_name}_{count}-prompts_{selection}"
    if args.run_name is not None:
        description = re.sub(r"[^a-z0-9]+", "-", args.run_name.lower()).strip("-")
        if not description:
            raise ValueError("Run name must contain a letter or number")
        folder_name += f"_{description[:60].rstrip('-')}"
    return RUNS_DIR / folder_name


def prepare_embeddings(records, metadata, model_dir):
    vectors = embed(records, model_dir)
    manifest = {
        **metadata,
        "count": len(records),
        "model": MODEL,
        "model_revision": REVISION,
        "embedding_dimension": vectors.shape[1],
        "model_files_sha256": {
            name: hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
            for name in ("model.onnx", "tokenizer.json")
        },
    }
    embeddings = [
        {**record, "embedding": vector.tolist()}
        for record, vector in zip(records, vectors, strict=True)
    ]
    return embeddings, manifest


def write_embeddings(output_dir, embeddings, manifest):
    # Each embedding run gets its own directory to avoid mixing old and new labels.
    output_dir.mkdir(parents=True)
    write_jsonl(output_dir / EMBEDDINGS_FILENAME, embeddings)
    (output_dir / MANIFEST_FILENAME).write_text(
        json.dumps({"run_name": output_dir.name, **manifest}, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection_arguments(parser)
    args = parser.parse_args()
    try:
        records, metadata = read_selection(args)
        output_dir = resolve_output_dir(args, len(records), metadata)
        if output_dir.exists():
            raise FileExistsError(f"Choose a new output directory: {output_dir}")
        embeddings, manifest = prepare_embeddings(records, metadata, args.model_dir)
        write_embeddings(output_dir, embeddings, manifest)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Wrote {len(embeddings)} embeddings to {output_dir}")


if __name__ == "__main__":
    main()


