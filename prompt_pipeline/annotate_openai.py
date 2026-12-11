"""Generate AI annotations for an existing set of WebShop embeddings."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from prompt_pipeline.embed import write_jsonl
from prompt_pipeline.label import (
    AMBIGUITY,
    FLAGS,
    KINDS,
    ProductTypeOverlapError,
    build_label,
    label_embeddings,
    phrase_pattern,
)


DEFAULT_MODEL = "gpt-4.1-mini-2025-04-14"
RUBRIC = Path(__file__).with_name("annotation_rubric.txt")
RUBRIC_VERSION = "ai-v5"
AI_ANNOTATIONS = "ai_annotations.json"
AI_LABELS = "ai_labels.jsonl"
BATCH_SIZE = 10
ENUM_BUDGET = 900
MAX_SPANS = 240
SPAN_TOKEN = re.compile(r"\$?\w+(?:[.'’-]\w+)*")
STRING = {"type": "string"}


def object_schema(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


REQUIREMENT_SCHEMA = object_schema({
    "type": {"type": "string", "enum": list(KINDS)},
    "ambiguity": {"type": "string", "enum": list(AMBIGUITY)},
    "reason": STRING,
    "flags": {"type": "array", "items": {"type": "string", "enum": sorted(FLAGS)}},
})


def source_spans(text):
    tokens = list(SPAN_TOKEN.finditer(text))
    choices = {}
    # Start with the shortest phrases so longer prompts retain common short labels.
    for width in range(1, len(tokens) + 1):
        for start in range(len(tokens) - width + 1):
            span = text[tokens[start].start():tokens[start + width - 1].end()]
            choices[span] = None
            if len(choices) == MAX_SPANS:
                return list(choices)
    return list(choices)


def annotation_schema(spans):
    return object_schema({
        "product_type": {"type": ["string", "null"], "enum": [*spans, None]},
        "requirements": {"type": "array", "items": object_schema({
            "evidence": {"type": "string", "enum": spans},
            **REQUIREMENT_SCHEMA["properties"],
        })},
    })


def annotation_batches(rows, spans_by_id):
    # Both product_type and evidence enumerate spans. Allow room for shared labels.
    batch = []
    enum_count = 0
    for row in rows:
        row_count = 2 * len(spans_by_id[row["prompt_id"]]) + 1 + len(KINDS) + len(AMBIGUITY) + len(FLAGS)
        if batch and (enum_count + row_count > ENUM_BUDGET or len(batch) == BATCH_SIZE):
            yield batch
            batch = []
            enum_count = 0
        batch.append(row)
        enum_count += row_count
    if batch:
        yield batch


def unique_object(pairs):
    # The default JSON decoder silently keeps the last value for duplicate keys.
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("OpenAI returned duplicate JSON keys")
    return result


def _sanitize_for_strict_schema(text, spans):
    """Map literal `"` to `″` for OpenAI strict JSON schema enums, returning a lossless reverse map."""
    if '"' not in text and not any('"' in s for s in spans):
        return text, spans, {}
    placeholder = "\u2033" if "\u2033" not in text else "\u201d"
    api_text = text.replace('"', placeholder)
    api_spans = []
    reverse = {}
    for orig in spans:
        mapped = orig.replace('"', placeholder)
        if mapped not in reverse:
            api_spans.append(mapped)
            reverse[mapped] = orig
    return api_text, api_spans, reverse


def request_annotations(client, batch, model, rubric, spans_by_id):
    prompts = []
    expected_ids = {}
    reverse_by_id = {}
    for row in batch:
        pid = row["prompt_id"]
        api_text, api_spans, reverse_map = _sanitize_for_strict_schema(
            row["instruction_text"], spans_by_id[pid]
        )
        prompts.append({"prompt_id": pid, "instruction_text": api_text})
        # Make each input ID a required property rather than a model-generated string.
        expected_ids[pid] = annotation_schema(api_spans)
        if reverse_map:
            reverse_by_id[pid] = reverse_map
    schema = object_schema({"annotations": object_schema(expected_ids)})
    response = client.responses.create(
        model=model,
        instructions=rubric,
        input=json.dumps(prompts, ensure_ascii=False),
        text={"format": {
            "type": "json_schema",
            "name": "webshop_annotations",
            "strict": True,
            "schema": schema,
        }},
        max_output_tokens=5000,
        store=False,
    )
    if response.status != "completed" or not response.output_text:
        raise ValueError(f"OpenAI returned no complete annotations for the batch starting at {batch[0]['prompt_id']}")

    by_id = json.loads(response.output_text, object_pairs_hook=unique_object)["annotations"]
    if not isinstance(by_id, dict) or by_id.keys() != expected_ids.keys():
        raise ValueError(
            f"OpenAI returned missing or unexpected IDs for batch starting at {batch[0]['prompt_id']}"
        )
    # Restore exact original source spans (including literal `"`) before strict validation.
    for pid, rev in reverse_by_id.items():
        item = by_id[pid]
        if item["product_type"] in rev:
            item["product_type"] = rev[item["product_type"]]
        for req in item["requirements"]:
            if req["evidence"] in rev:
                req["evidence"] = rev[req["evidence"]]
    return by_id, {"id": response.id, "model": response.model}


def validate_annotation(row, item, spans):
    prompt_id = row["prompt_id"]
    if item["product_type"] is not None and item["product_type"] not in spans:
        raise ValueError(f"Invalid product type for {prompt_id}: {item['product_type']!r}")
    if any(req["evidence"] not in spans for req in item["requirements"]):
        raise ValueError(f"Requirement evidence falls outside the allowed source spans for {prompt_id}")
    evidence = [
        [req["evidence"], req["type"], req["ambiguity"], req["reason"], req["flags"]]
        for req in item["requirements"]
    ]
    manifest = {
        "rubric_version": RUBRIC_VERSION,
        "annotation_source": "ai",
        "annotations": {prompt_id: evidence},
        "product_types": {prompt_id: item["product_type"]},
    }
    try:
        label, = label_embeddings([row], manifest)
    except ProductTypeOverlapError:
        # Remove only requirement spans from the selected product phrase.
        # An unambiguous repair must leave one contiguous, allowed source span.
        fragments = [item["product_type"]]
        for requirement in item["requirements"]:
            pattern = phrase_pattern(requirement["evidence"])
            fragments = [part for fragment in fragments for part in pattern.split(fragment)]
        remaining = [fragment.strip() for fragment in fragments if fragment.strip()]
        if len(remaining) != 1 or remaining[0] not in spans:
            raise
        manifest["product_types"][prompt_id] = remaining[0]
        label, = label_embeddings([row], manifest)
    return label


def generate_annotations(client, rows, model, *, progress=False):
    text_hashes = {row["prompt_id"]: row["text_sha256"] for row in rows}
    if not rows or len(text_hashes) != len(rows):
        raise ValueError("Expected a nonempty set of prompts with unique IDs")
    spans_by_id = {}
    for row in rows:
        build_label(row, [], RUBRIC_VERSION)
        prompt_id = row["prompt_id"]
        spans_by_id[prompt_id] = source_spans(row["instruction_text"])
        if not spans_by_id[prompt_id]:
            raise ValueError(f"No extractable source spans for {prompt_id}")

    rubric_bytes = RUBRIC.read_bytes()
    rubric = rubric_bytes.decode("utf-8")
    annotations = {}
    product_types = {}
    labels = []
    responses = []
    if progress:
        print(f"Requesting AI labels for {len(rows)} prompts with {model}...", file=sys.stderr, flush=True)
    for batch in annotation_batches(rows, spans_by_id):
        by_id, response_info = request_annotations(client, batch, model, rubric, spans_by_id)
        responses.append(response_info)
        for row in batch:
            prompt_id = row["prompt_id"]
            item = by_id[prompt_id]
            try:
                label = validate_annotation(row, item, spans_by_id[prompt_id])
            except ValueError:
                if progress:
                    print(f"Retrying {prompt_id} after strict validation failed.", file=sys.stderr, flush=True)
                correction = (
                    "\nThe previous response failed validation. Re-annotate the supplied prompt. "
                    "Select the product type and all evidence from the exact spans in the schema. "
                    "Do not paraphrase, add words, or include a requirement inside the product type. "
                    "Give a reason for every underspecified or subjective requirement."
                )
                corrected, retry_info = request_annotations(client, [row], model, rubric + correction, spans_by_id)
                responses.append(retry_info)
                try:
                    replacement = corrected[prompt_id]
                    if item["product_type"] is not None and replacement["product_type"] is None:
                        raise ValueError("Correction omitted the previously supplied product type")
                    label = validate_annotation(row, replacement, spans_by_id[prompt_id])
                except ValueError as retry_error:
                    raise ValueError(f"Strict validation failed for {prompt_id} after one retry: {retry_error}") from retry_error
            labels.append(label)
            # Store only the validated spans, including the exact source whitespace.
            product_types[prompt_id] = label["product_type"]
            annotations[prompt_id] = [
                [req["evidence"], req["type"], req["ambiguity"], req["reason"], req["flags"]]
                for req in label["requirements"]
            ]
        if progress:
            print(f"Received AI labels for {len(annotations)}/{len(rows)} prompts.", file=sys.stderr, flush=True)

    manifest = {
        "rubric_version": RUBRIC_VERSION,
        "rubric_sha256": hashlib.sha256(rubric_bytes).hexdigest(),
        "annotation_source": "ai",
        "requested_model": model,
        "responses": responses,
        "text_hashes": text_hashes,
        "product_types": product_types,
        "annotations": annotations,
    }
    return manifest, labels


def annotate(rows, model):
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise ValueError("Set OPENAI_API_KEY in this PowerShell session before running OpenAI labeling")
    try:
        from openai import APIError, OpenAI
    except ImportError as error:
        raise ValueError("Install the pipeline requirements to enable OpenAI labeling") from error
    try:
        with OpenAI(base_url="https://api.openai.com/v1") as client:
            return generate_annotations(client, rows, model, progress=True)
    except APIError as error:
        status = getattr(error, "status_code", None)
        request_id = getattr(error, "request_id", None)
        raise ValueError(
            f"OpenAI labeling failed ({type(error).__name__}, status {status}, request ID {request_id})"
        ) from error


def write_annotations(path, annotations):
    path.write_text(json.dumps(annotations, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    annotation_path = args.embeddings.with_name(AI_ANNOTATIONS)
    labels_path = args.embeddings.with_name(AI_LABELS)
    try:
        if annotation_path.exists() or labels_path.exists():
            raise ValueError("AI label outputs already exist. Move them aside before generating new AI labels.")
        rows = [json.loads(line) for line in args.embeddings.read_text(encoding="utf-8").splitlines()]
        annotations, labels = annotate(rows, args.model)
        write_annotations(annotation_path, annotations)
        write_jsonl(labels_path, labels)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Wrote {len(labels)} AI labels to {labels_path}")


if __name__ == "__main__":
    main()
