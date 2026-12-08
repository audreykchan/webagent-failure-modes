"""Generate prompt labels for an existing embedding selection."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from prompt_pipeline.embed import LABELS_FILENAME, write_jsonl


KINDS = ("attribute", "option", "quantity", "budget", "brand_model", "other")
AMBIGUITY = ("clear", "underspecified", "subjective")
FLAGS = {"alternative", "negation", "numeric_threshold"}
WORD = re.compile(r"\b\w+(?:['’.-]\w+)*\b")
HEURISTIC_VERSION = "heuristic-v2"
RULES = (
    (r"\b(?:under|below|less than|at most|no more than|up to)\s*(?:\$\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*dollars?\b)",
     "budget", "clear", "", ("numeric_threshold",)),
    (r"\b(?:kosher|halal|organic|fair trade)[- ]certified\b",
     "attribute", "clear", "", ()),
    (r"\bpattern\s+name\s*:\s*(?P<evidence>[\w-]+(?:\s+(?!(?:and|or|with|for|under)\b)[\w-]+){0,3})",
     "option", "clear", "", ()),
    (r"\b(?:black|white|navy|blue|teal|green|red|pink|purple|gr[ae]y|brown|beige|yellow)\s+or\s+"
     r"(?:black|white|navy|blue|teal|green|red|pink|purple|gr[ae]y|brown|beige|yellow)\b",
     "option", "clear", "", ("alternative",)),
    (r"\b\d+\s*[- ]?packs?\b", "quantity", "clear", "", ()),
    (r"\b\d+(?:\.\d+)?\s*(?:inches?|in\b|mm|cm|ft|oz|lbs?|gb|tb)\b",
     "option", "clear", "", ()),
    (r"\b(?:black|white|navy|blue|teal|green|red|pink|purple|gray|grey|brown|beige|yellow)\b",
     "option", "clear", "", ()),
    (r"\b(?:apple|samsung|sony|lg|iphone|google pixel|ipad|nike|adidas)\b",
     "brand_model", "clear", "", ()),
    (r"\b(?:without|no)\s+(?:added sugar|sugar|fragrance|bluetooth|wires)\b",
     "attribute", "clear", "", ("negation",)),
    (r"\b(?:noise[- ]cancell?ing|bluetooth|wireless|waterproof|dust[- ]proof|stainless steel|machine washable)\b",
     "attribute", "clear", "", ()),
    (r"\b(?:long[- ]lasting|fast[- ]charging|high[- ]resolution|heavy[- ]duty|affordable)\b",
     "attribute", "underspecified", "The wording gives no measurable threshold.", ()),
    (r"\b(?:natural[- ]looking|easy to \w+|comfortable|stylish|convenient)\b",
     "attribute", "subjective", "Fulfillment depends on the shopper's judgment.", ()),
)


class ProductTypeOverlapError(ValueError):
    """A requirement phrase is also contained in the product type."""


def phrase_pattern(phrase):
    words = phrase.split()
    if not words:
        return None
    return re.compile(r"(?<!\w)" + r"\s+".join(re.escape(word) for word in words) + r"(?!\w)", re.IGNORECASE)


def source_phrase(text, phrase):
    """Recover a verbatim source span when an annotation normalizes whitespace."""
    pattern = phrase_pattern(phrase)
    if pattern is None:
        return None
    match = pattern.search(text)
    return match.group() if match else None


def build_label(row, annotations, version):
    text = row["instruction_text"]
    prompt_id = row["prompt_id"]
    # Verify that this label will join to the exact text used for the embedding.
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if row["text_sha256"] != text_hash:
        raise ValueError(f"Text hash mismatch for {prompt_id}")

    requirements = []
    evidence_seen = set()
    flags = set()
    for evidence, kind, *details in annotations:
        # Short annotations omit ambiguity, rationale, and flags for clear requirements.
        defaults = ["clear", "", []]
        ambiguity, reason, requirement_flags = details + defaults[len(details):]
        original_evidence = evidence
        evidence = source_phrase(text, evidence)
        key = " ".join(evidence.casefold().split()) if evidence is not None else None
        if key is None or key in evidence_seen:
            raise ValueError(f"Invalid or repeated evidence for {prompt_id}: {original_evidence!r}")
        if kind not in KINDS or ambiguity not in AMBIGUITY or set(requirement_flags) - FLAGS:
            raise ValueError(f"Unknown label for {prompt_id}: {evidence!r}")
        if ambiguity != "clear" and not reason:
            raise ValueError(f"Missing ambiguity rationale for {prompt_id}: {evidence!r}")
        evidence_seen.add(key)
        flags.update(requirement_flags)
        requirements.append({
            "evidence": evidence, "type": kind, "ambiguity": ambiguity, "reason": reason,
            "flags": requirement_flags,
        })

    types = Counter(item["type"] for item in requirements)
    ambiguity = Counter(item["ambiguity"] for item in requirements)
    # Keep the raw counts so the bin thresholds can change without relabeling.
    ambiguous_count = ambiguity["underspecified"] + ambiguity["subjective"]
    return {
        "prompt_id": prompt_id,
        "text_sha256": text_hash,
        "instruction_text": text,
        "rubric_version": version,
        "word_count": len(WORD.findall(text)),
        "identification_term_count": len(requirements),
        "requirement_type_counts": {kind: types[kind] for kind in KINDS},
        "ambiguity_counts": {kind: ambiguity[kind] for kind in AMBIGUITY},
        "ambiguity_bin": ("low", "medium", "high")[min(ambiguous_count, 2)],
        "flags": {
            "brand_or_model": bool(types["brand_model"]),
            **{name: name in flags for name in sorted(FLAGS)},
        },
        "requirements": requirements,
    }


def heuristic_annotations(text):
    # Run the specific patterns first so overlaps such as "no Bluetooth" count once.
    matches = []
    seen = set()
    for pattern, kind, ambiguity, reason, flags in RULES:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            # A rule may keep the option value as evidence while matching its field name.
            phrase = match.groupdict().get("evidence", match.group())
            if phrase.casefold() in seen or any(
                match.start() < end and start < match.end() for start, end, _ in matches
            ):
                continue
            matches.append((match.start(), match.end(), [phrase, kind, ambiguity, reason, list(flags)]))
            seen.add(phrase.casefold())
    return [annotation for _, _, annotation in sorted(matches)]


def label_embeddings(rows, annotation_input=None):
    ids = {row["prompt_id"] for row in rows}
    if not rows or len(ids) != len(rows):
        raise ValueError("Expected a nonempty selection with unique prompt IDs")
    manifest = annotation_input
    if isinstance(annotation_input, Path):
        manifest = json.loads(annotation_input.read_text(encoding="utf-8"))
    manifest = manifest or {}
    overrides = manifest.get("annotations", {})
    product_types = manifest.get("product_types", {})
    text_hashes = manifest.get("text_hashes")
    if not overrides.keys() <= ids or not product_types.keys() <= overrides.keys():
        raise ValueError("Annotation file contains IDs outside the embedding selection")
    if text_hashes is not None and text_hashes != {row["prompt_id"]: row["text_sha256"] for row in rows}:
        raise ValueError("Annotation manifest does not match the embedding IDs and text hashes")

    labels = []
    for row in rows:
        prompt_id = row["prompt_id"]
        provided = prompt_id in overrides
        version = manifest["rubric_version"] if provided else HEURISTIC_VERSION
        evidence = overrides[prompt_id] if provided else heuristic_annotations(row["instruction_text"])
        label = build_label(row, evidence, version)
        if provided:
            label["annotation_source"] = manifest.get("annotation_source", "provided")
            if label["annotation_source"] in {"ai", "openai_draft"}:
                label["annotation_source"] = "ai"
                label["review_reason"] = "review_openai_annotations"
            if prompt_id in product_types:
                product_type = product_types[prompt_id]
                if product_type is not None:
                    source_type = source_phrase(row["instruction_text"], product_type)
                    type_key = " ".join(product_type.casefold().split())
                    if source_type is None or any(
                        type_key == " ".join(item["evidence"].casefold().split())
                        for item in label["requirements"]
                    ):
                        raise ValueError(f"Invalid or duplicated product type for {prompt_id}: {product_type!r}")
                    if version in {"ai-v4", "ai-v5"} and any(
                        phrase_pattern(item["evidence"]).search(source_type)
                        for item in label["requirements"]
                    ):
                        raise ProductTypeOverlapError(
                            f"Product type contains a requirement for {prompt_id}: {product_type!r}"
                        )
                    product_type = source_type
                label["product_type"] = product_type
        else:
            label["annotation_source"] = "heuristic"
            label["review_reason"] = (
                "check_heuristic_coverage" if evidence else "no_requirements_matched"
            )
            if not evidence:
                label["ambiguity_bin"] = None
        labels.append(label)
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.embeddings.read_text(encoding="utf-8").splitlines()]
    try:
        labels = label_embeddings(rows, args.annotations)
    except ValueError as error:
        parser.error(str(error))
    output_name = "labels.jsonl" if args.embeddings.name == "embeddings.jsonl" else LABELS_FILENAME
    output = args.embeddings.with_name(output_name)
    if output.resolve() == args.embeddings.resolve():
        parser.error("The embeddings input cannot also be the labels output")
    write_jsonl(output, labels)
    print(f"Wrote {len(labels)} labels to {output}")


if __name__ == "__main__":
    main()


