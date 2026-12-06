"""Check selection and labeling without downloading the embedding model."""

from contextlib import redirect_stderr
import hashlib
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from prompt_pipeline.annotate_openai import (
    DEFAULT_MODEL,
    ENUM_BUDGET,
    annotation_batches,
    annotation_schema,
    generate_annotations,
    source_spans,
    validate_annotation,
)
from prompt_pipeline.embed import SOURCE, read_selection, select_prompts
from prompt_pipeline.label import heuristic_annotations, label_embeddings


class PromptPipelineTest(unittest.TestCase):
    def test_explicit_ids_and_custom_text_preserve_file_order(self):
        path = Path("ids.json")
        ids = ["human_goals:522", "human_goals:12"]
        read_bytes = Path.read_bytes
        with patch.object(Path, "read_bytes", autospec=True) as read:
            read.side_effect = lambda file: json.dumps(ids).encode() if file == path else read_bytes(file)
            rows, metadata = read_selection(SimpleNamespace(limit=None, prompt_ids=path, prompts=None))
        self.assertEqual(metadata["selection_mode"], "selected-ids")
        self.assertEqual([row["prompt_id"] for row in rows], ids)
        self.assertEqual(rows[0]["instruction_text"], json.loads(SOURCE.read_bytes())[522])

        prompts = [
            {"prompt_id": "custom:z", "instruction_text": "I need  African art"},
            {"prompt_id": "custom:a", "instruction_text": "Find African art"},
        ]
        args = SimpleNamespace(limit=None, prompt_ids=None, prompts=Path("custom.json"))
        with patch.object(Path, "read_bytes", return_value=json.dumps(prompts).encode()):
            rows, metadata = read_selection(args)
        self.assertEqual(metadata["selection_mode"], "custom-prompts")
        labels = label_embeddings(rows)
        self.assertEqual([label["instruction_text"] for label in labels], [p["instruction_text"] for p in prompts])
        self.assertEqual([label["prompt_id"] for label in labels], ["custom:z", "custom:a"])
        with patch.object(Path, "read_bytes", return_value=json.dumps([prompts[0]] * 2).encode()):
            with self.assertRaisesRegex(ValueError, "Duplicate prompt ID"):
                read_selection(args)

    def test_bed_type_repair_preserves_all_requirements(self):
        text = json.loads(SOURCE.read_bytes())[522]
        row = {
            "prompt_id": "human_goals:522",
            "instruction_text": text,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
        item = {
            "product_type": "twin sized espresso bed",
            "requirements": [
                {"evidence": phrase, "type": kind, "ambiguity": "clear", "reason": "", "flags": []}
                for phrase, kind in (("twin sized", "option"), ("espresso", "option"), ("solid wood", "attribute"))
            ],
        }
        label = validate_annotation(row, item, source_spans(text))
        self.assertEqual(label["product_type"], "bed")
        self.assertEqual(label["identification_term_count"], 3)

    def test_selection_is_repeatable_and_extends_with_limit(self):
        small, source_hash = select_prompts(5)
        large, large_hash = select_prompts(40)
        self.assertEqual(small, large[:5])
        self.assertEqual(source_hash, large_hash)
        self.assertEqual(len({row["prompt_id"] for row in large}), 40)

    def test_labels_follow_embedding_order(self):
        rows, _ = select_prompts(40)
        labels = label_embeddings(rows)
        fields = ("prompt_id", "text_sha256", "instruction_text")
        self.assertEqual(
            [tuple(row[field] for field in fields) for row in rows],
            [tuple(row[field] for field in fields) for row in labels],
        )

    def test_rules_keep_alternatives_and_negation_together(self):
        evidence = heuristic_annotations("A blue or red option, no Bluetooth, under $30")
        self.assertEqual(
            [(item[0], item[4]) for item in evidence],
            [
                ("blue or red", ["alternative"]),
                ("no Bluetooth", ["negation"]),
                ("under $30", ["numeric_threshold"]),
            ],
        )

    def test_certification_and_named_pattern(self):
        text = "i am looking for kosher certified irish fortune cookies with pattern name :halloween"
        evidence = heuristic_annotations(text)
        self.assertEqual(
            [item[:2] for item in evidence],
            [["kosher certified", "attribute"], ["halloween", "option"]],
        )

    def test_unmatched_heuristic_has_no_ambiguity_bin(self):
        text = "I would like some fortune cookies"
        row = {
            "prompt_id": "test:unmatched",
            "instruction_text": text,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
        label, = label_embeddings([row])
        self.assertEqual(label["review_reason"], "no_requirements_matched")
        self.assertIsNone(label["ambiguity_bin"])

    def test_saved_ai_labels_reproduces_comparison(self):
        pilot = Path(__file__).resolve().parent
        rows = [json.loads(line) for line in (pilot / "ai_label_comparison.jsonl").read_text().splitlines()]
        actual = label_embeddings(rows, pilot / "ai_annotations.json")
        self.assertEqual(
            [label["requirements"] for label in actual],
            [row["ai_requirements"] for row in rows],
        )

    def test_ai_labels_keeps_product_type_out_of_the_count(self):
        rows, _ = select_prompts(11)
        for row in rows:
            text = "red fortune cookies"
            row.update(
                instruction_text=text,
                text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                embedding=[0.0],
            )
        client = Mock()

        def respond(**request):
            inputs = json.loads(request["input"])
            self.assertTrue(all(set(row) == {"prompt_id", "instruction_text"} for row in inputs))
            self.assertFalse(request["store"])
            self.assertTrue(request["text"]["format"]["strict"])
            schema = request["text"]["format"]["schema"]["properties"]["annotations"]
            self.assertFalse(schema["additionalProperties"])
            self.assertEqual(schema["required"], [row["prompt_id"] for row in inputs])
            items = {row["prompt_id"]: {
                "product_type": "fortune cookies",
                "requirements": [{"evidence": "red", "type": "option", "ambiguity": "clear",
                                  "reason": "", "flags": []}],
            } for row in reversed(inputs)}
            return SimpleNamespace(status="completed", id="resp_test", model=DEFAULT_MODEL,
                                   output_text=json.dumps({"annotations": items}))

        client.responses.create.side_effect = respond
        progress = StringIO()
        with redirect_stderr(progress):
            annotations, labels = generate_annotations(client, rows, DEFAULT_MODEL, progress=True)
        self.assertEqual(client.responses.create.call_count, 2)
        self.assertIn("Received AI labels for 10/11 prompts", progress.getvalue())
        self.assertIn("Received AI labels for 11/11 prompts", progress.getvalue())
        self.assertEqual([label["prompt_id"] for label in labels], [row["prompt_id"] for row in rows])
        self.assertTrue(all(label["product_type"] == "fortune cookies" for label in labels))
        self.assertTrue(all(label["identification_term_count"] == 1 for label in labels))
        self.assertTrue(all(label["annotation_source"] == "ai" for label in labels))
        self.assertEqual(label_embeddings(rows, annotations), labels)

    def test_ai_labels_rejects_wrong_ids(self):
        rows, _ = select_prompts(1)
        client = Mock()
        client.responses.create.return_value = SimpleNamespace(
            status="completed", output_text='{"annotations":{"wrong-id":{}}}'
        )
        with self.assertRaisesRegex(ValueError, "unexpected IDs"):
            generate_annotations(client, rows, DEFAULT_MODEL)

    def test_ai_label_spacing_uses_verbatim_source_spans(self):
        text = "i looking hair styling  fine mist sprayers  refillable bottles color :pink"
        prompt_id = "human_goals:4788"
        rows = [{
            "prompt_id": prompt_id,
            "instruction_text": text,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }]
        manifest = {
            "rubric_version": "ai-v2",
            "annotation_source": "ai",
            "annotations": {prompt_id: [["hair styling fine mist", "attribute"]]},
            "product_types": {prompt_id: "fine mist sprayers refillable bottles"},
        }
        label, = label_embeddings(rows, manifest)
        self.assertEqual(label["product_type"], "fine mist sprayers  refillable bottles")
        self.assertEqual(label["requirements"][0]["evidence"], "hair styling  fine mist")

    def test_ai_labels_rejects_duplicate_ids(self):
        rows, _ = select_prompts(1)
        client = Mock()
        prompt_id = json.dumps(rows[0]["prompt_id"])
        client.responses.create.return_value = SimpleNamespace(
            status="completed", output_text='{"annotations":{' + f'{prompt_id}:{{}},{prompt_id}:{{}}' + '}}'
        )
        with self.assertRaisesRegex(ValueError, "duplicate JSON keys"):
            generate_annotations(client, rows, DEFAULT_MODEL)

    def test_ai_labels_retry_only_the_row_with_a_paraphrased_product_type(self):
        texts = [
            "im looking for decor room for living room its full of wood finish and want to buy it",
            "I want fortune cookies",
        ]
        rows = [
            {
                "prompt_id": str(index),
                "instruction_text": text,
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
            for index, text in enumerate(texts)
        ]
        client = Mock()

        def respond(**request):
            prompts = json.loads(request["input"])
            if len(prompts) == 1:
                self.assertEqual(prompts, [{"prompt_id": "0", "instruction_text": texts[0]}])
                self.assertIn("previous response failed validation", request["instructions"])
                types = {"0": "decor"}
            else:
                types = {"0": "decor room items", "1": "fortune cookies"}
            items = {key: {"product_type": value, "requirements": []} for key, value in types.items()}
            return SimpleNamespace(status="completed", id="resp_test", model=DEFAULT_MODEL,
                                   output_text=json.dumps({"annotations": items}))

        client.responses.create.side_effect = respond
        manifest, labels = generate_annotations(client, rows, DEFAULT_MODEL)
        self.assertEqual(client.responses.create.call_count, 2)
        self.assertEqual([label["product_type"] for label in labels], ["decor", "fortune cookies"])
        self.assertEqual(manifest["product_types"], {"0": "decor", "1": "fortune cookies"})

    def test_ai_labels_stop_if_retry_still_paraphrases_product_type(self):
        rows, _ = select_prompts(1)
        prompt_id = rows[0]["prompt_id"]
        client = Mock()
        client.responses.create.return_value = SimpleNamespace(
            status="completed", id="resp_test", model=DEFAULT_MODEL,
            output_text=json.dumps({"annotations": {
                prompt_id: {"product_type": "invented product", "requirements": []}
            }}),
        )
        with self.assertRaisesRegex(ValueError, "after one retry"):
            generate_annotations(client, rows, DEFAULT_MODEL)
        self.assertEqual(client.responses.create.call_count, 2)

    def test_ai_schema_excludes_the_noncontiguous_phrase_from_the_screenshot(self):
        text = "im looking for a fruit snacks that is free from gluten and fat, also made of real fruits"
        schema = annotation_schema(source_spans(text))
        choices = schema["properties"]["requirements"]["items"]["properties"]["evidence"]["enum"]
        self.assertIn("free from gluten and fat", choices)
        self.assertNotIn("free from fat", choices)
        self.assertTrue(all(choice in text for choice in choices))

    def test_cultural_modifiers_count_separately_from_product_type(self):
        for phrase, product_type, modifier in (
            ("Irish fortune cookies", "fortune cookies", "Irish"),
            ("African art", "art", "African"),
        ):
            with self.subTest(phrase=phrase):
                prompt_id = "test:cultural_modifier"
                rows = [{
                    "prompt_id": prompt_id,
                    "instruction_text": phrase,
                    "text_sha256": hashlib.sha256(phrase.encode("utf-8")).hexdigest(),
                }]
                manifest = {
                    "rubric_version": "ai-v4",
                    "annotation_source": "ai",
                    "annotations": {prompt_id: [[modifier, "attribute"]]},
                    "product_types": {prompt_id: product_type},
                }
                label, = label_embeddings(rows, manifest)
                self.assertEqual(label["product_type"], product_type)
                self.assertEqual(label["identification_term_count"], 1)
                manifest["product_types"][prompt_id] = phrase
                with self.assertRaisesRegex(ValueError, "Product type contains a requirement"):
                    label_embeddings(rows, manifest)

    def test_fifty_prompt_selection_fits_schema_enum_budget(self):
        rows, _ = select_prompts(50)
        spans_by_id = {row["prompt_id"]: source_spans(row["instruction_text"]) for row in rows}
        batches = list(annotation_batches(rows, spans_by_id))
        self.assertEqual([row for batch in batches for row in batch], rows)
        for batch in batches:
            total = 0
            for row in batch:
                schema = annotation_schema(spans_by_id[row["prompt_id"]])["properties"]
                total += len(schema["product_type"]["enum"])
                for field in schema["requirements"]["items"]["properties"].values():
                    total += len(field.get("enum", []))
                    total += len(field.get("items", {}).get("enum", []))
            self.assertLessEqual(total, ENUM_BUDGET)
