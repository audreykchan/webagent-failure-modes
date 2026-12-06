"""Generate matched embeddings and labels from a single prompt selection."""

import argparse
from pathlib import Path

from prompt_pipeline.annotate_openai import DEFAULT_MODEL, AI_ANNOTATIONS, annotate, write_annotations
from prompt_pipeline.embed import (
    LABELS_FILENAME,
    add_selection_arguments,
    prepare_embeddings,
    read_selection,
    resolve_output_dir,
    write_embeddings,
    write_jsonl,
)
from prompt_pipeline.label import label_embeddings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection_arguments(parser)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--annotations", type=Path)
    source.add_argument("--openai", action="store_true", help="Generate AI labels with the OpenAI API")
    parser.add_argument("--llm-model", default=DEFAULT_MODEL, help="OpenAI model used with --openai")
    args = parser.parse_args()
    try:
        records, metadata = read_selection(args)
        output_dir = resolve_output_dir(args, len(records), metadata)
        if output_dir.exists():
            raise FileExistsError(f"Choose a new output directory: {output_dir}")
        print(f"Generating embeddings for {len(records)} prompts...", flush=True)
        embeddings, manifest = prepare_embeddings(records, metadata, args.model_dir)
        if args.openai:
            annotations, labels = annotate(embeddings, args.llm_model)
            manifest["labeling_model"] = args.llm_model
        else:
            print(f"Generating local labels for {len(embeddings)} prompts...", flush=True)
            labels = label_embeddings(embeddings, args.annotations)
        write_embeddings(output_dir, embeddings, manifest)
        if args.openai:
            write_annotations(output_dir / AI_ANNOTATIONS, annotations)
        write_jsonl(output_dir / LABELS_FILENAME, labels)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Wrote {len(embeddings)} embeddings and {len(labels)} matching labels to {output_dir}")


if __name__ == "__main__":
    main()
