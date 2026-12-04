"""Token ids of sampled completions under the Ministral tokenizer (tekken.json), for the fork-point census.

    uv run --no-project --with mistral-common python -m docs_over_priors.killtests.tokens
        --tekken tekken.json --samples SAMPLES.jsonl --out TOKENS.jsonl

The text is re-encoded without BOS/EOS; a shared text prefix gives a shared token prefix up to the boundary token.
"""

import argparse
import json
import sys
from pathlib import Path

from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tekken", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = MistralTokenizer.from_file(str(args.tekken)).instruct_tokenizer.tokenizer
    rows = (
        {"id": row["id"], "tokens": [tokenizer.encode(text, bos=False, eos=False) for text in row["completions"]]}
        for row in read_jsonl(args.samples)
    )
    write_jsonl(args.out, rows)
    sys.stdout.write(json.dumps({"out": str(args.out)}) + "\n")


if __name__ == "__main__":
    main()
