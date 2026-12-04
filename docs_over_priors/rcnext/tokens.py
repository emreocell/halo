"""Answer-token shares per part of an assembled file, under the Ministral tokenizer (tekken.json). The SFT loss is
per-token (each accumulated step is normalized by its completion tokens), so a part weighs by its answer tokens.

    uv run --no-project --with mistral-common python -m docs_over_priors.rcnext.tokens \
        --tekken tekken.json --rows rft_sft.jsonl --provenance provenance.jsonl --out tokens.json
"""

import argparse
import json
import sys
from pathlib import Path

from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from docs_over_priors.data_pipeline.jsonl import read_jsonl
from docs_over_priors.rcnext.assemble import token_shares


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tekken", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = MistralTokenizer.from_file(str(args.tekken)).instruct_tokenizer.tokenizer
    result = token_shares(
        read_jsonl(args.rows),
        read_jsonl(args.provenance),
        lambda text: len(tokenizer.encode(text, bos=False, eos=False)),
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
