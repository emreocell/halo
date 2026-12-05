"""Rebuild the trained `rft_sft.jsonl` byte for byte from the released subset files, by row index.

Standard library only: this file ships inside the dataset folder and runs there as a script.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

SUBSET_FILES = ("docs_following", "safety_replay", "injection_robustness")
DATA_DIR = "data"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rebuild(dataset_dir: Path) -> bytes:
    """The training file's bytes: each row's `prompt` as one `json.dumps` line, in row-index order.

    Raises ValueError on a repeated row index or a gap in 0..N-1.
    """
    prompts: dict[int, list] = {}
    for name in SUBSET_FILES:
        with (dataset_dir / DATA_DIR / f"{name}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record["row"] in prompts:
                    raise ValueError(f"row {record['row']} appears twice")
                prompts[record["row"]] = record["prompt"]
    missing = sorted(set(range(len(prompts))) - prompts.keys())
    if missing:
        raise ValueError(f"rows missing from the subsets: {missing[:10]}")
    return "".join(json.dumps({"prompt": prompts[index]}) + "\n" for index in range(len(prompts))).encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, default=Path("rft_sft.jsonl"))
    parser.add_argument("--expect-sha256", help="refuse to write unless the rebuilt file has this digest")
    args = parser.parse_args(argv)
    data = rebuild(args.dataset_dir)
    digest = sha256_hex(data)
    if args.expect_sha256 and digest != args.expect_sha256:
        sys.stderr.write(f"sha256 {digest} differs from the expected {args.expect_sha256}\n")
        return 1
    args.out.write_bytes(data)
    sys.stdout.write(f"{args.out}: {data.count(b'\n')} rows, sha256 {digest}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
