"""Hosted-model answers on the frozen fresh prompts, shaped as the samples file `score` reads."""

from docs_over_priors.harness.extraction import extract_code_block


def hosted_samples(ids: list[str], generated: list[dict]) -> tuple[list[dict], dict]:
    """One completion per frozen id, in frozen order, and counts of its empty, code-less and truncated answers.

    Raises ValueError unless `generated` holds exactly one fresh answer for each of `ids`.
    """
    found = {}
    for row in generated:
        if row.get("benchmark") != "fresh" or row["id"] in found:
            raise ValueError(f"generated row {row.get('id')!r} is not a single fresh answer")
        found[row["id"]] = row
    missing, extra = [key for key in ids if key not in found], found.keys() - set(ids)
    if missing or extra:
        raise ValueError(f"{len(missing)} frozen ids missing and {len(extra)} unknown ids in the generated answers")
    rows = [found[key] for key in ids]
    stats = {
        "answers": len(rows),
        "empty": sum(row["empty"] for row in rows),
        "no_code_block": sum(extract_code_block(row["text"]) is None for row in rows),
        "truncated": sum(row["truncated"] for row in rows),
    }
    return [{"id": row["id"], "completions": [row["text"]]} for row in rows], stats
