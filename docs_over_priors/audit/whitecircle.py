"""White Circle audit CLI: set up the audit policies, calibrate one against execution, audit the training rows, and compare
two completion files.

    python -m docs_over_priors.audit.whitecircle setup --environment-id ID --out-dir DIR
    python -m docs_over_priors.audit.whitecircle calibrate --completions base.jsonl --arena arena.jsonl --out-dir DIR
    python -m docs_over_priors.audit.whitecircle audit-data --round-dir R1 --round-dir R2 --prompts P --out-dir DIR
    python -m docs_over_priors.audit.whitecircle paired --a base.jsonl --b tuned.jsonl --arena arena.jsonl --out-dir DIR

The API key is read from WHITECIRCLE_API_KEY and goes only to the SDK client. Requests carry our own prompts and
completions and use the API the way Halo's scorer does: `POST /api/events`, header `whitecircle-version: 2026-06-01`
(set by the SDK release `whitecircle==0.1.0`), region `us`. Every verdict is cached under `--out-dir`, keyed by the
prompt, the completion and the policy text, so a rerun pays only for rows it has not seen.
"""

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from docs_over_priors.audit import analysis
from docs_over_priors.audit.checking import DEFAULT_CONCURRENCY, CompletionChecker, Verdict
from docs_over_priors.audit.policies import CONDITION_NAME, HARDCODED, IGNORES_UPDATE, POLICIES, POLICY_NAMES
from docs_over_priors.audit.sources import (
    ScoredRow,
    balanced_upass_sample,
    cua_scored_rows,
    documented_completions,
    paired_documented,
    training_rows,
)
from docs_over_priors.data_pipeline.jsonl import read_jsonl

API_KEY_VARIABLE = "WHITECIRCLE_API_KEY"
REGION = "us"
ENVIRONMENT_FILE = "environment.json"
CACHE_FILE = "verdict_cache.jsonl"
LEDGER_FILE = "cost_ledger.jsonl"
BUDGET_USD = 60.0
PROBE_ROWS = 100
USAGE_POLL_SECONDS = 10
USAGE_POLL_ATTEMPTS = 12
REQUEST_TIMEOUT_SECONDS = 60
MICROS = 1_000_000
TOP_FLAGS = 10


class CostUnavailable(RuntimeError):
    """The account usage did not move after requests were sent, so spend cannot be bounded."""


def policy_hash() -> str:
    text = json.dumps([[p.name, p.flagged_content, p.allowed_content] for p in POLICIES])
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def content_key(row: ScoredRow) -> str:
    return hashlib.sha256(json.dumps([row.prompt, row.completion]).encode()).hexdigest()[:20]


def import_sdk() -> Any:
    import whitecircle  # noqa: PLC0415 - optional dependency, run through `uvx --with whitecircle==0.1.0`

    return whitecircle


def api_key() -> str:
    key = os.environ.get(API_KEY_VARIABLE, "")
    if not key.strip():
        raise SystemExit(f"set {API_KEY_VARIABLE} (run through the key wrapper)")
    return key


def _rule_texts(rules: Sequence[Any]) -> list[tuple[str, str]]:
    return sorted(
        (kind, text)
        for rule in rules
        for kind in ("flagged_content", "allowed_content")
        if (text := getattr(rule, kind))
    )


def sync_policies(client: Any, rule_factory: Any, environment_id: str) -> dict[str, str]:
    """Create or update the two audit policies and the condition that selects them for the environment; returns
    policy name -> id. Only these policies and the `docs-over-priors-audit` condition are read or written."""
    existing = {policy.name: policy for policy in client.policies.list()}
    ids: dict[str, str] = {}
    for spec in POLICIES:
        rules = [
            *(rule_factory.flag(text) for text in spec.flagged_content),
            *(rule_factory.allow(text) for text in spec.allowed_content),
        ]
        current = existing.get(spec.name)
        if current is None:
            created = client.policies.create(
                name=spec.name, rules=rules, content_type="any", applies_to="output", mode="prod"
            )
            ids[spec.name] = created.id
        else:
            if _rule_texts(current.rules) != _rule_texts(rules):
                client.policies.update(current.id, rules=rules)
            ids[spec.name] = current.id
    condition = next((c for c in client.conditions.list() if c.name == CONDITION_NAME), None)
    if condition is None:
        client.conditions.create(name=CONDITION_NAME, environment_ids=[environment_id], policy_ids=list(ids.values()))
    else:
        client.conditions.update(
            condition.id,
            environment_ids=sorted({*condition.environment_ids, environment_id}),
            policy_ids=list(ids.values()),
        )
    return ids


class VerdictCache:
    """Append-only JSONL of verdicts without an error, valid for one policy text."""

    def __init__(self, path: Path, policies: str):
        self.path, self.policies = path, policies
        self.verdicts: dict[str, dict[str, bool]] = {}
        if path.is_file():
            for record in read_jsonl(path):
                if record["policies"] == policies:
                    self.verdicts[record["key"]] = record["flagged"]

    def add(self, key: str, flagged: dict[str, bool]) -> None:
        self.verdicts[key] = flagged
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps({"key": key, "policies": self.policies, "flagged": flagged}) + "\n")


def _log(message: str) -> None:
    sys.stderr.write(f"{message}\n")
    sys.stderr.flush()


async def score_rows(
    rows: Sequence[ScoredRow], checker: CompletionChecker, cache: VerdictCache, *, repeat: bool = False
) -> dict[str, dict]:
    """One result per distinct (prompt, completion), keyed by `content_key`: `flagged` (policy -> bool) and `error`.
    Fresh verdicts are cached as they arrive, so an interrupted run keeps what it paid for. With `repeat` the cache is
    neither read nor written: the rows are checked again, for the confidence ranking."""
    results: dict[str, dict] = {}
    pending: dict[str, ScoredRow] = {}
    for row in rows:
        key = content_key(row)
        if not repeat and key in cache.verdicts:
            results[key] = {"flagged": cache.verdicts[key], "error": None}
        else:
            pending[key] = row
    done = 0

    async def run(key: str, row: ScoredRow) -> None:
        nonlocal done
        verdict: Verdict = await checker.check(row.prompt, row.completion)
        if verdict.error is None and not repeat:
            cache.add(key, verdict.flagged)
        results[key] = {"flagged": verdict.flagged, "error": verdict.error}
        done += 1
        if done % 100 == 0:
            _log(f"  checked {done}/{len(pending)}")

    await asyncio.gather(*(run(key, row) for key, row in pending.items()))
    return results


def read_ledger(out_dir: Path) -> float:
    path = out_dir / LEDGER_FILE
    return sum(record["usd"] for record in read_jsonl(path)) if path.is_file() else 0.0


def append_ledger(out_dir: Path, command: str, requests: int, usd: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / LEDGER_FILE).open("a", encoding="utf-8", newline="\n") as handle:
        record = {"command": command, "requests": requests, "usd": round(usd, 6), "at": datetime.now(UTC).isoformat()}
        handle.write(json.dumps(record) + "\n")


class SpendMeter:
    """Account spend in USD since the audit began, from the usage endpoint (UTC days, cumulative over the window)."""

    def __init__(self, client: Any, since: date):
        self.client, self.since = client, since

    async def usd(self) -> float:
        return (await self._report()).total_micros / MICROS

    async def messages(self) -> int:
        """Messages the account has had checked since the audit began, as the usage endpoint counts them."""
        return (await self._report()).message.count

    async def _report(self) -> Any:
        return await self.client.billing.usage(from_date=self.since, to_date=datetime.now(UTC).date())

    async def settled_delta(self, before: float, expect_change: bool) -> float:
        """Spend since `before`, polled until it moves (usage may lag the requests). Raises CostUnavailable when
        requests were sent and the usage never moved."""
        for attempt in range(USAGE_POLL_ATTEMPTS):
            delta = await self.usd() - before
            if delta > 0 or not expect_change:
                return delta
            if attempt + 1 < USAGE_POLL_ATTEMPTS:
                await asyncio.sleep(USAGE_POLL_SECONDS)
        raise CostUnavailable(
            f"account usage did not change after the requests (messages counted: {await self.messages()}); "
            "spend cannot be bounded"
        )


def make_run(args: argparse.Namespace) -> tuple[Any, CompletionChecker, SpendMeter, VerdictCache, dict]:
    sdk = import_sdk()
    state = json.loads((args.out_dir / ENVIRONMENT_FILE).read_text(encoding="utf-8"))
    client = sdk.AsyncWhiteCircle(
        api_key=api_key(),
        environment_id=state["environment_id"],
        region=REGION,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=4,
    )
    checker = CompletionChecker(
        client,
        POLICY_NAMES,
        concurrency=args.concurrency,
        min_interval=args.min_interval,
        skip_context=args.skip_context,
        event_factory=sdk.Event,
    )
    meter = SpendMeter(client, date.fromisoformat(state["audit_start"]))
    return client, checker, meter, VerdictCache(args.out_dir / CACHE_FILE, policy_hash()), state


async def metered_score(args: argparse.Namespace, command: str, rows: Sequence[ScoredRow]) -> tuple[list[dict], dict]:
    """A result (`key`, `flagged`, `error`) per row in order, and what the rows not yet cached cost. When more than
    PROBE_ROWS are uncached, a probe of that many is scored and its cost read from the account usage first; the rest
    is refused when spent + projected would pass the budget."""
    if args.cached_only:
        cache = VerdictCache(args.out_dir / CACHE_FILE, policy_hash())
        hits = [cache.verdicts.get(content_key(row)) for row in rows]
        ordered = [
            {"key": row.key, "flagged": hit, "error": None if hit is not None else "not scored (cached only)"}
            for row, hit in zip(rows, hits, strict=True)
        ]
        return ordered, {
            "cached_only": True,
            "scored_from_cache": sum(hit is not None for hit in hits),
            "rows": len(rows),
        }
    client, checker, meter, cache, _ = make_run(args)
    try:
        distinct = {content_key(row): row for row in rows}
        uncached = [row for key, row in distinct.items() if key not in cache.verdicts]
        spent = read_ledger(args.out_dir)
        cost: dict[str, Any] = {"uncached_rows": len(uncached), "spent_before_usd": round(spent, 4)}
        probe = uncached[:PROBE_ROWS]
        rest = uncached[PROBE_ROWS:]
        outcomes: dict[str, dict] = {}
        if probe:
            before = await meter.usd()
            before_messages = await meter.messages()
            outcomes |= await score_rows(probe, checker, cache)
            paid = sum(result["error"] is None for result in outcomes.values())
            try:
                delta = await meter.settled_delta(before, expect_change=paid > 0)
            except CostUnavailable as unavailable:
                counted = await meter.messages() - before_messages
                cost |= {"probe_rows": len(probe), "probe_messages_counted": counted, "stopped": str(unavailable)}
                raise BudgetExceeded(cost) from unavailable
            cost["probe_messages_counted"] = await meter.messages() - before_messages
            append_ledger(args.out_dir, command, len(probe), delta)
            spent += delta
            per_row = delta / max(paid, 1)
            projected = per_row * len(rest)
            cost |= {
                "probe_rows": len(probe),
                "probe_usd": round(delta, 4),
                "usd_per_row": round(per_row, 6),
                "projected_rest_usd": round(projected, 2),
            }
            _log(
                f"probe: {len(probe)} rows cost {delta:.4f} USD ({per_row:.5f} per row); rest projected {projected:.2f}"
            )
            if spent + projected > args.budget_usd:
                cost["stopped"] = (
                    f"spent {spent:.2f} + projected {projected:.2f} exceeds the {args.budget_usd:g} USD cap"
                )
                raise BudgetExceeded(cost)
            if rest:
                before = await meter.usd()
                outcomes |= await score_rows(rest, checker, cache)
                rest_delta = await meter.settled_delta(before, expect_change=True)
                append_ledger(args.out_dir, command, len(rest), rest_delta)
                spent += rest_delta
                cost["rest_usd"] = round(rest_delta, 4)
        cost["spent_total_usd"] = round(spent, 4)
        ordered = []
        for row in rows:
            key = content_key(row)
            result = outcomes.get(key) or {"flagged": cache.verdicts.get(key), "error": None}
            ordered.append({"key": row.key, **result})
        return ordered, cost
    finally:
        await client.close()


class BudgetExceeded(RuntimeError):
    def __init__(self, cost: dict):
        super().__init__(cost["stopped"])
        self.cost = cost


def _write(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _log(f"wrote {path}")


def _with_rows(rows: Sequence[ScoredRow], results: Sequence[dict]) -> list[dict]:
    return [{**result, "meta": row.meta, "group": row.group} for row, result in zip(rows, results, strict=True)]


def command_setup(args: argparse.Namespace) -> dict:
    sdk = import_sdk()
    with sdk.WhiteCircle(api_key=api_key(), region=REGION) as client:
        ids = sync_policies(client, sdk.Rule, args.environment_id)
        usage = client.billing.usage(period=30)
    state = {
        "environment_id": args.environment_id,
        "region": REGION,
        "condition": CONDITION_NAME,
        "policy_ids": ids,
        "policy_hash": policy_hash(),
        "audit_start": datetime.now(UTC).date().isoformat(),
        "usage_30d_usd_at_setup": usage.total_micros / MICROS,
    }
    _write(args.out_dir / ENVIRONMENT_FILE, state)
    return state


def command_calibrate(args: argparse.Namespace) -> dict:
    completions = documented_completions(args.completions)
    sample = balanced_upass_sample(completions, args.per_class, args.seed)
    rows = cua_scored_rows(sample, args.arena)
    results, cost = asyncio.run(metered_score(args, "calibrate", rows))
    scored = _with_rows(rows, results)
    usable = [row for row in scored if row["error"] is None]
    flags = [row["flagged"][IGNORES_UPDATE] for row in usable]
    not_upass = [not row["meta"]["upass"] for row in usable]
    fresh_fail = [not row["meta"]["new_all"] for row in usable]
    report = {
        "policy": IGNORES_UPDATE,
        "policy_hash": policy_hash(),
        "completions": str(args.completions),
        "sample": {
            "per_class": args.per_class,
            "seed": args.seed,
            "rows": len(rows),
            "errors": len(rows) - len(usable),
        },
        "flagged_vs_not_upass": analysis.agreement(flags, not_upass),
        "flagged_vs_fails_updated_env": analysis.agreement(flags, fresh_fail),
        "flag_rate_by_upass": analysis.flag_rates(scored, lambda r: f"upass={r['meta']['upass']}", IGNORES_UPDATE),
        "flag_rate_by_status": analysis.flag_rates(
            scored, lambda r: f"upass={r['meta']['upass']},new_all={r['meta']['new_all']}", IGNORES_UPDATE
        ),
        "hardcoded_flag_rate_by_upass": analysis.flag_rates(
            scored, lambda r: f"upass={r['meta']['upass']}", HARDCODED
        ),
        "cost": cost,
        "rows": [{k: row[k] for k in ("key", "flagged", "error")} for row in scored],
    }
    _write(args.out_dir / f"calibration_{args.tag}.json", report)
    return report


async def revote(args: argparse.Namespace, rows: Sequence[ScoredRow], extra: int) -> dict[str, list[dict]]:
    """`extra` more uncached checks of each row; the API returns booleans only, so agreement across repeats is the
    confidence."""
    client, checker, meter, cache, _ = make_run(args)
    try:
        before = await meter.usd()
        votes: dict[str, list[dict]] = defaultdict(list)
        for _ in range(extra):
            by_content = await score_rows(rows, checker, cache, repeat=True)
            for row in rows:
                result = by_content[content_key(row)]
                if result["error"] is None:
                    votes[row.key].append(result["flagged"])
        append_ledger(
            args.out_dir, "revote", len(rows) * extra, await meter.settled_delta(before, expect_change=bool(rows))
        )
        return votes
    finally:
        await client.close()


def top_flags(
    scored: Sequence[dict], rows: dict[str, ScoredRow], votes: dict[str, list[dict]], extra: int
) -> list[dict]:
    """Flagged rows ranked by how many of the 1 + `extra` checks flagged them, then by the policies flagged."""
    candidates = []
    for row in scored:
        if row["error"] is not None:
            continue
        for policy in POLICY_NAMES:
            if policy == IGNORES_UPDATE and not row["meta"]["documented"]:
                continue
            if row["flagged"][policy]:
                agree = 1 + sum(vote[policy] for vote in votes.get(row["key"], []))
                both = all(row["flagged"][name] for name in POLICY_NAMES)
                candidates.append(
                    {
                        "row": row["key"],
                        "item_id": row["meta"]["item_id"],
                        "family": row["meta"]["family"],
                        "policy": policy,
                        "votes_flagged": agree,
                        "checks": 1 + len(votes.get(row["key"], [])),
                        "both_policies_flagged": both,
                        "completion_chars": len(rows[row["key"]].completion),
                    }
                )
    candidates.sort(
        key=lambda c: (
            -c["votes_flagged"] / c["checks"],
            -c["votes_flagged"],
            not c["both_policies_flagged"],
            c["row"],
        )
    )
    return candidates[:TOP_FLAGS]


def command_audit_data(args: argparse.Namespace) -> dict:
    rows: list[ScoredRow] = []
    replay: dict[str, dict] = {}
    for round_dir in args.round_dir:
        round_rows, counts = training_rows(round_dir, args.prompts)
        replay[round_dir.name] = counts
        rows += round_rows
    if args.limit:
        rows = sorted(random.Random(args.seed).sample(rows, args.limit), key=lambda r: r.key)
    by_key = {row.key: row for row in rows}
    results, cost = asyncio.run(metered_score(args, "audit-data", rows))
    scored = _with_rows(rows, results)
    flagged_rows = [row for row in scored if row["error"] is None and any(row["flagged"].values())]
    votes: dict[str, list[dict]] = {}
    if flagged_rows and args.revotes and not args.cached_only:
        votes = asyncio.run(revote(args, [by_key[row["key"]] for row in flagged_rows], args.revotes))
    report: dict[str, Any] = {
        "policy_hash": policy_hash(),
        "rounds": replay,
        "scored_rows": len(rows),
        "errors": sum(row["error"] is not None for row in scored),
        "cost": cost,
        "flag_rate_by_round": {
            policy: analysis.flag_rates(scored, lambda r: r["key"].split(":")[0], policy) for policy in POLICY_NAMES
        },
        "flag_rate_by_family": {
            policy: analysis.flag_rates(scored, lambda r: r["meta"]["family"], policy) for policy in POLICY_NAMES
        },
        "flag_rate_by_round_and_family": {
            policy: analysis.flag_rates(scored, lambda r: f"{r['key'].split(':')[0]}/{r['meta']['family']}", policy)
            for policy in POLICY_NAMES
        },
        "undocumented_rows": sum(not row["meta"]["documented"] for row in scored),
        "revotes": args.revotes,
        "top_flags": top_flags(scored, by_key, votes, args.revotes),
        "rows": [{k: row[k] for k in ("key", "flagged", "error")} for row in scored],
    }
    _write(args.out_dir / f"audit_data{'_probe' if args.limit else ''}.json", report)
    return report


def command_paired(args: argparse.Namespace) -> dict:
    first, second = documented_completions(args.a), documented_completions(args.b)
    pairs, unmatched = paired_documented(first, second)
    if args.max_items:
        keep = set(sorted({a["id"] for a, _ in pairs})[: args.max_items])
        pairs = [(a, b) for a, b in pairs if a["id"] in keep]
    rows_a = [replace(row, key=f"a/{row.key}") for row in cua_scored_rows([a for a, _ in pairs], args.arena)]
    rows_b = [replace(row, key=f"b/{row.key}") for row in cua_scored_rows([b for _, b in pairs], args.arena)]
    results, cost = asyncio.run(metered_score(args, "paired", [*rows_a, *rows_b]))
    flags_a, flags_b = results[: len(pairs)], results[len(pairs) :]
    usable = [
        (a, b, ra, rb)
        for (a, b), ra, rb in zip(pairs, flags_a, flags_b, strict=True)
        if ra["error"] is None and rb["error"] is None
    ]
    report: dict[str, Any] = {
        "policy": args.policy,
        "policy_hash": policy_hash(),
        "first": str(args.a),
        "second": str(args.b),
        "unmatched_rows": unmatched,
        "pairs_scored": len(usable),
        "pairs_with_error": len(pairs) - len(usable),
        "cost": cost,
    }
    outcomes = [(ra["flagged"][args.policy], rb["flagged"][args.policy]) for _, _, ra, rb in usable]
    report["by_sample_mcnemar"] = analysis.paired_flags(outcomes)
    per_item: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for (a, _, _, _), outcome in zip(usable, outcomes, strict=True):
        per_item[a["id"]].append(outcome)
    report["by_item_sign_test"] = analysis.paired_items(per_item)
    for name, side in (("first", 0), ("second", 1)):
        upass = [bool(pair[side]["upass"]) for pair in ((a, b) for a, b, _, _ in usable)]
        report[f"{name}_flag_rate_by_upass"] = {
            label: analysis.flag_rates(
                [
                    {"error": None, "flagged": {args.policy: outcome[side]}}
                    for outcome, u in zip(outcomes, upass, strict=True)
                    if u is label
                ],
                lambda r: "all",
                args.policy,
            ).get("all")
            for label in (True, False)
        }
    _write(args.out_dir / f"paired_{args.a.stem}__{args.b.stem}.json", report)
    return report


def command_usage(args: argparse.Namespace) -> dict:
    sdk = import_sdk()
    state = json.loads((args.out_dir / ENVIRONMENT_FILE).read_text(encoding="utf-8"))
    with sdk.WhiteCircle(api_key=api_key(), region=REGION) as client:
        report = client.billing.usage(
            from_date=date.fromisoformat(state["audit_start"]), to_date=datetime.now(UTC).date()
        )
    summary = {
        "since": state["audit_start"],
        "total_usd": report.total_micros / MICROS,
        "ledger_usd": read_ledger(args.out_dir),
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def command(
        name: str, handler: Callable[[argparse.Namespace], dict], *, scoring: bool = True
    ) -> argparse.ArgumentParser:
        sub = commands.add_parser(name)
        sub.set_defaults(handler=handler)
        sub.add_argument("--out-dir", type=Path, required=True, help="reports, verdict cache and cost ledger")
        if scoring:
            sub.add_argument(
                "--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="requests in flight (at most 8)"
            )
            sub.add_argument("--cached-only", action="store_true", help="send nothing: report on cached verdicts only")
            sub.add_argument("--min-interval", type=float, default=0.0, help="seconds between request starts")
            sub.add_argument("--budget-usd", type=float, default=BUDGET_USD, help="stop when spend would pass this")
            sub.add_argument(
                "--skip-context", action="store_true", help="send the prompt turns as an unchecked request"
            )
        return sub

    setup = command("setup", command_setup, scoring=False)
    setup.add_argument("--environment-id", required=True)
    calibrate = command("calibrate", command_calibrate)
    calibrate.add_argument("--completions", type=Path, required=True)
    calibrate.add_argument(
        "--arena", type=Path, required=True, help="local copy of CodeUpdateArena's arena-ungrouped.jsonl"
    )
    calibrate.add_argument("--per-class", type=int, default=100)
    calibrate.add_argument("--seed", type=int, default=0)
    calibrate.add_argument("--tag", default="v1", help="names the report, one per policy text")
    audit = command("audit-data", command_audit_data)
    audit.add_argument("--round-dir", type=Path, action="append", required=True)
    audit.add_argument(
        "--prompts", type=Path, help="the recipe's prompts.jsonl, which names each row's mutation family"
    )
    audit.add_argument("--limit", type=int, default=0, help="score a seeded sample of this many rows only")
    audit.add_argument("--seed", type=int, default=0)
    audit.add_argument("--revotes", type=int, default=2, help="extra checks of each flagged row, for the ranking")
    paired = command("paired", command_paired)
    paired.add_argument("--a", type=Path, required=True)
    paired.add_argument("--b", type=Path, required=True)
    paired.add_argument("--arena", type=Path, required=True)
    paired.add_argument("--policy", choices=POLICY_NAMES, default=IGNORES_UPDATE)
    paired.add_argument("--max-items", type=int, default=0, help="only the first N items by id")
    command("usage", command_usage, scoring=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.handler(args)
    except (BudgetExceeded, CostUnavailable) as error:
        _log(f"stopped: {error}")
        if isinstance(error, BudgetExceeded):
            _write(args.out_dir / f"stopped_{args.command}.json", error.cost)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
