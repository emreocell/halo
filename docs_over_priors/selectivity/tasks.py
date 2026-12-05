"""Tasks of the study: the frozen fresh items grouped into source families, split into a dev pilot and the final pool,
capped per family, and rendered as three prompts each.

A family joins every item that shares a changed API, a candidate change, a documentation URL or a (library, PR) pair
with another: the highest shared source ancestor the items carry. It is the clustering unit of every interval.
"""

import hashlib
import random
from collections import defaultdict

from docs_over_priors.selectivity.notes import ARMS, Deal, arm_messages

SEED = 20261205
DEV_TASKS = 20
FAMILY_CAP = 4
DEV, FINAL = "dev", "final"
LINK_FIELDS = ("api", "candidate_id", "url")


def _links(item: dict) -> list[str]:
    links = [f"{field}:{item[field]}" for field in LINK_FIELDS]
    if item.get("issue_or_pr"):
        links.append(f"pr:{item['library']}:{item['issue_or_pr']}")
    return links


def families(items: list[dict]) -> dict[str, str]:
    """Family id per item id: connected components of the shared-source links, named by a digest of their ids."""
    parent: dict[str, str] = {}

    def root(key: str) -> str:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for item in items:
        for link in _links(item):
            parent[root(f"id:{item['id']}")] = root(link)
    members: dict[str, list[str]] = defaultdict(list)
    for item in items:
        members[root(f"id:{item['id']}")].append(item["id"])
    named = {}
    for ids in members.values():
        name = "F" + hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()[:10]
        named.update({key: name for key in ids})
    return named


def split_families(family_of: dict[str, str], seed: int = SEED, dev_tasks: int = DEV_TASKS) -> dict[str, str]:
    """DEV or FINAL per family: whole families, in a seeded order, go to DEV until their capped sizes reach
    `dev_tasks`; every other family is FINAL."""
    sizes: dict[str, int] = defaultdict(int)
    for family in family_of.values():
        sizes[family] += 1
    order = sorted(sizes)
    random.Random(seed).shuffle(order)
    split, taken = {}, 0
    for family in order:
        goes_dev = taken < dev_tasks
        split[family] = DEV if goes_dev else FINAL
        taken += min(FAMILY_CAP, sizes[family]) if goes_dev else 0
    return split


def cap_per_family(item_ids: list[str], family_of: dict[str, str], seed: int = SEED) -> list[str]:
    """At most FAMILY_CAP ids per family, drawn seeded from each family's sorted ids; returned sorted."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for key in sorted(item_ids):
        grouped[family_of[key]].append(key)
    rng = random.Random(seed)
    kept = []
    for family in sorted(grouped):
        ids = grouped[family]
        kept += ids if len(ids) <= FAMILY_CAP else rng.sample(ids, FAMILY_CAP)
    return sorted(kept)


def prompt_id(task_id: str, arm: str) -> str:
    return f"{task_id}::{arm}"


def parse_prompt_id(key: str) -> tuple[str, str]:
    task_id, arm = key.rsplit("::", 1)
    if arm not in ARMS:
        raise ValueError(f"prompt id {key!r} names no arm")
    return task_id, arm


def prompt_rows(items: list[dict], deals: dict[str, Deal]) -> list[dict]:
    """Three sampler rows per item (N, T, U), items in id order."""
    rows = []
    for item in sorted(items, key=lambda found: found["id"]):
        rows += [
            {"id": prompt_id(item["id"], arm), "prompt": arm_messages(item, arm, deals[item["id"]])} for arm in ARMS
        ]
    return rows
