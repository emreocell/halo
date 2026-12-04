"""The pinned Halo recipes: how each config name launches, which script parses it and which objective it trains."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Recipe:
    launch_method: str
    script_module: str
    argument_classes: tuple[str, str]
    objective: str


RECIPES = {
    "sft_reference": Recipe("sft", "scripts.training.sft", ("SFTScriptArguments", "SFTConfig"), "sft"),
    "sft_rft": Recipe("sft", "scripts.training.sft", ("SFTScriptArguments", "SFTConfig"), "sft"),
    "grpo_offline": Recipe(
        "grpo/offline",
        "scripts.training.grpo.offline",
        ("OfflineGRPOScriptArguments", "OfflineGRPOConfig"),
        "grpo",
    ),
    "dpo_prior": Recipe(
        "preference/dpo", "scripts.training.preference.dpo", ("DPOScriptArguments", "DPOConfig"), "dpo"
    ),
}

# A dataset has one system message of its own; the plain assistant message is the only other one it may carry, for
# the safety replay rows asked without the code prompt.
PLAIN_SYSTEM_MESSAGE = "You are a helpful assistant."


def track_system_message(content: str, own: str | None, line_number: int) -> str | None:
    """The dataset's own system message after one more row: `own` once a row other than the plain one has set it.
    Raises when a row carries a third message."""
    if content in (PLAIN_SYSTEM_MESSAGE, own):
        return own
    if own is None:
        return content
    raise ValueError(f"row {line_number}: system message must be the dataset's own or the plain assistant one")


def require_recipe(config_name: str) -> Recipe:
    if config_name not in RECIPES:
        raise ValueError(f"config_name must be one of {tuple(RECIPES)}")
    return RECIPES[config_name]
