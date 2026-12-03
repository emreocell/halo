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


def require_recipe(config_name: str) -> Recipe:
    if config_name not in RECIPES:
        raise ValueError(f"config_name must be one of {tuple(RECIPES)}")
    return RECIPES[config_name]
