"""Recipe registry and `--KEY=VALUE` override validation, with no GPU, Modal or Hub."""

from pathlib import Path

import pytest

from docs_over_priors.modal.experiment import METHODS, TRAIN_SECONDS_PER_ROW
from docs_over_priors.recipes import RECIPES, require_recipe
from docs_over_priors.training_overrides import (
    RESERVED_KEYS,
    build_override_flags,
    split_override,
    split_override_list,
    validate_override,
    validate_overrides,
)

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


class TestRecipes:
    def test_every_recipe_has_exactly_one_pinned_config_file(self):
        assert {path.stem for path in CONFIG_ROOT.glob("*.yaml")} == set(RECIPES)

    def test_offline_grpo_launches_the_offline_script(self):
        recipe = require_recipe("grpo_offline")
        assert recipe.launch_method == "grpo/offline"
        assert recipe.script_module == "scripts.training.grpo.offline"
        assert recipe.argument_classes == ("OfflineGRPOScriptArguments", "OfflineGRPOConfig")
        assert recipe.objective == "grpo"

    @pytest.mark.parametrize("name", ["sft_reference", "sft_rft"])
    def test_sft_recipes_share_the_sft_script(self, name):
        recipe = require_recipe(name)
        assert (recipe.launch_method, recipe.script_module, recipe.objective) == ("sft", "scripts.training.sft", "sft")
        assert recipe.argument_classes == ("SFTScriptArguments", "SFTConfig")

    def test_an_unknown_recipe_is_refused_with_the_known_names(self):
        with pytest.raises(ValueError, match="grpo_offline"):
            require_recipe("grpo_online")

    def test_every_trained_experiment_method_derives_its_objective_from_its_recipe(self):
        trained = {name: method for name, method in METHODS.items() if method.config}
        assert {name: method.objective for name, method in trained.items()} == {
            "ref": "sft",
            "rft": "sft",
            "grpo": "grpo",
        }
        assert {method.objective for method in trained.values()} <= set(TRAIN_SECONDS_PER_ROW)


class TestValidation:
    @pytest.mark.parametrize("text", ["kl_beta=0.05", "learning_rate=3e-6", "seed=-1", "use_x=true", "mode=a.b-c_d+1"])
    def test_plain_scalars_pass_unchanged(self, text):
        assert validate_override(text) == text

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "kl_beta",
            "kl_beta=",
            "=0.05",
            "kl beta=0.05",
            "kl_beta=0.05 --x=1",
            "kl_beta=0.05;rm",
            "kl_beta=$(id)",
            "kl_beta=`id`",
            "kl_beta='0.05'",
            'kl_beta="0.05"',
            "kl_beta=a|b",
            "kl_beta=a&b",
            "kl_beta=a>b",
            "kl_beta=a\nb",
            "kl_beta=a=b",
            "--kl_beta=0.05",
            "kl-beta=0.05",
            "1kl=0.05",
            "kl.beta=0.05",
            "lora_target_modules=.*q_proj",
            f"k={'v' * 65}",
            f"{'k' * 65}=1",
        ],
    )
    def test_anything_but_an_identifier_and_one_scalar_token_is_refused(self, text):
        with pytest.raises(ValueError, match="KEY=VALUE"):
            validate_override(text)

    @pytest.mark.parametrize("key", sorted(RESERVED_KEYS))
    def test_keys_the_launcher_owns_are_refused(self, key):
        with pytest.raises(ValueError, match="reserved"):
            validate_override(f"{key}=1")

    def test_a_set_is_sorted_so_the_order_given_does_not_matter(self):
        assert validate_overrides(["learning_rate=3e-6", "kl_beta=0.05"]) == ("kl_beta=0.05", "learning_rate=3e-6")

    def test_a_repeated_key_is_refused_even_with_equal_values(self):
        with pytest.raises(ValueError, match="distinct"):
            validate_overrides(["kl_beta=0.05", "kl_beta=0.05"])

    def test_an_empty_set_is_no_overrides(self):
        assert validate_overrides([]) == ()
        assert split_override_list("") == ()

    def test_a_comma_list_splits_and_validates_every_entry(self):
        assert split_override_list("learning_rate=3e-6,kl_beta=0.05") == ("kl_beta=0.05", "learning_rate=3e-6")
        for text in ("kl_beta=0.05,", ",kl_beta=0.05", "kl_beta=0.05,;x=1"):
            with pytest.raises(ValueError, match="KEY=VALUE"):
                split_override_list(text)

    def test_flags_are_one_argv_item_each_in_halo_override_form(self):
        assert build_override_flags(("kl_beta=0.05", "learning_rate=3e-6")) == [
            "--kl_beta=0.05",
            "--learning_rate=3e-6",
        ]
        assert build_override_flags(()) == []

    def test_flags_revalidate_so_an_unchecked_string_never_reaches_a_command(self):
        with pytest.raises(ValueError, match="KEY=VALUE"):
            build_override_flags(["kl_beta=0.05 --push_to_hub=true"])

    def test_split_returns_key_and_value(self):
        assert split_override("learning_rate=3e-6") == ("learning_rate", "3e-6")
