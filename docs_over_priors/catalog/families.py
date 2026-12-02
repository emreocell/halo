"""The registry of mutation families, in the order their seed blocks are assigned."""

from docs_over_priors.catalog.arg_order import ARG_ORDER
from docs_over_priors.catalog.default_flip import DEFAULT_FLIP
from docs_over_priors.catalog.deprecate_replace import DEPRECATE_REPLACE
from docs_over_priors.catalog.index_base import INDEX_BASE
from docs_over_priors.catalog.mutation import MutationFamily
from docs_over_priors.catalog.new_required_arg import NEW_REQUIRED_ARG
from docs_over_priors.catalog.rename import RENAME
from docs_over_priors.catalog.return_shape import RETURN_SHAPE
from docs_over_priors.catalog.semantic_tweak import SEMANTIC_TWEAK

FAMILIES: dict[str, MutationFamily] = {
    family.name: family
    for family in (
        RENAME,
        ARG_ORDER,
        DEFAULT_FLIP,
        RETURN_SHAPE,
        INDEX_BASE,
        SEMANTIC_TWEAK,
        NEW_REQUIRED_ARG,
        DEPRECATE_REPLACE,
    )
}
