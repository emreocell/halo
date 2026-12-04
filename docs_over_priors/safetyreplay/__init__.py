"""Safety replay for fine-tuning: prompts from public sets, answers sampled from the base model itself.

`python -m docs_over_priors.safetyreplay` has the stages `prompts`, `completions`, `select` and `dataset`, and
`prompts-next`, `select-next` and `check-next` for a second draw from the prompts the first one left.
"""
