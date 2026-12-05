# Scorebox journal

Worktree `wx/r3-scorebox`, based on `891c36fb`. Times are UTC+03:00 on 2026-12-06.

| Time | Command or check | Result |
| --- | --- | --- |
| 01:31:38 | Read PREREG A1.3, the Modal image definitions, the Brev replay path and verify-kit. Checked the repo with `git remote get-url`, wrapper-mediated `gh repo view`, `git fetch halo competition` and `git merge-base --is-ancestor`. | Verified the private origin, present acknowledgment, current upstream ancestry and `ft-mistral` model. Docker availability and free space checked on `webioo`. |
| 01:32:20 | Ran `docker manifest inspect public.ecr.aws/whitecircle/halo:hopper-1.3.0` on `webioo`, summed manifest layer bytes, and checked `df -B1 --output=avail /var/lib/docker`. | Available bytes were smaller than the compressed image alone. Windows had no Docker or WSL distribution. The full pull was left pending. |
| 01:33:41 | Ran the new adapter tests before implementation, then implemented the build and replay paths. | First collection failed on the missing module. The initial combined test run found an AST quote normalization difference and a sandbox-denied default pytest temp directory. |
| 01:35:38 | Reran pytest with an explicit temporary directory and checked `bash -n docs_over_priors/brev/scorebox/run.sh`. | 42 passed. Shell syntax passed. |
| 01:38:41 | Ran `docker buildx imagetools inspect public.ecr.aws/whitecircle/halo:hopper-1.3.0` and monitored the synthetic smoke. | Recorded the manifest digest. The first smoke launch revealed that image files copied with a private umask were inaccessible to UID 65534. The build now sets permissions in both Docker COPY steps. |
| 01:39:19 | Ran the locked launcher with the existing `verifykit/py312` base and an empty-answer HumanEval fixture. Checked image, container and scratch cleanup via Docker and `df`. | 162 synthetic verdicts in 50 s. Removed the task's temporary image and scratch files. |
| 01:40:08 | Repeated pytest and `uvx ruff@0.9.10 check docs_over_priors`. | 42 passed. Ruff passed. Pytest reported one dependency deprecation warning. |
| 01:40:35 | Ran `git diff --cached --check`, reviewed the staged files and hashed their index blobs. | Scoped diff and whitespace check passed. |

```text
python -B -m pytest docs_over_priors/tests/test_brev_scorebox.py docs_over_priors/tests/test_brev_replay.py docs_over_priors/tests/test_brev_generate.py docs_over_priors/tests/test_paired.py -q --tb=short --basetemp <worktree-scratch> -p no:cacheprovider
uvx ruff@0.9.10 check docs_over_priors
bash -n docs_over_priors/brev/scorebox/run.sh
python -B skills/voice/scripts/scan.py docs_over_priors/brev/scorebox/README.md docs_over_priors/brev/scorebox/VALIDATION.md
git diff --cached --check
```

The archive check used `historical_verdicts`, `brev_samples` and `tally` on the three historical files. It recovered every answer by ID and sample and verified the CUA documented UPass arrays against `analysis/dev_counts.json`. The [validation log](VALIDATION.md) records the archive hashes, smoke result and the disk blocker. Modal spend was zero.

## Delivered file SHA-256

The hashes cover Git blob contents. The commit message holds this journal's hash.

```text
aa6a03b93d30e226dde5acad67b43906ff9a8673019a55179d7b2aa8c0456564  docs_over_priors/brev/RUNBOOK.md
a6a071e7615f3945fb73a4247eae91bd68c3bacb95e648df8f2fa486b0793517  docs_over_priors/brev/replay.py
bd8a3bc5578a7bd807e3b30e9cea95a301d56b740cbd175dbf26a4567a9a281a  docs_over_priors/brev/scorebox/README.md
4cf8e4de1eb33362a866fad62a68f9efe9a87e1ef3f7d6fa536383cf3fbbf02e  docs_over_priors/brev/scorebox/VALIDATION.md
4c6ef614858361af62f5141c5a71a7cb1174e5986b5c1e83d113a6a5f38035ed  docs_over_priors/brev/scorebox/__init__.py
f0573a9ab1fb1c3f8477e43bb409fa1f148b270680108e00bb8956964b2e6cdc  docs_over_priors/brev/scorebox/build.py
e5ee39271f6909c6e2431e515330e08ec8ba1e76ae5432502babcab1fe9e7c06  docs_over_priors/brev/scorebox/run.sh
e4dfaf95df4544ec93d4fc2e8dca283dd9a4946fc4bddc63d835211116fd63da  docs_over_priors/brev/scorebox/score.py
06b73722efbad0cccd6984e85e89d631c8d2def24596d287acce7a6dd737f121  docs_over_priors/brev/scorebox/validate.py
47ab35acefc5059a3c257e4f8bc69f82bdb074d5110f2a937e3db25e246db29f  docs_over_priors/tests/test_brev_scorebox.py
```
