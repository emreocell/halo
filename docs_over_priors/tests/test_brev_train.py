"""CPU contracts for the Brev SFT container and the actual Modal launch plan."""

import importlib.util
import json
from types import SimpleNamespace

import pytest

from docs_over_priors.brev import train


def test_command_uses_pinned_image_fixed_environment_and_modal_flags(tmp_path):
    plan = train.build_plan(tmp_path, 'data/frozen.jsonl', 'candidate-s43', 0, 'seed=43,num_train_epochs=2', 1)
    command = plan.docker_command()
    assert plan.values['dataset'] == ['/mnt/halo/data/frozen.jsonl']
    assert plan.values['output_dir'] == '/mnt/halo/checkpoints/candidate-s43'
    assert plan.values['push_to_hub'] is False
    assert plan.values['report_to'] == 'none'
    assert plan.values['max_steps'] == -1
    assert command[:7] == ['docker', 'run', '--rm', '--name', 'r3-brev-train-candidate-s43', '--gpus', 'device=1']
    assert command[command.index('--entrypoint') + 1:] == [
        'halo',
        'public.ecr.aws/whitecircle/halo:hopper-1.3.0',
        'launch',
        'sft',
        '/mnt/halo/configs/candidate-s43.yaml',
        '--',
        '--num_train_epochs=2',
        '--seed=43',
    ]
    assert f'{tmp_path / "data" / "frozen.jsonl"}:/mnt/halo/data/frozen.jsonl:ro' in command
    assert str(tmp_path / 'checkpoints' / 'candidate-s43') + ':/mnt/halo/checkpoints/candidate-s43' in command
    assert 'HF_HUB_DISABLE_IMPLICIT_TOKEN=1' in command
    assert all('HF_TOKEN' not in token and '--env-file' not in token for token in command)


@pytest.mark.parametrize('dataset', ['../escape.jsonl', '/etc/escape.jsonl', 'data/not-json.txt'])
def test_refuses_dataset_outside_scratch_or_wrong_format(tmp_path, dataset):
    with pytest.raises(ValueError, match='dataset'):
        train.build_plan(tmp_path, dataset, 'candidate', 0, '', 0)


def test_smoke_saves_at_step_one_and_allows_a_vm_absolute_data_path(tmp_path):
    plan = train.build_plan(tmp_path, str(tmp_path / 'data' / 'smoke.jsonl'), 'smoke', 1, '', 0)
    assert plan.values['dataset'] == ['/mnt/halo/data/smoke.jsonl']
    assert {key: plan.values[key] for key in ('save_steps', 'warmup_steps', 'max_steps')} == {
        'save_steps': 1,
        'warmup_steps': 1,
        'max_steps': 1,
    }


def test_launch_does_not_reuse_existing_checkpoint(tmp_path):
    (tmp_path / 'checkpoints' / 'candidate').mkdir(parents=True)
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'dataset.jsonl').touch()
    plan = train.build_plan(tmp_path, 'data/dataset.jsonl', 'candidate', 0, '', 0)
    with pytest.raises(FileExistsError, match='output'):
        train.run_training(plan, timeout=3600)


def test_live_launch_mounts_the_recipe_and_records_the_completed_checkpoint(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / 'dataset.jsonl'
    dataset.write_text('{}\n', encoding='utf-8')
    plan = train.build_plan(tmp_path, str(dataset), 'candidate', 1, 'seed=43', 0)
    monkeypatch.setattr(train.shutil, 'disk_usage', lambda _path: SimpleNamespace(free=100 * 1024**3))
    monkeypatch.setattr(train.subprocess, 'run', lambda *args, **kwargs: None)

    def run(job, environment, secrets, *, console):
        assert job.argv == tuple(plan.docker_command())
        assert job.container == 'r3-brev-train-candidate'
        assert job.timeout == 120
        assert train.yaml.safe_load(plan.config.read_text(encoding='utf-8')) == plan.values
        checkpoint = plan.adapter_root / 'checkpoint-1'
        checkpoint.mkdir()
        for name in ('adapter_model.safetensors', 'adapter_config.json', 'trainer_state.json'):
            (checkpoint / name).touch()
        console.write('private log line')
        return 0

    monkeypatch.setattr(train, 'run_streaming', run)
    assert train.run_training(plan, timeout=120) == 0
    summary = json.loads((plan.adapter_root / 'training_summary.json').read_text(encoding='utf-8'))
    assert summary['adapter'] == str(plan.adapter_root / 'checkpoint-1')
    assert summary['overrides'] == ['seed=43']
    assert 'private log line' not in capsys.readouterr().out


@pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ('whitehalo', 'modal')),
    reason='parity needs the CPU-only Modal and WhiteHalo SDKs',
)
@pytest.mark.parametrize('max_steps', [0, 1])
def test_dry_run_diffs_real_modal_command_and_config_without_mutation(tmp_path, capsys, max_steps):
    plan = train.build_plan(tmp_path, 'data/frozen.jsonl', 'candidate-s43', max_steps, 'seed=43,num_train_epochs=2', 0)
    assert train.dry_run(plan, max_steps) == 0
    output = capsys.readouterr().out
    assert 'Brev command and config' in output
    assert 'Modal command and config' in output
    assert 'Diff: empty' in output
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ('whitehalo', 'modal')),
    reason='parity needs the CPU-only Modal and WhiteHalo SDKs',
)
def test_dry_run_surfaces_recipe_drift(tmp_path, capsys):
    plan = train.build_plan(tmp_path, 'data/frozen.jsonl', 'candidate-s43', 0, 'seed=43', 0)
    plan.values['learning_rate'] = 0.005
    assert train.dry_run(plan, 0) == 1
    output = capsys.readouterr().out
    assert '--- Modal' in output
    assert '+++ Brev' in output
    assert '+  learning_rate: 0.005' in output
