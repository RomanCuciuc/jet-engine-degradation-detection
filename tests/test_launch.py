"""Workflow boundaries: reuse saved artifacts and protect existing experiments."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import launch


class LaunchTests(unittest.TestCase):
    def test_training_commands_preserve_selected_model_profile(self):
        profile = json.loads((launch.ROOT / 'configs/selected_models.json').read_text())
        commands = launch.training_commands('new-run', Path('prepared'), profile)
        self.assertEqual(len(commands), 6)
        self.assertEqual({(Path(c[2]).stem, c[c.index('--horizons')+1]) for c in commands},
                         {(f'train_{model}', str(h)) for model in ('xgboost', 'lstm') for h in (20, 30, 50)})
        manifest = launch.ROOT / 'models/best-repeat-cpu/frozen_manifest.json'
        if not manifest.exists():
            return
        reference = json.loads(manifest.read_text())['models']
        parameter_names = {'estimators': 'n_estimators', 'max-depth': 'max_depth',
                           'reg-lambda': 'reg_lambda', 'learning-rate': 'learning_rate',
                           'epochs': 'epochs', 'hidden-size': 'hidden_size',
                           'batch-size': 'batch_size', 'min-delta': 'min_delta'}
        for item, command in zip(profile['models'], commands):
            prior = next(m for m in reference if m['model']==item['model'] and m['horizon']==item['horizon'])
            for option, value in item['options'].items():
                self.assertEqual(value, prior['parameters'][parameter_names[option]])
            self.assertEqual('--plateau-scheduler' in command, prior['scheduler'] is not None)

    def test_saved_run_reuses_evaluation_without_training(self):
        with tempfile.TemporaryDirectory(dir=launch.ROOT) as temporary:
            root = Path(temporary)
            (root / 'results/evaluations/saved').mkdir(parents=True)
            (root / 'configs').mkdir()
            (root / 'configs/selected_models.json').write_text('{"models": []}')
            with patch.object(launch, 'ROOT', root), patch('setup_project.check'), \
                 patch.object(launch, 'validate_models') as models, \
                 patch.object(launch, 'validate_results') as results, \
                 patch.object(launch.subprocess, 'run') as child, \
                 patch.object(launch, 'dashboard') as ui:
                launch.main(['run', '--run-name', 'saved', '--no-ui'])
            child.assert_not_called()
            ui.assert_not_called()
            models.assert_called_once_with(root / 'models/saved')
            self.assertEqual(results.call_count, 2)
            self.assertEqual(json.loads((root/'results/launch_state.json').read_text())['run_name'], 'saved')
            self.assertFalse(list((root/'models').glob('*.lock')))

    def test_training_rejects_existing_run_without_writing(self):
        with tempfile.TemporaryDirectory(dir=launch.ROOT) as temporary:
            root = Path(temporary)
            (root / 'models/existing').mkdir(parents=True)
            (root / 'configs').mkdir()
            (root / 'configs/selected_models.json').write_text('{"models": []}')
            with patch.object(launch, 'ROOT', root), patch('setup_project.check'), \
                 patch.object(launch.subprocess, 'run') as child:
                with self.assertRaises(SystemExit) as raised:
                    launch.main(['train', '--run-name', 'existing', '--no-ui'])
                self.assertEqual(raised.exception.code, 1)
                child.assert_not_called()

    def test_missing_models_fail_without_starting_training(self):
        with patch.object(launch.subprocess, 'run') as child:
            with self.assertRaises(SystemExit) as raised:
                launch.main(['run', '--run-name', 'missing-launch-test-run', '--no-ui'])
            self.assertEqual(raised.exception.code, 1)
            child.assert_not_called()

    def test_missing_smoke_evaluation_keeps_verification_label(self):
        with tempfile.TemporaryDirectory(dir=launch.ROOT) as temporary:
            root = Path(temporary)
            (root / 'results').mkdir()
            (root / 'configs').mkdir()
            (root / 'configs/selected_models.json').write_text('{"models": []}')
            with patch.object(launch, 'ROOT', root), patch('setup_project.check'), \
                 patch.object(launch, 'validate_models'), patch.object(launch, 'validate_results'), \
                 patch.object(launch.subprocess, 'run') as child:
                launch.main(['run', '--run-name', 'custom-smoke', '--no-ui'])
            command = child.call_args.args[0]
            self.assertEqual(Path(command[2]).name, 'evaluate.py')
            self.assertEqual(command[command.index('--run-kind')+1], 'verification')
            child.assert_called_once()


if __name__ == '__main__':
    unittest.main()
