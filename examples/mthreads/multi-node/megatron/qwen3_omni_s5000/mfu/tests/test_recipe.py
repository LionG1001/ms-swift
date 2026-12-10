"""Local checks for the PP2 launcher contract. No Docker host or MUSA device is needed."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]


class RecipeTests(unittest.TestCase):

    def setUp(self):
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.model = self.root / 'models/Qwen3-Omni-30B-A3B-Instruct'
        self.model.mkdir(parents=True)
        (self.model / 'model.safetensors.index.json').write_text('{}\n')
        self.fixture = self.root / 'fixtures/qwen'
        self.fixture.mkdir(parents=True)
        (self.fixture / 'manifest.json').write_text(
            json.dumps({
                'seq_len': 8192,
                'audio_tokens': 7282,
                'audio_frames': 56009,
                'supervised_tokens': 907,
            }))
        (self.fixture / 'train.jsonl').write_text('{}\n')
        self.exec_file = self.root / 'arguments.json'
        self.env = {
            'PATH': f"{self.bin}:{os.environ['PATH']}",
            'HOME': str(self.root),
            'WORK': str(self.root),
            'MODEL_DIR': str(self.model),
            'DATA_DIR': str(self.fixture),
            'TRIAL': 'local_smoke',
            'MASTER_ADDR': '192.0.2.1',
            'NODE_RANK': '0',
            'IMAGE': 'local/test-image',
            'QWEN_ROCE_RAILS': ','.join(f'mlx5_{index}@eth{index}' for index in range(8)),
            'TEST_ARGUMENTS': str(self.exec_file),
            'QWEN_ROOT': str(self.root),
        }
        self.write_program(
            'docker', """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path
details = {"arguments": sys.argv[1:], "micro_batch": os.environ.get("MICRO_BATCH")}
Path(os.environ["TEST_ARGUMENTS"]).write_text(json.dumps(details))
""")
        report = '\n'.join(f"{index} MTT S5000 0MiB(0%)" for index in range(8))
        self.write_program('mthreads-gmi', f"#!/bin/sh\ncat <<'EOF'\n{report}\nNo running processes found\nEOF\n")
        self.write_program('ss', '#!/bin/sh\nexit 0\n')
        self.write_program('python', """#!/bin/sh
if [ "$#" -gt 1 ]; then
    exec /usr/bin/python3 "$@"
fi
cat >/dev/null
""")
        self.write_program(
            'torchrun', """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path
details = {"arguments": sys.argv[1:], "mfu": os.environ["DEVICE_TFLOPS"],
           "mccl_ib_disable": os.environ["MCCL_IB_DISABLE"],
           "microbatches_per_step": os.environ["QWEN_MICROBATCHES_PER_STEP"]}
Path(os.environ["TEST_ARGUMENTS"]).write_text(json.dumps(details))
""")
        self.write_program('python3', """#!/bin/sh
if [ "$1" = "-c" ]; then
    exit 0
fi
exec /usr/bin/python3 "$@"
""")

    def write_program(self, name, content):
        path = self.bin / name
        path.write_text(content)
        path.chmod(0o755)

    def run_script(self, name, **overrides):
        return subprocess.run(
            ['bash', str(PACKAGE / name)],
            cwd=self.root,
            env={
                **self.env,
                **overrides
            },
            text=True,
            capture_output=True,
            timeout=12,
        )

    def test_host_passes_microbatch_port_and_read_only_inputs(self):
        result = self.run_script('run_node.sh', PORT='30125', MICRO_BATCH='1', QWEN_MROPE='0')
        self.assertEqual(result.returncode, 0, result.stderr)
        details = json.loads(self.exec_file.read_text())
        args = details['arguments']
        self.assertEqual(args[:2], ['run', '--pull=never'])
        self.assertEqual(details['micro_batch'], '1')
        self.assertIn('MASTER_PORT=30125', args)
        self.assertIn('--device=/dev/infiniband:/dev/infiniband', args)
        self.assertIn('QWEN_ROCE_RAILS', args)
        self.assertIn(f"{self.model}:/repro/models/Qwen3-Omni-30B-A3B-Instruct:ro", args)
        self.assertIn(f"{self.fixture}:/repro/fixtures/qwen:ro", args)
        self.assertIn(f"{PACKAGE}:/opt/qwen-omni-mfu:ro", args)
        self.assertIn('QWEN_MROPE', args)

    def test_host_refuses_existing_trial_and_reserved_ports(self):
        self.write_program('ss', "#!/bin/sh\nprintf 'LISTEN 0 128 0.0.0.0:30170 0.0.0.0:*\\n'\n")
        port = self.run_script('run_node.sh')
        self.assertEqual(port.returncode, 5, port.stderr)
        self.assertFalse(self.exec_file.exists())
        (self.root / 'trials/local_smoke').mkdir(parents=True)
        duplicate = self.run_script('run_node.sh')
        self.assertEqual(duplicate.returncode, 2, duplicate.stderr)
        self.assertIn('Trial already exists', duplicate.stderr)
        self.assertFalse(self.exec_file.exists())

    def test_host_refuses_busy_cards(self):
        self.write_program('mthreads-gmi', "#!/bin/sh\nprintf '0 MTT S5000 1536MiB(2%%)\\n'\n")
        result = self.run_script('run_node.sh')
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertFalse(self.exec_file.exists())

    def test_entry_points_require_roce_rails(self):
        for entry in ('run_node.sh', 'launch.sh'):
            for rails in ('', 'mlx5_0@eth0'):
                with self.subTest(entry=entry, rails=rails):
                    result = self.run_script(entry, MASTER_PORT='29870', QWEN_ROCE_RAILS=rails)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn('QWEN_ROCE_RAILS requires eight', result.stderr)
        self.assertFalse(self.exec_file.exists())
        self.assertFalse((self.root / 'trials').exists())

    def test_rank_zero_stages_once_and_uses_r74_training_arguments(self):
        result = self.run_script('launch.sh', MASTER_PORT='29870')
        self.assertEqual(result.returncode, 0, result.stderr)
        details = json.loads(self.exec_file.read_text())
        args = details['arguments']
        for option, expected in {
                '--master_port': '29870',
                '--micro_batch_size': '2',
                '--global_batch_size': '512',
                '--expert_model_parallel_size': '4',
                '--pipeline_model_parallel_size': '2',
                '--decoder_first_pipeline_num_layers': '18',
                '--decoder_last_pipeline_num_layers': '30',
                '--cross_entropy_fusion_impl': 'te',
                '--train_iters': '10',
        }.items():
            self.assertEqual(args.count(option), 1)
            self.assertEqual(args[args.index(option) + 1], expected)
        self.assertEqual(details['mfu'], '500')
        self.assertEqual(details['mccl_ib_disable'], '1')
        self.assertEqual(details['microbatches_per_step'], '32')
        root = self.root / 'trials/local_smoke'
        self.assertTrue((root / 'source.sha256').is_file())
        self.assertFalse((root / 'source.sha256.pending').exists())
        self.assertIn('pipeline_transport=roce\n', (root / 'trial.env').read_text())
        self.assertFalse((root / 'project/scripts/qwen_tcp_p2p.py').exists())
        self.assertFalse((root / 'project/scripts/qwen_gloo_p2p.py').exists())
        self.assertNotEqual(self.run_script('launch.sh', MASTER_PORT='29870').returncode, 0)

    def test_rank_one_checks_settings_inputs_and_staged_sources(self):
        self.assertEqual(self.run_script('launch.sh', MASTER_PORT='29870').returncode, 0)
        settings = self.run_script('launch.sh', MASTER_PORT='29870', NODE_RANK='1', MICRO_BATCH='1')
        self.assertIn('Training settings differ', settings.stderr)
        self.assertEqual(settings.returncode, 2)
        supported = self.run_script('launch.sh', MASTER_PORT='29870', NODE_RANK='1')
        self.assertEqual(supported.returncode, 0, supported.stderr)

        train_data = self.fixture / 'train.jsonl'
        original = train_data.read_text()
        train_data.write_text('{"other_input":true}\n')
        data = self.run_script('launch.sh', MASTER_PORT='29870', NODE_RANK='1')
        self.assertEqual(data.returncode, 2)
        self.assertIn('Training settings differ', data.stderr)
        train_data.write_text(original)

        staged = self.root / 'trials/local_smoke/project/scripts/sft_main.py'
        with staged.open('a') as stream:
            stream.write('\n# Bad copy\n')
        invalid = self.run_script('launch.sh', MASTER_PORT='29870', NODE_RANK='1')
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn('sft_main.py: FAILED', invalid.stdout)


if __name__ == '__main__':
    unittest.main()
