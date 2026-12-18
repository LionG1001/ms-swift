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
           "microbatches_per_step": os.environ["QWEN_MICROBATCHES_PER_STEP"],
           "ib": [os.environ["MCCL_IB_DISABLE"], os.environ["NCCL_IB_DISABLE"]],
           "hf_home": os.environ["HF_HOME"]}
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

    def run_script(self, name, *args, **overrides):
        return subprocess.run(
            ['bash', str(PACKAGE / name), *args],
            cwd=self.root,
            env={
                **self.env,
                **overrides
            },
            text=True,
            capture_output=True,
            timeout=12,
        )

    def test_delivery_rejects_missing_dependencies(self):
        for feature, dependency in [('STAGED_RETURN', 'EARLY_EVICT'), ('ROUTE_JOIN', 'ROUTE_IPC'),
                                    ('DOT_PACK', 'JOINT_FA'), ('RESIDUAL', 'WIDE_NORM')]:
            result = self.run_script('launch.sh', MASTER_PORT='29870', **{'QWEN_' + feature: '1'})
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('requires QWEN_' + dependency, result.stderr)
            self.assertFalse(self.exec_file.exists())

    def test_host_passes_microbatch_port_and_read_only_inputs(self):
        result = self.run_script('run_node.sh', PORT='30125', MICRO_BATCH='1', QWEN_MROPE='0')
        self.assertEqual(result.returncode, 0, result.stderr)
        details = json.loads(self.exec_file.read_text())
        args = details['arguments']
        self.assertEqual(args[:2], ['run', '--pull=never'])
        self.assertEqual(details['micro_batch'], '1')
        self.assertIn('MASTER_PORT=30125', args)
        self.assertIn('--device=/dev/infiniband:/dev/infiniband', args)
        self.assertNotIn('MCCL_IB_DISABLE=1', args)
        self.assertNotIn('NCCL_IB_DISABLE=1', args)
        self.assertIn(f"{self.model}:/repro/models/Qwen3-Omni-30B-A3B-Instruct:ro", args)
        self.assertIn(f"{self.fixture}:/repro/fixtures/qwen:ro", args)
        self.assertIn(f"{PACKAGE}:/opt/qwen-omni-mfu:ro", args)
        self.assertIn('QWEN_MROPE', args)

    def test_host_refuses_existing_trial_and_busy_rendezvous_port(self):
        self.write_program('ss', "#!/bin/sh\nprintf 'LISTEN 0 128 0.0.0.0:29870 0.0.0.0:*\\n'\n")
        port = self.run_script('run_node.sh')
        self.assertEqual(port.returncode, 5, port.stderr)
        self.assertFalse(self.exec_file.exists())
        (self.root / 'trials/local_smoke').mkdir(parents=True)
        duplicate = self.run_script('run_node.sh')
        self.assertEqual(duplicate.returncode, 2, duplicate.stderr)
        self.assertIn('Trial already exists', duplicate.stderr)
        self.assertFalse(self.exec_file.exists())

    def test_only_rendezvous_port_is_reserved(self):
        self.write_program('ss', "#!/bin/sh\nprintf 'LISTEN 0 128 0.0.0.0:30170 0.0.0.0:*\\n'\n")
        result = self.run_script('run_node.sh')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_pod_run_uses_native_p2p_without_worker_settings(self):
        result = self.run_script(
            'run_node.sh', '--pod-run', OMPI_COMM_WORLD_RANK='0', MCCL_IB_DISABLE='1', NCCL_IB_DISABLE='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(self.exec_file.read_text())['ib'], ['0', '0'])

    def test_x10000_idle_report_and_busy_guards(self):

        def check(rows, empty=True):
            report = '\n'.join(rows)
            if empty:
                report += '\nNo running processes found'
            self.write_program('mthreads-gmi', f"#!/bin/sh\ncat <<'EOF'\n{report}\nEOF\n")
            return self.run_script('run_node.sh').returncode

        rows = [f'{i} X10000 |00000000:03:00.0 |0%  3MiB(81920MiB)' for i in range(8)]
        self.assertEqual(check(rows), 0)
        self.assertEqual(check([r.replace('|0%', '| 0%').replace('3MiB', '0MiB') for r in rows]), 0)
        self.assertEqual(check(rows[:-1]), 4)
        self.assertEqual(check(rows, empty=False), 4)
        for busy in (rows[0].replace('0%', '10%'), rows[0].replace('3MiB', '4MiB')):
            self.assertEqual(check([busy, *rows[1:]]), 4)

    def test_host_refuses_busy_cards(self):
        self.write_program('mthreads-gmi', "#!/bin/sh\nprintf '0 MTT S5000 1536MiB(2%%)\\n'\n")
        result = self.run_script('run_node.sh')
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertFalse(self.exec_file.exists())

    def test_rank_zero_stages_once_and_uses_recipe_training_arguments(self):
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
                '--decoder_first_pipeline_num_layers': '17',
                '--decoder_last_pipeline_num_layers': '31',
                '--cross_entropy_fusion_impl': 'te',
                '--train_iters': '10',
        }.items():
            self.assertEqual(args.count(option), 1)
            self.assertEqual(args[args.index(option) + 1], expected)
        self.assertEqual(details['mfu'], '500')
        self.assertEqual(details['microbatches_per_step'], '32')
        root = self.root / 'trials/local_smoke'
        self.assertEqual(details['ib'], ['0', '0'])
        self.assertFalse(Path(details['hf_home']).is_relative_to(self.root))
        self.assertIn('pipeline_p2p=ms_swift_world', (root / 'trial.env').read_text())
        self.assertFalse(list((root / 'project/scripts').glob('qwen_*_p2p.py')))
        self.assertTrue((root / 'source.sha256').is_file())
        self.assertFalse((root / 'source.sha256.pending').exists())
        self.assertNotEqual(self.run_script('launch.sh', MASTER_PORT='29870').returncode, 0)

    def test_expert_forward_configuration(self):
        for backend, message in [('unknown', 'must be te or mate'), ('mate', 'requires EP4')]:
            result = self.run_script(
                'launch.sh',
                MASTER_PORT='29870',
                TRIAL=f'bad_{backend}',
                QWEN_EP_FANOUT='0',
                QWEN_EXPERT_FORWARD=backend)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(message, result.stderr)
            self.assertFalse(self.exec_file.exists())

    def test_fanout_requires_compatible_dispatch(self):
        for index, option in enumerate(['MICRO_BATCH', 'QWEN_LOCAL_ROUTE_PACKETS', 'QWEN_COMPACT_PERMUTATION']):
            settings = dict(MICRO_BATCH='2', QWEN_LOCAL_ROUTE_PACKETS='1', QWEN_COMPACT_PERMUTATION='1')
            settings[option] = '1' if option == 'MICRO_BATCH' else '0'
            with self.subTest(option=option):
                result = self.run_script(
                    'launch.sh', MASTER_PORT='29870', TRIAL=f'bad_{index}', QWEN_EP_FANOUT='1', **settings)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn('QWEN_EP_FANOUT requires', result.stderr)
                self.assertFalse(self.exec_file.exists())

    def test_fanout_matches_all_published_rows(self):
        # Reproduce publish_rows and scatter separately, including relay slots
        # in the other EP group. Every source must be reconstructed exactly once.
        rows, direct, stripe = 16384, 8192, 2048
        boxes = [[None] * rows for _ in range(8)]
        for rank in range(8):
            lane = rank % 4
            boxes[rank][:direct] = range(rank * rows, rank * rows + direct)
            for peer in range(4):
                board = (4 if rank < 4 else 0) + peer
                dst = direct + lane * stripe
                src = rank * rows + direct + ((peer + lane) % 4) * stripe
                self.assertEqual(boxes[board][dst:dst + stripe], [None] * stripe)
                boxes[board][dst:dst + stripe] = range(src, src + stripe)

        for rank in range(8):
            first = rank // 4 * 4
            seen = bytearray(4 * rows)
            for position in range(4 * rows):
                src = (position + rank) % 4
                ordinal = position // 4
                row = (ordinal % 16) * (rows // 16) + ordinal // 16
                if row < direct:
                    value = boxes[first + src][row]
                else:
                    section = (row - direct) // stripe
                    board = 4 - first + (section - src) % 4
                    value = boxes[board][src * stripe + row - section * stripe]
                token = src * rows + row
                self.assertEqual(value, first * rows + token)
                seen[token] += 1
            self.assertEqual(seen, bytes([1]) * (4 * rows))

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
