"""Exercise rank ordering, configuration forwarding and cleanup with a fake SSH transport."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]

MOCK_SSH = '''#!/usr/bin/env python3
import json
import os
import subprocess
import sys

host = sys.argv[-2]
parsed = subprocess.check_output(['bash', '-c', 'set -- ' + sys.argv[-1] + '\\nprintf "%s\\\\0" "$@"'])
args = parsed.decode().rstrip('\\0').split('\\0')
if args[0] == 'bash' and 'docker stop' not in args[2]:
    sys.exit(subprocess.call(args))

event = {'host': host, 'operation': args[0]}
if args[0] == 'env':
    event['operation'] = 'check' if args[-1] == '--check' else 'start'
    event['settings'] = dict(arg.split('=', 1) for arg in args[1:args.index('bash')])
elif args[:2] == ['docker', 'wait']:
    event['operation'] = 'wait'
elif args[0] == 'bash':
    event['operation'] = 'stop'
    event['trial'], event['rank'] = args[-2:]

with open(os.environ['CALLS'], 'a', encoding='utf-8') as calls:
    calls.write(json.dumps(event) + '\\n')

if event['operation'] == 'start':
    print('a' * 64 if host.endswith('.10') else 'b' * 64)
elif event['operation'] == 'wait':
    print('7' if host.endswith('.11') and os.environ.get('FAIL_RANK_ONE') == '1' else '0')
'''


class HostfileTests(unittest.TestCase):

    def setUp(self):
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        launcher = self.root / 'ssh'
        launcher.write_text(MOCK_SSH)
        launcher.chmod(0o755)
        self.hostfile = self.root / 'hosts'
        self.hostfile.write_text('# rank 0 first\n192.0.2.10 slots=8\n\n192.0.2.11 slots=8 # tail\n')
        self.calls_file = self.root / 'calls.jsonl'
        self.settings = {
            'PATH': f"{self.root}:{os.environ['PATH']}",
            'HOME': str(self.root),
            'WORK': str(self.root / 'shared path'),
            'CONTROL_DIR': str(self.root / 'controller'),
            'CALLS': str(self.calls_file),
        }

    def launch(self, *options, **overrides):
        return subprocess.run(
            ['bash', str(PACKAGE / 'launch_hosts.sh'), *options,
             str(self.hostfile)],
            env={
                **self.settings,
                **overrides
            },
            capture_output=True,
            text=True,
            timeout=10,
        )

    def calls(self):
        return [json.loads(line) for line in self.calls_file.read_text().splitlines()]

    def test_split_reuse_follows_recipe(self):
        result = self.launch('--check')
        self.assertEqual(result.returncode, 0, result.stderr)
        for call in self.calls():
            self.assertNotIn('QWEN_MATE_REUSE_SPLITS', call['settings'])

    def test_dry_run_and_invalid_hostfile_do_not_connect(self):
        result = self.launch('--dry-run')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('PP2 split: 17/31', result.stdout)
        self.assertIn('P2P: ms-swift WORLD', result.stdout)
        self.assertNotIn('worker ports', result.stdout)
        self.hostfile.write_text('localhost slots=8\nlocalhost slots=8\n')
        self.assertNotEqual(self.launch('--dry-run').returncode, 0)
        self.assertFalse(self.calls_file.exists())

    def test_launch_preserves_recipe_and_starts_rank_one_first(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        checks = [call for call in self.calls() if call['operation'] == 'check']
        starts = [call for call in self.calls() if call['operation'] == 'start']
        self.assertEqual([call['host'] for call in checks], ['192.0.2.10', '192.0.2.11'])
        self.assertEqual([call['settings']['NODE_RANK'] for call in starts], ['1', '0'])
        for settings in [call['settings'] for call in starts]:
            self.assertEqual(settings['MASTER_ADDR'], '192.0.2.10')
            self.assertEqual(settings['DEVICE_TFLOPS'], '500')
            self.assertIn('MCCL_SOCKET_IFNAME', settings)
            self.assertFalse(any(k.startswith(('QWEN_ROCE_', 'QWEN_TCP_', 'QWEN_GLOO_')) for k in settings))
            self.assertEqual(settings['GLOBAL_BATCH'], '512')
            self.assertEqual(settings['STEPS'], '100')
            self.assertEqual(settings['PROFILE'], '0')
            self.assertEqual(settings['QWEN_FIRST_STAGE_LAYERS'], '17')
            self.assertEqual(settings['QWEN_LAST_STAGE_LAYERS'], '31')
            self.assertEqual(settings['QWEN_COMPACT_PERMUTATION'], '1')
            self.assertNotIn('QWEN_PHYSICAL_EP', settings)
            self.assertEqual(settings['QWEN_LOCAL_ROUTE_PACKETS'], '1')
            self.assertNotIn('QWEN_EP_FOLD', settings)
            self.assertEqual(settings['RUN_TIMEOUT_SECONDS'], '11200')
            self.assertEqual(settings['WORK'], self.settings['WORK'])
        self.assertEqual(starts[0]['settings']['TRIAL'], starts[1]['settings']['TRIAL'])

    def test_fanout_follows_supported_host_recipe(self):
        cases = [({}, '1'), (dict(MICRO_BATCH='1'), '0'), (dict(QWEN_LOCAL_ROUTE_PACKETS='0'), '0'),
                 (dict(QWEN_COMPACT_PERMUTATION='0'), '0'), (dict(QWEN_EP_FANOUT='0'), '0')]
        for options, value in cases:
            with self.subTest(options=options):
                result = self.launch('--check', **options)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual([c['settings']['QWEN_EP_FANOUT'] for c in self.calls()], [value, value])
                self.calls_file.unlink()

    def test_pod_hostfile_and_preflight_gate(self):
        self.hostfile.write_text('192.0.2.11\n192.0.2.10 slots=8\n')
        mpi = self.root / 'mpirun'
        mpi.write_text("""#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path
args = sys.argv
hostfile = Path(args[args.index('--hostfile') + 1])
with open(os.environ['CALLS'], 'a') as stream:
    print(json.dumps([hostfile.read_text(), args[-1], os.environ['MASTER_ADDR'], os.environ['STEPS']]), file=stream)
sys.exit(4 if os.environ.get('BUSY') and args[-1] == '--pod-check' else 0)
""")
        mpi.chmod(0o755)
        result = self.launch(KUBERNETES_SERVICE_HOST='127.0.0.1', BUSY='1')
        self.assertEqual(result.returncode, 4, result.stderr)
        result = self.launch(LAUNCH_BACKEND='pod')
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertEqual([c[1] for c in calls], ['--pod-check', '--pod-check', '--pod-run'])
        for hosts, _, master, steps in calls:
            self.assertEqual(hosts, '192.0.2.11 slots=1\n192.0.2.10 slots=1\n')
            self.assertEqual((master, steps), ('192.0.2.11', '100'))

    def test_flat_qk_uses_recipe(self):
        result = self.launch('--check')
        self.assertEqual(result.returncode, 0, result.stderr)
        for call in self.calls():
            self.assertNotIn('QWEN_FLAT_QK_BACKWARD', call['settings'])

    def test_failure_requests_stop_for_this_trial(self):
        result = self.launch(FAIL_RANK_ONE='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Rank 1 exited with status 7', result.stderr)
        calls = self.calls()
        trial = next(c['settings']['TRIAL'] for c in calls if c['operation'] == 'start')
        stops = [c for c in calls if c['operation'] == 'stop']
        self.assertEqual([(c['rank'], c['trial']) for c in stops], [('1', trial), ('0', trial)])


if __name__ == '__main__':
    unittest.main()
