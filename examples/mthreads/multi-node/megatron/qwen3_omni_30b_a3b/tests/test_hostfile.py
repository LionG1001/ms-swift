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

    def test_combined_bf16_defaults_on_both_hosts(self):
        result = self.launch('--check')
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = {
            'STEPS': '100',
            'PROFILE': '0',
            'S5000_PROFILE_STEP': '6',
            'S5000_PROFILE_RANKS': '0,8',
            'S5000_PROFILE_TABLE': '0',
            'DEVICE_TFLOPS': '500',
            'MICRO_BATCH': '2',
            'GLOBAL_BATCH': '512',
            'QWEN_CONTINUOUS_BATCH_PREFETCH': '1',
            'QWEN_GC_MODE': 'freeze',
            'QWEN_OPTIMIZER_STATE_PAGING': '1',
            'QWEN_NO_POINTWISE_AUTOTUNE_STAGE': '1',
            'QWEN_MOE_RECOMPUTE_WINDOW': '2',
            'QWEN_MOE_RECOMPUTE_LAYERS': '1',
            'QWEN_AUDIO_CONV_CHUNK_SIZE': '128',
            'QWEN_AUDIO_PACKED_QKV': '1',
            'QWEN_AUDIO_BOUNDARIES': '1',
            'QWEN_AUDIO_STEM_CHECKPOINT': '1',
            'QWEN_AUDIO_STEM_RECOMPUTE_LAYERS': '3',
            'QWEN_AUDIO_STEM_NHWC': '1',
            'QWEN_EARLY_MAP': '1',
            'QWEN_MROPE_BATCH_FIRST': '1',
            'QWEN_FROZEN_VISION_PLACEHOLDER': '1',
            'QWEN_WIDE_NORM': '1',
            'QWEN_ONE_GATHER': '1',
            'QWEN_EDP2_RELAY': '1',
            'QWEN_COUNTS_FIRST': '1',
            'QWEN_VERIFY_GATHER': '0',
            'QWEN_AUDIO_FIRST_GELU_NHWC': 'lookup',
            'QWEN_HEAD_EXPERT_RECOMPUTE_LAYERS': '3',
            'QWEN_FIRST_STAGE_LAYERS': '17',
            'QWEN_LAST_STAGE_LAYERS': '31',
            'QWEN_CPU_PIN': '1',
            'QWEN_SKIP_RANK1_SYNC': '1',
            'QWEN_EXPERT_PLACEMENT': '1',
            'QWEN_PERMUTE_PREFIX': '1',
            'QWEN_EP_FANOUT': '1',
            'QWEN_COMPACT_PERMUTATION': '1',
            'QWEN_LOCAL_ROUTE_PACKETS': '1',
            'QWEN_MATE_WGRAD': '1',
            'QWEN_MATE_DEFER_WGRAD_ORDER': '1',
            'QWEN_MATE_DGRAD': '1',
            'QWEN_EXPERT_FORWARD': 'mate',
            'QWEN_TE_SMALL_EXPERTS': '1',
            'QWEN_ATTENTION_BHSD': '1',
            'QWEN_PACKED_ROTARY': '1',
            'QWEN_PREPACK': '1',
            'QWEN_FIRST_CONV_NHWC': '1',
            'QWEN_FORWARD_SPLITS': '1',
            'QWEN_ROUTE_IPC': '1',
            'QWEN_SELF_ROWS': '1',
            'QWEN_PUSH_ROWS': '1',
            'QWEN_SLOT_BALANCE': '1',
            'QWEN_PROMOTE_WARMUP': '1',
            'QWEN_JOINT_FA': '1',
            'QWEN_DOT_PACK': '1',
            'QWEN_RESIDUAL': '1',
            'QWEN_EARLY_EVICT': '1',
            'QWEN_STAGED_RETURN': '1',
            'QWEN_ROUTE_JOIN': '1',
            'QWEN_FOLD_RESIDUAL': '1',
            'QWEN_EP_SUM_BLOCKS': '192',
            'QWEN_SKIP_EMPTY_FOLD': '1',
            'QWEN_LAST_COMPACT': '1',
            'QWEN_LAST_SPARSE_BWD': '1',
            'QWEN_CHECK_SMALL_EXPERTS': '0',
            'QWEN_VERIFY_WARMUP': '0',
            'QWEN_CROSS_ENTROPY_IMPL': 'te',
            'QWEN_WEIGHTED_SWIGLU': '1',
            'QWEN_FC2_REPLAY': '1',
            'QWEN_FLASH_DIRECT_OUTPUT': '1',
            'QWEN_FLASH_DIRECT_BWD': '1',
            'QWEN_MROPE': '1',
            'QWEN_MROPE_PAIRED': '1',
            'QWEN_MROPE_PAIRED_BLOCK': '2048',
            'QWEN_LM_HEAD_CPU_POSITIONS': '1',
            'QWEN_NO_COREATTN_RECOMP': '1',
            'QWEN_NO_COREATTN_STAGE': '0,1',
            'MCCL_SOCKET_IFNAME': 'bond0',
        }
        checks = self.calls()
        self.assertEqual(len(checks), 2)
        for call in checks:
            self.assertEqual({k: call['settings'][k] for k in expected}, expected)

    def test_opt_in_warmup_checks(self):
        result = self.launch('--check', QWEN_VERIFY_WARMUP='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.calls()), 2)
        for call in self.calls():
            self.assertEqual(call['settings']['QWEN_VERIFY_WARMUP'], '1')
            self.assertEqual(call['settings']['QWEN_CHECK_SMALL_EXPERTS'], '128')

    def test_disabled_warmup_overrides_stale_expert_limit(self):
        result = self.launch('--check', QWEN_VERIFY_WARMUP='0', QWEN_CHECK_SMALL_EXPERTS='128')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.calls()), 2)
        for call in self.calls():
            self.assertEqual(call['settings']['QWEN_CHECK_SMALL_EXPERTS'], '0')
            for feature in ('TE_SMALL_EXPERTS', 'PROMOTE_WARMUP', 'JOINT_FA', 'SLOT_BALANCE', 'STAGED_RETURN'):
                self.assertEqual(call['settings']['QWEN_' + feature], '1')

    def test_reject_invalid_warmup_flag(self):
        result = self.launch('--dry-run', QWEN_VERIFY_WARMUP='2')
        self.assertEqual(result.returncode, 2)
        self.assertIn('QWEN_VERIFY_WARMUP', result.stderr)

    def test_disable_combined_defaults(self):
        result = self.launch('--check', OMNI_BF16_DELIVERY='0')
        self.assertEqual(result.returncode, 0, result.stderr)
        for call in self.calls():
            settings = call['settings']
            self.assertEqual(settings['QWEN_EXPERT_FORWARD'], 'te')
            self.assertEqual(settings['QWEN_EP_SUM_BLOCKS'], '480')
            for name in ('LAST_COMPACT', 'LAST_SPARSE_BWD', 'ROUTE_JOIN', 'FOLD_RESIDUAL', 'EDP2_RELAY', 'PREPACK'):
                self.assertEqual(settings['QWEN_' + name], '0')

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
