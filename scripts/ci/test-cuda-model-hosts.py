"""Exercise the workflow's model process loop without a CUDA device (requires PyYAML and pwsh)."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = yaml.safe_load((ROOT / '.github/workflows/gpu-cuda-selfhosted.yml').read_text())
STEPS = next(iter(WORKFLOW['jobs'].values()))['steps']
MODEL_STEP = next(s['run'] for s in STEPS if s.get('name', '').startswith('AiDotNet model families'))
LOOP = MODEL_STEP[MODEL_STEP.index('$modelDeadline ='):]
LOOP = re.sub(r'\$\{\{.*?\}\}', 'test-temp', LOOP)


class ModelHosts(unittest.TestCase):
    def run_loop(self, scenario):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / 'calls.jsonl'
            script = Path(folder) / 'run.ps1'
            prefix = r'''
$ErrorActionPreference = 'Stop'
$env:MODEL_FAMILIES = 'mlp,cnn,densenet121'
$script:clockCalls = 0
function Get-Date {
  $script:clockCalls++
  $minutes = if ($env:SCENARIO -eq 'expired' -and $script:clockCalls -gt 1) { 21 } else { $script:clockCalls }
  [datetime]::new(2026, 1, 1).AddMinutes($minutes)
}
function Start-Process {
  param($FilePath, $ArgumentList, [switch]$NoNewWindow, [switch]$PassThru)
  @{args=$ArgumentList} | ConvertTo-Json -Compress | Add-Content $env:CALL_LOG
  $code = if ($env:SCENARIO -eq 'failure') { 7 } else { 0 }
  $process = [pscustomobject]@{Handle=1; Id=123; ExitCode=$code}
  $process | Add-Member ScriptMethod WaitForExit {
    param($milliseconds)
    if ($milliseconds -le 0 -or $milliseconds -gt 1200000) { throw 'Invalid watchdog budget' }
    return $true
  }
  return $process
}
'''
            script.write_text(prefix + LOOP)
            env = dict(os.environ, SCENARIO=scenario, CALL_LOG=str(log))
            result = subprocess.run(['pwsh', '-NoProfile', '-File', str(script)],
                                    env=env, capture_output=True, text=True, timeout=30)
            calls = [json.loads(line)['args'] for line in log.read_text().splitlines()] if log.exists() else []
            return result, calls

    def test_fresh_process_per_family_and_reuse_build(self):
        result, calls = self.run_loop('success')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(calls), 3)
        for model, args in zip(('mlp', 'cnn', 'densenet121'), calls):
            self.assertIn(f'--models {model} --device cuda', args)
            self.assertIn(f'aidotnet-cuda-{model}.json', args)
            self.assertIn('--batch-size 64', args)
        build = next(step for step in STEPS if step.get('name') == 'Build AiDotNet against this checkout')
        self.assertIn('dotnet build aidn/benchmarks/AiDotNet.PyTorchParity', build['run'])
        self.assertLess(STEPS.index(build), next(i for i, step in enumerate(STEPS) if step.get('run') == MODEL_STEP))
        self.assertTrue(all('--no-build' in args for args in calls))

    def test_pr_shards_partition_the_nightly_lane(self):
        job = WORKFLOW['jobs']['cuda']
        expression = job['strategy']['matrix']['include']
        matrix = json.loads(re.search(r"== 'pull_request' && '([^']+)'", expression)[1])
        self.assertCountEqual(matrix, [{'arch': 'pr-models'}, {'arch': 'pr', 'shard': 'directgpu'},
                                       {'arch': 'pr', 'shard': 'rest'}])
        self.assertFalse(job['strategy']['fail-fast'])
        gate = WORKFLOW['jobs']['cuda-pr-gate']
        self.assertEqual(gate['needs'], 'cuda')
        self.assertIn('always()', gate['if'])
        self.assertNotIn('!cancelled()', gate['if'])
        self.assertEqual(gate['steps'][0]['if'], 'always()')
        self.assertEqual(gate['steps'][0]['run'], 'test "${{ needs.cuda.result }}" = success')
        interop = next(s for s in STEPS if s.get('name', '').startswith('Embedded torch interop'))
        self.assertIn("matrix.shard != 'directgpu'", interop['if'])
        self.assertIn("matrix.arch != 'pr-models'", interop['if'])
        for step in STEPS:
            if step.get('uses', '').startswith('actions/upload-artifact@'):
                self.assertIn('matrix.shard', step['with']['name'])

        # Run the actual PowerShell selection for both test execution and TRX validation.
        suite = next(s['run'] for s in STEPS if s.get('name', '').startswith('GPU suites ('))
        gate = next(s['run'] for s in STEPS if s.get('name') == 'Fail on unexplained skips')
        def select(script, start):
            snippet = script[script.index(start):script.index('if ($env:SUITE_FILTER)')]
            return re.sub(r'\$\{\{.*?\}\}', 'sm86', snippet)
        program = """
        $ErrorActionPreference = 'Stop'
        $env:CUDA_LANE_FILTER = '(FullyQualifiedName~Example)'
        foreach ($shard in 'all','directgpu','rest') {
            $env:CUDA_SHARD = $shard
        """ + select(suite, '$filter =') + """
            $run = $parts
        """ + select(gate, '$parts =') + """
            @{shard=$shard; run=$run; checked=@($parts.Trx)} | ConvertTo-Json -Compress -Depth 4
        }
        """
        result = subprocess.run(['pwsh', '-NoProfile', '-Command', program], check=True, text=True, capture_output=True)
        all_parts, direct, rest = map(json.loads, result.stdout.splitlines())
        self.assertEqual(direct['run'] + rest['run'], all_parts['run'])
        self.assertEqual(direct['checked'] + rest['checked'], all_parts['checked'])
        self.assertEqual(direct['checked'], ['cuda.trx'])
        self.assertEqual(rest['checked'], ['cuda-rest.trx', 'cuda-torch-interop.trx'])
        for part, operator in [(direct, '~'), (rest, '!~')]:
            self.assertEqual(len(part['run']), 1)
            self.assertEqual(part['run'][0]['Trx'], part['checked'][0])
            self.assertEqual(part['run'][0]['Filter'], '(FullyQualifiedName~Example)'
                             '&FullyQualifiedName!~.DLPackTorchInteropTests.'
                             f'&FullyQualifiedName{operator}Engines.DirectGpu')

    def test_model_failure_fails_the_step(self):
        result, calls = self.run_loop('failure')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(calls), 1)

    def test_expired_shared_deadline_does_not_launch_another_host(self):
        result, calls = self.run_loop('expired')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])

    def test_powershell_steps_parse(self):
        with tempfile.TemporaryDirectory() as folder:
            for index, step in enumerate(STEPS):
                if 'run' in step:
                    Path(folder, f'{index}.ps1').write_text(
                        re.sub(r'\$\{\{.*?\}\}', 'placeholder', step['run']))
            parser = Path(folder, 'parse.ps1')
            parser.write_text('''
$failed = $false
Get-ChildItem $PSScriptRoot -Filter *.ps1 | ForEach-Object {
  $tokens = $null; $errors = $null
  $null = [System.Management.Automation.Language.Parser]::ParseFile($_.FullName, [ref]$tokens, [ref]$errors)
  if ($errors.Count) { $errors | Out-String | Write-Output; $failed = $true }
}
if ($failed) { exit 1 }
''')
            result = subprocess.run(['pwsh', '-NoProfile', '-File', str(parser)],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
