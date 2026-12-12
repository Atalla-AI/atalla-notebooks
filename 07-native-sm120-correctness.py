import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import os
    import sys
    import json
    import re
    import shutil
    import hashlib
    import platform
    import subprocess
    import tempfile
    import zipfile
    import importlib.metadata as md
    import xml.etree.ElementTree as ET
    from pathlib import Path


    return (
        ET,
        Path,
        hashlib,
        json,
        md,
        os,
        platform,
        re,
        shutil,
        subprocess,
        sys,
        tempfile,
        zipfile,
    )


@app.cell
def _(Path, json, os, subprocess, sys, tempfile):
    # %%
    # Run separately from notebook 06. All RAPIDS packages are resolved together.
    # Isolated Python environment avoids changing molab's managed dependencies.

    RAPIDS_PACKAGES = [
        'cudf-cu13==26.8.*',
        'rmm-cu13==26.8.*',
        'cudf-polars-cu13==26.8.*',
        'dask-cudf-cu13==26.8.*',
        'cuml-cu13==26.8.*',
        'cugraph-cu13==26.8.*',
        'cupy-cuda13x==14.1.1',
    ]
    assert sys.version_info[:2] == (3, 13), 'Python 3.13 required'
    root = Path(tempfile.mkdtemp(prefix='atalla-rapids-26.08-')).resolve()
    env_dir = root / 'venv'
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONHOME', 'PIP_TARGET', 'PIP_PREFIX', 'PIP_USER'):
        env.pop(key, None)
    # %%
    subprocess.run([sys.executable, '-m', 'venv', str(env_dir)], env=env, check=True)
    python = env_dir / 'bin' / 'python'
    base = [str(python), '-m', 'pip', 'install', '--no-cache-dir', '--extra-index-url', 'https://pypi.nvidia.com']
    subprocess.run(base + ['--dry-run', '--report', str(root/'resolution.json')] + RAPIDS_PACKAGES, env=env, check=True)
    subprocess.run(base + RAPIDS_PACKAGES, env=env, check=True)
    subprocess.run([str(python), '-m', 'pip', 'check'], env=env, check=True)
    with (root/'requirements-resolved.txt').open('w') as f:
        subprocess.run([str(python), '-m', 'pip', 'freeze'], env=env, stdout=f, check=True)
    # %%
    probes = {
        'cupy': 'import cupy as c; assert int(c.arange(10).sum()) == 45; c.cuda.runtime.deviceSynchronize()',
        'cudf': 'import cudf; assert int(cudf.Series([1,2,3]).sum()) == 6',
        'rmm': 'import rmm; b=rmm.DeviceBuffer(size=1024)',
        'cudf_polars': 'import polars as p; assert p.LazyFrame({"x":[1,2,3]}).select(p.col("x").sum()).collect(engine=p.GPUEngine(raise_on_fail=True)).item() == 6',
        'dask_cudf': 'import cudf,dask_cudf; assert int(dask_cudf.from_cudf(cudf.DataFrame({"x":[1,2,3]}),npartitions=2).x.sum().compute()) == 6',
        'cuml': 'import cupy as c; from cuml.cluster import KMeans; x=c.asarray([[0.,0.],[0.,1.],[9.,9.],[9.,8.]],dtype=c.float32); assert len(KMeans(n_clusters=2,random_state=0).fit_predict(x)) == 4',
        'cugraph': 'import cudf,cugraph; g=cugraph.Graph(); g.from_cudf_edgelist(cudf.DataFrame({"src":[0,1],"dst":[1,2]}),source="src",destination="dst"); assert len(cugraph.pagerank(g)) == 3',
    }
    results = {}
    for name, code in probes.items():
        result = subprocess.run([str(python), '-c', code], env=env, capture_output=True, text=True, timeout=600)
        results[name] = {'ok': result.returncode == 0, 'stdout': result.stdout, 'stderr': result.stderr}
        print(name, 'PASS' if results[name]['ok'] else 'FAIL', result.stderr, flush=True)

    (root/'gpu-validation.json').write_text(json.dumps(results, indent=2))
    print('RAPIDS Python:', python)
    print('Evidence directory:', root)
    print('Final status:', 'PASS' if all(x['ok'] for x in results.values()) else 'GPU_VALIDATION_FAILED')


@app.cell
def _(
    ET,
    Path,
    hashlib,
    json,
    md,
    os,
    platform,
    re,
    shutil,
    subprocess,
    sys,
    tempfile,
    zipfile,
):
    # %%
    NOTEBOOK = '07-native-sm120-correctness'
    COMMIT = '9dc802321d5b00702eeece94946d6df67cc3e11b'
    REPOSITORY = 'https://github.com/Atalla-AI/atalla-cuda'


    def correctness():
        root = Path(os.environ.get('ATALLA_OUTPUT_DIR', 'atalla-output')).resolve() / NOTEBOOK
        root.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix='run-', dir=root))
        env = os.environ.copy()
        for key in ('PYTHONOPTIMIZE', 'PYTEST_ADDOPTS', 'PYTEST_PLUGINS', 'PYTHONHOME', 'PYTHONPATH', 'ATALLA_CUDA_LIBRARY', 'ATALLA_CPU_REFERENCE_LIBRARY', 'ATALLA_GPU_TESTS', 'PIP_TARGET', 'PIP_PREFIX', 'PIP_USER'):
            env.pop(key, None)
        env.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PYTHONNOUSERSITE='1', GIT_TERMINAL_PROMPT='0')
        report = {'notebook': NOTEBOOK, 'commit': COMMIT, 'python': platform.python_version(),
                  'glibc': platform.libc_ver(), 'status': 'PREFLIGHT_FAILED',
                  'release_status': 'UNVALIDATED', 'build_status': 'NOT_RUN', 'steps': {}}
        xml = work / 'pytest-results.xml'
        suite_xmls = []
        repo = work / 'atalla-cuda'
        lib = repo / 'build-sm120/libatalla_cuda.so'
        cpu = repo / 'build-sm120/libatalla_cpu_reference.so'
        exported = []

        def run(label, *args, cwd=None, timeout=1800, required=True, custom_env=None):
            print(f'Running {label}...', flush=True)
            try:
                p = subprocess.run([str(a) for a in args], cwd=cwd, env=custom_env or env,
                                   capture_output=True, text=True, errors='replace', timeout=timeout)
                result = dict(ok=p.returncode == 0, code=p.returncode, stdout=p.stdout, stderr=p.stderr)
            except (OSError, subprocess.TimeoutExpired) as exc:
                def decode(x):
                    return x.decode(errors='replace') if isinstance(x, bytes) else str(x or '')
                result = dict(ok=False, code=None, error=str(exc), stdout=decode(getattr(exc,'stdout',None)), stderr=decode(getattr(exc,'stderr',None)))
            report['steps'][label] = result
            print(f'{label}: {"OK" if result["ok"] else "FAILED"}', flush=True)
            if required and not result['ok']:
                raise RuntimeError(f'{label}: '+ (result.get('stderr') or result.get('error') or result['stdout'])[-2500:])
            return result

        def prepend(key, *paths):
            env[key] = os.pathsep.join([str(p) for p in paths] + ([env[key]] if env.get(key) else []))

        def find(exe, dist=None):
            found = shutil.which(exe, path=env.get('PATH'))
            if found:
                return Path(found).absolute()
            if dist:
                try:
                    d = md.distribution(dist)
                    for f in d.files or []:
                        p = Path(d.locate_file(f))
                        if p.name == exe and p.is_file() and os.access(p, os.X_OK):
                            return p.absolute()
                except md.PackageNotFoundError:
                    pass
            for base in (Path(sys.prefix), Path(sys.base_prefix), Path('/usr/local/cuda'), *Path('/usr/local').glob('cuda-*')):
                for p in (base/'bin'/exe, base/'lib/python3.13/site-packages/nvidia/cu13/bin'/exe):
                    if p.is_file() and os.access(p, os.X_OK):
                        return p.absolute()
            return None

        def install(label, target, *packages):
            run(label, sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '--ignore-installed',
                '--extra-index-url=https://pypi.nvidia.com', '--target', target, *packages, timeout=2400)

        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        try:
            if sys.version_info[:2] != (3, 13):
                raise RuntimeError('Python 3.13 required')
            gpu = run('gpu', 'nvidia-smi', '--query-gpu=name,driver_version,compute_cap,memory.total', '--format=csv,noheader')['stdout']
            if not any(len(r.split(',')) >= 4 and r.split(',')[2].strip() == '12.0' for r in gpu.splitlines()):
                raise RuntimeError('No compute capability 12.0 GPU found')
            run('managed_pip_check', sys.executable, '-m', 'pip', 'check', required=False)
            report['status'] = 'DEPENDENCY_SETUP_FAILED'
            # Explicitly install into a private directory: notebook 06 PATH changes are not inherited.
            tools = work / 'tools'
            install('build_tools', tools, 'cmake==4.5.1', 'ninja==1.13.2')
            prepend('PATH', tools/'bin')
            prepend('PYTHONPATH', tools)
            nvcc = find('nvcc', 'nvidia-cuda-nvcc')
            dump = find('cuobjdump', 'nvidia-cuda-cuobjdump')
            if not nvcc:
                target = work/'compiler'
                install('install_nvcc', target, 'nvidia-cuda-nvcc==13.4.92')
                nvcc = next((p for p in target.rglob('nvcc') if p.is_file() and os.access(p, os.X_OK)), None)
            if not dump:
                target = work/'inspect'
                install('install_cuobjdump', target, 'nvidia-cuda-cuobjdump==13.4.92')
                dump = next((p for p in target.rglob('cuobjdump') if p.is_file() and os.access(p, os.X_OK)), None)
            if not nvcc or not dump:
                raise RuntimeError('CUDA tools missing')
            prepend('PATH', nvcc.parent, dump.parent)
            env.update(CUDACXX=str(nvcc), CUDA_HOME=str(nvcc.parent.parent), CUDA_PATH=str(nvcc.parent.parent),
                       CMAKE_GENERATOR='Ninja', CMAKE_BUILD_PARALLEL_LEVEL='4')
            for exe in ('git', 'bash', 'cmake', 'ninja', 'g++', 'readelf'):
                run('tool_'+exe, exe, '--version')
            run('nvcc', nvcc, '--version')
            run('cuobjdump', dump, '--version')
            deps = work/'test-deps'
            install('test_dependencies', deps, 'cupy-cuda13x==14.2.0', 'numpy==2.5.5', 'pytest==9.1.1')
            prepend('PYTHONPATH', deps)
            run('pytest_version', sys.executable, '-m', 'pytest', '--version')
            run('cupy_gpu', sys.executable, '-c', 'import cupy as c,numpy as n; print(c.__version__,c.__file__,n.__version__); assert str(c.cuda.Device().compute_capability)=="120"; assert int(c.arange(10).sum())==45; c.cuda.runtime.deviceSynchronize()')
            report['status'] = 'SOURCE_FAILED'
            run('clone', 'git', 'clone', '--quiet', REPOSITORY, repo)
            run('checkout', 'git', 'checkout', '--detach', COMMIT, cwd=repo)
            if run('revision', 'git', 'rev-parse', 'HEAD', cwd=repo)['stdout'].strip() != COMMIT:
                raise RuntimeError('Commit mismatch')
            report['status'] = 'BUILD_FAILED'
            report['build_status'] = 'FAILED'
            run('build', 'bash', repo/'scripts/build_sm120.sh', cwd=repo)
            if not lib.is_file() or not cpu.is_file():
                raise RuntimeError('GPU or CPU reference shared library missing')
            report['build_status'] = 'PASS'
            report['library_sha256'] = digest(lib)
            report['cpu_reference_sha256'] = digest(cpu)
            report['status'] = 'BINARY_INSPECTION_FAILED'
            elf = run('device_code', dump, '--list-elf', lib)['stdout']
            if not re.search(r'\bsm_120\b', elf):
                raise RuntimeError('Native SM120 cubin missing')
            run('abi_symbols', 'readelf', '--version-info', lib)
            run('ldd', 'ldd', lib, required=False)
            report['status'] = 'SMOKE_FAILED'
            env.update(ATALLA_GPU_TESTS='1', ATALLA_CUDA_LIBRARY=str(lib), ATALLA_CPU_REFERENCE_LIBRARY=str(cpu))
            prepend('PYTHONPATH', repo/'python', repo)
            prepend('LD_LIBRARY_PATH', lib.parent)
            run('smoke', sys.executable, '-c', 'import atalla_cuda,cupy; print(atalla_cuda.__file__); assert atalla_cuda.smoke_test() is not False; cupy.cuda.runtime.deviceSynchronize(); print("SMOKE_OK")', cwd=repo, timeout=600)
            # Separate CPU-only binding test from native GPU library cache.
            # No source/test edits, no monkeypatch of private globals, no xfail.
            report['status'] = 'TEST_COLLECTION_FAILED'
            opts = ['-p', 'no:cacheprovider']
            collection = run('collect', sys.executable, '-m', 'pytest', *opts,
                             '--collect-only', '-q', cwd=repo)
            ids = [line.strip() for line in collection['stdout'].splitlines()
                   if line.startswith('tests/') and '::' in line]
            expected_gpu = {f'tests/test_gpu.py::test_fingerprint_matches_host[{n}]'
                            for n in (0, 1, 255, 256, 257, 1000003)}
            expected_gpu.add('tests/test_gpu.py::test_scan_special_values_and_stream')
            expected_cpu = {'tests/test_reference.py::'+n for n in (
                'test_fingerprint_matches_independent_reference', 'test_null_zero_and_nan_rules',
                'test_scan_counts_with_offset_and_range', 'test_empty_large_and_invalid',
                'test_binding_validation_without_gpu')}
            if len(ids) != 12 or set(ids) != expected_gpu | expected_cpu:
                raise RuntimeError('Unexpected collected test IDs; inspect pinned suite')
            report['collected_count'] = len(ids)
            report['collected_ids'] = ids
            report['status'] = 'CORRECTNESS_FAILED'
            cpu_env = env.copy()
            cpu_env.pop('ATALLA_CUDA_LIBRARY', None)
            cpu_env.pop('ATALLA_GPU_TESTS', None)
            cpu_env['CUDA_VISIBLE_DEVICES'] = ''
            # Fresh interpreter per suite. The CPU module imports no GPU library.
            suites = [('cpu', sorted(expected_cpu), cpu_env),
                      ('gpu', sorted(expected_gpu), env.copy())]
            cases = []
            all_ok = True
            for label, selected, suite_env in suites:
                path = work / f'pytest-{label}.xml'
                suite_xmls.append(path)
                outcome = run('tests_'+label, sys.executable, '-m', 'pytest', *opts,
                              '-vv', '-ra', '--strict-markers', '--junitxml', path,
                              *selected, cwd=repo, timeout=1800, required=False,
                              custom_env=suite_env)
                all_ok = all_ok and outcome['ok']
                if not path.is_file():
                    all_ok = False
                    continue
                actual = []
                for node in ET.parse(path).getroot().iter('testcase'):
                    state = next((tag for tag in ('error','failure','skipped')
                                  if node.find(tag) is not None), 'passed')
                    item = {'suite':label, 'name':node.get('classname','')+'::'+node.get('name',''),
                            'status':state, 'seconds':node.get('time')}
                    if state != 'passed':
                        item['message'] = node.find(state).get('message','')
                    cases.append(item)
                    actual.append(node.get('name',''))
                if sorted(actual) != sorted(x.split('::',1)[1] for x in selected):
                    all_ok = False
            report['test_cases'] = cases
            counts = {s:sum(c['status']==s for c in cases) for s in ('passed','failure','error','skipped')}
            report['test_counts'] = counts
            report['suite_counts'] = {label: {s:sum(c['suite']==label and c['status']==s for c in cases)
                                              for s in counts} for label, _, _ in suites}
            merged = ET.Element('testsuites')
            for path in suite_xmls:
                if path.is_file():
                    tree = ET.parse(path).getroot()
                    merged.extend(list(tree) if tree.tag == 'testsuites' else [tree])
            ET.ElementTree(merged).write(xml, encoding='utf-8', xml_declaration=True)
            print('Pytest counts:', counts, flush=True)
            if not all_ok or counts['failure'] or counts['error']:
                raise RuntimeError('One or more isolated correctness suites failed; inspect XML and logs')
            if counts['skipped'] or counts['passed'] != 12:
                report['status'] = 'CORRECTNESS_INCOMPLETE'
                raise RuntimeError('All 12 original tests must pass without skips')
            report['status'] = 'PASS'
            report['validation_scope'] = ('All 12 pinned tests passed in isolated CPU/GPU interpreters. '
                                          'Mixed-process library cache behavior is not fixed by this notebook; '
                                          'production release remains UNVALIDATED.')
            # Preserve the exact tested libraries for later work.
            for p in (lib, cpu):
                shutil.copy2(p, work/p.name)
                exported.append(work/p.name)
        except (Exception, KeyboardInterrupt) as exc:
            report['error'] = f'{type(exc).__name__}: {exc}'
            print(report['error'], flush=True)
        finally:
            def clean(value):
                if isinstance(value, dict): return {k:clean(v) for k,v in value.items()}
                if isinstance(value, list): return [clean(v) for v in value]
                if isinstance(value, str):
                    value = re.sub(r'GPU-[0-9a-fA-F-]{20,}', 'GPU-<redacted>', value)
                    value = re.sub(r'/(home|Users)/[^/\s]+', '/<home>', value)
                    return re.sub(r'(https?|s3)://[^\s]+', '<url>', value)
                return value
            def sanitized_xml(path):
                tree = ET.parse(path)
                for node in tree.iter():
                    node.attrib.update({k:clean(v) for k,v in node.attrib.items()})
                    if node.text: node.text = clean(node.text)
                    if node.tail: node.tail = clean(node.tail)
                return ET.tostring(tree.getroot(), encoding='utf-8', xml_declaration=True)
            report = clean(report)
            evidence = work/'evidence.json'
            evidence.write_text(json.dumps(report, indent=2), encoding='utf-8')
            archive = work/(NOTEBOOK+'-evidence.zip')
            with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
                z.write(evidence, 'evidence.json')
                if xml.is_file():
                    z.writestr(xml.name, sanitized_xml(xml))
                for path in suite_xmls:
                    if path.is_file():
                        z.writestr(path.name, sanitized_xml(path))
                for p in exported:
                    z.write(p, p.name)
            print('Final status:', report['status'], flush=True)
            print('Evidence ZIP:', archive, flush=True)
            print('Evidence JSON:', evidence, flush=True)
        return report, archive

    # %%
    results2, evidence_path = correctness()
    print(json.dumps({k:v for k,v in results2.items() if k != 'steps'}, indent=2))


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
