# %%
# Atalla notebook 06 — plain Python 3.13, no marimo UI or shell magics.
# Run in a live GPU session; copy the printed ZIP before the session ends.
import os, sys, json, shutil, subprocess, tempfile, platform, re, hashlib, zipfile
import importlib.metadata as md
from pathlib import Path

# %%
def build():
    name = "06-native-sm120-build-and-smoke"
    commit = "9dc802321d5b00702eeece94946d6df67cc3e11b"
    root = Path(os.environ.get("ATALLA_OUTPUT_DIR", "atalla-output")).resolve() / name
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    env = os.environ.copy()
    report = {"notebook": name, "commit": commit, "python": platform.python_version(), "glibc": platform.libc_ver(), "steps": {}, "status": "ERROR", "release_status": "UNVALIDATED"}
    artifact = None
    def run(label, *args, cwd=None, timeout=1800, required=True):
        print(f"Running {label}...", flush=True)
        try:
            p = subprocess.run([str(a) for a in args], cwd=cwd, env=env, capture_output=True, text=True, errors="replace", timeout=timeout)
            r = {"ok": p.returncode == 0, "code": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
        except (OSError, subprocess.TimeoutExpired) as e:
            r = {"ok": False, "error": str(e), "stdout": str(getattr(e,"stdout",None) or ""), "stderr": str(getattr(e,"stderr",None) or "")}
        report["steps"][label] = r
        if required and not r["ok"]:
            raise RuntimeError(label + " failed: " + (r.get("stderr") or r.get("error", ""))[-2000:])
        return r
    def find(tool, dist=None):
        found = shutil.which(tool, path=env.get("PATH"))
        if found: return Path(found).absolute()
        if dist:
            try:
                d = md.distribution(dist)
                for f in d.files or []:
                    p = Path(d.locate_file(f))
                    if p.name == tool and p.is_file() and os.access(p, os.X_OK): return p.absolute()
            except md.PackageNotFoundError: pass
        for base in [Path(sys.prefix), Path(sys.base_prefix), Path('/usr/local/cuda'), *Path('/usr/local').glob('cuda-*')]:
            for p in [base/'bin'/tool, base/'lib/python3.13/site-packages/nvidia/cu13/bin'/tool]:
                if p.is_file() and os.access(p, os.X_OK): return p.absolute()
        return None
    try:
        report['status'] = 'PREFLIGHT_FAILED'
        if sys.version_info[:2] != (3,13): raise RuntimeError('Python 3.13 required')
        gpu = run('gpu', 'nvidia-smi', '--query-gpu=name,driver_version,compute_cap,memory.total', '--format=csv,noheader')['stdout']
        if not any(row.split(',')[2].strip() == '12.0' for row in gpu.splitlines() if len(row.split(',')) >= 4): raise RuntimeError('No sm_120 GPU detected')
        run('pip_check', sys.executable, '-m', 'pip', 'check', required=False)
        tools = work/'tools'
        missing = [pkg for exe,pkg in [('cmake','cmake'),('ninja','ninja')] if not find(exe,pkg)]
        if missing:
            run('install_build_tools', sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '--target', tools, *[{'cmake':'cmake==4.5.1','ninja':'ninja==1.13.2'}[p] for p in missing])
            env['PATH'] = str(tools/'bin') + os.pathsep + env.get('PATH','')
            env['PYTHONPATH'] = str(tools) + os.pathsep + env.get('PYTHONPATH','')
        nvcc = find('nvcc','nvidia-cuda-nvcc')
        dump = find('cuobjdump','nvidia-cuda-cuobjdump')
        if not dump:
            run('install_inspector', sys.executable,'-m','pip','install','--no-cache-dir','--target',work/'inspect','nvidia-cuda-cuobjdump==13.4.92')
            dump = next((p for p in (work/'inspect').rglob('cuobjdump') if p.is_file() and os.access(p,os.X_OK)),None)
        if not nvcc:
            run('install_nvcc', sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '--target', work/'compiler', 'nvidia-cuda-nvcc==13.4.92')
            nvcc = next((p for p in (work/'compiler').rglob('nvcc') if p.is_file() and os.access(p,os.X_OK)), None)
        if not nvcc or not dump: raise RuntimeError('CUDA compiler or inspector missing after installation')
        env['PATH'] = os.pathsep.join([str(nvcc.parent),str(dump.parent),env.get('PATH','')])
        env['CUDACXX'] = str(nvcc)
        env['CUDA_HOME'] = str(nvcc.parent.parent)
        env['CMAKE_BUILD_PARALLEL_LEVEL'] = '4'
        for tool in ('git','bash','cmake','ninja','g++'):
            run('tool_'+tool,tool,'--version')
        run('nvcc',nvcc,'--version')
        run('cuobjdump',dump,'--version')
        # Install CuPy into a private directory only when the current interpreter cannot import it.
        probe = run('cupy_import', sys.executable, '-c', 'import cupy; print(cupy.__version__)', required=False)
        if not probe['ok']:
            cupy_target = work / 'cupy-deps'
            run('install_cupy', sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '--ignore-installed', '--target', cupy_target, 'cupy-cuda13x==14.2.0')
            env['PYTHONPATH'] = str(cupy_target) + os.pathsep + env.get('PYTHONPATH', '')
        env['CUDA_PATH'] = env['CUDA_HOME']
        run('cupy', sys.executable, '-c', 'import cupy as c; print(c.__version__, c.__file__); assert str(c.cuda.Device().compute_capability) == "120"; assert int(c.arange(10).sum()) == 45; c.cuda.runtime.deviceSynchronize(); print("CUPY_OK")')
        repo = work/'atalla-cuda'
        report['status'] = 'SOURCE_FAILED'
        run('clone','git','clone','--quiet','https://github.com/Atalla-AI/atalla-cuda',repo)
        run('checkout','git','checkout','--detach',commit,cwd=repo)
        if run('revision','git','rev-parse','HEAD',cwd=repo)['stdout'].strip()!=commit: raise RuntimeError('Commit mismatch')
        report['status'] = 'BUILD_FAILED'
        # Ninja avoids assuming GNU make is installed. Preserve repository build script.
        env['CMAKE_GENERATOR'] = 'Ninja'
        run('build','bash',repo/'scripts/build_sm120.sh',cwd=repo)
        lib = repo/'build-sm120/libatalla_cuda.so'
        if not lib.is_file(): raise RuntimeError('Expected library missing')
        report['status'] = 'BINARY_INSPECTION_FAILED'
        elf = run('device_code',dump,'--list-elf',lib)['stdout']
        if not re.search(r'\bsm_120\b',elf): raise RuntimeError('No native sm_120 cubin found')
        report['library_sha256'] = hashlib.sha256(lib.read_bytes()).hexdigest()
        if find('ldd'): run('ldd','ldd',lib,required=False)
        if find('readelf'): run('abi_symbols','readelf','--version-info',lib,required=False)
        report['status'] = 'BUILT_SMOKE_FAILED'
        env['ATALLA_CUDA_LIBRARY'] = str(lib)
        env['PYTHONPATH'] = str(repo/'python') + os.pathsep + env.get('PYTHONPATH','')
        run('smoke',sys.executable,'-c','import atalla_cuda; import cupy; result=atalla_cuda.smoke_test(); print(repr(result)); assert result is not False; cupy.cuda.runtime.deviceSynchronize(); print("SMOKE_OK")',cwd=repo,timeout=600)
        report['status'] = 'PACKAGE_FAILED'
        run('package',sys.executable,repo/'scripts/package_artifact.py',lib,cwd=repo)
        candidate = repo/'dist/atalla_cuda-0.1.0-sm120-linux-x86_64.tar.gz'
        if not candidate.is_file(): raise RuntimeError('Expected package missing')
        import tarfile
        with tarfile.open(candidate,'r:gz') as tar:
            members = [m for m in tar.getmembers() if m.isfile() and Path(m.name).name == lib.name]
            if not any(hashlib.sha256(tar.extractfile(m).read()).hexdigest()==report['library_sha256'] for m in members): raise RuntimeError('Packaged library mismatch')
        artifact = work/'atalla_cuda-sm120.tar.gz'
        shutil.copyfile(candidate,artifact)
        report['artifact_sha256'] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        report['status'] = 'SMOKE_PASSED'
    except (Exception, KeyboardInterrupt) as e:
        report['error'] = f'{type(e).__name__}: {e}'
    def clean(s):
        s = re.sub(r'GPU-[0-9a-fA-F-]{20,}', 'GPU-<redacted>', s)
        s = re.sub(r'/(home|Users)/[^/\\"\s]+','/<home>',s)
        return re.sub(r'(https?|s3)://[^\s\\"]+','<url>',s)
    # Redact individual strings before JSON serialization.
    def sanitize(x):
        if isinstance(x,dict): return {k:sanitize(v) for k,v in x.items()}
        if isinstance(x,list): return [sanitize(v) for v in x]
        return clean(x) if isinstance(x,str) else x
    report = sanitize(report)
    evidence = work/(name+'-evidence.zip')
    (work/'evidence.json').write_text(json.dumps(report,indent=2), encoding='utf-8')
    with zipfile.ZipFile(evidence,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(work/'evidence.json','evidence.json')
        if artifact is not None: z.write(artifact, artifact.name)
    print('Final status:',report['status'], '\nEvidence:',evidence,flush=True)
    return report,evidence,artifact

# %%
report, evidence, artifact = build()
print(json.dumps(report, indent=2))
print("Evidence ZIP:", evidence)
print("Native artifact:", artifact)
