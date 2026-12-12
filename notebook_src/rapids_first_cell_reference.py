import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import zipfile
import textwrap
import base64
import datetime
import hashlib
import inspect
import traceback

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
