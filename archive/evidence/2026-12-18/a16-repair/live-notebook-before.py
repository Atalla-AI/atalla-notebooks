import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md("""
    # Atalla: Blackwell GPU transaction analytics
    **SDK 0.1.0a15 · synthetic data · seed 42**

    Run on the RTX PRO 6000 in molab, not on your laptop. First inspect the
    environment. If necessary, explicitly prepare the released SDK and the
    hash-pinned RAPIDS worker overlay. Then run the canonical Atalla GPU suite.
    All charts use measured results, not fixtures. A failed operation is not
    replaced by CPU execution. Download the JSON and import it in Studio →
    GPU analytics. For live execution use Studio's Run on GPU with a paired
    local runtime (a separate run).
    """)


@app.cell
def _(mo):
    import importlib.metadata as md
    import subprocess
    import sys
    from pathlib import Path

    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return "not installed"

    def gpu_probe():
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,memory.used,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout.strip()

    try:
        gpu_info = gpu_probe()
    except (OSError, subprocess.SubprocessError):
        gpu_info = "No accessible NVIDIA GPU"
    mo.vstack([
        mo.md(f"**Python:** {sys.version.split()[0]}  \n**SDK:** {version('atalla-ai')}  \n**GPU:** {gpu_info}"),
        mo.md(f"**Torch:** {version('torch')} · **vLLM:** {version('vllm')} (not required for this analytics notebook)"),
    ])
    return Path, gpu_probe, subprocess, sys, version


@app.cell
def _(mo):
    setup = mo.ui.run_button(label="Start / check SDK + RAPIDS installation")
    mo.vstack([mo.md("This may download several GB. It installs the verified SDK only if absent, "
                     "and provisions RAPIDS into a separate plain directory. No virtual environment, "
                     "no torch/CUDA upgrades. If an old SDK is installed, use a fresh molab session. "
                     "Installation runs in a separate process. Click again for status; wait for READY."),
               setup])
    return (setup,)


@app.cell
def _(mo, setup, subprocess, sys, version):
    import fcntl as _fcntl
    import os as _os
    from pathlib import Path as _Path
    import hashlib as _hashlib

    mo.stop(not setup.value, mo.md("Press setup to start or check the background installer."))
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("This notebook requires Python 3.13.")
    _root = _Path("/marimo/atalla-a15-setup")
    _root.mkdir(mode=0o700, exist_ok=True)
    _log = _root / "install.log"
    _status = _root / "status.txt"
    _worker_file = _root / "install_worker.py"
    _overlay = _Path("/marimo/atalla-rapids-a15")
    _marker = _overlay / ".atalla-lock-sha256"
    _WORKER_SOURCE = 'import pathlib, traceback\n_status=pathlib.Path("/marimo/atalla-a15-setup/status.txt")\ntry:\n    import importlib.metadata as md\n    import subprocess\n    import sys\n    from pathlib import Path\n\n    def version(name):\n        try:\n            return md.version(name)\n        except md.PackageNotFoundError:\n            return "not installed"\n\n    def gpu_probe():\n        return subprocess.run(\n            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,memory.used,driver_version",\n             "--format=csv,noheader,nounits"],\n            capture_output=True, text=True, timeout=15, check=True,\n        ).stdout.strip()\n\n\n    import hashlib as _hashlib\n    import os as _os\n    import shutil as _shutil\n    import tempfile as _tempfile\n    import urllib.request as _urlrequest\n    import zipfile as _zipfile\n    from email.parser import BytesParser as _BytesParser\n    from packaging.requirements import Requirement as _Requirement\n\n    _lock = "bokeh==3.9.2 --hash=sha256:448e07d5ee78231f5bdece3be020024bb98696c0d6b127e0e2df0b8ba8fa9765\\ncachetools==8.0.5 --hash=sha256:bfde872a3964b249d4d8ff61a426010e44b2fa95c1984685831f84ceb678dca6\\nclick==8.5.1 --hash=sha256:8bb5376d2006950386f8c6427613334a2acadc5f559cb80e638d00b4df957e37\\ncloudpickle==3.1.3 --hash=sha256:1654f4f18e416447210a63c5c25a135d65a292156aa5fa519dfa4baf7726dddb\\ncontourpy==1.4.0 --hash=sha256:f1219a8898523cba821085f2da8a1b962cc696325763f09d7f93538ba43b2d70\\ncuda-bindings==13.5.1 --hash=sha256:25aaf2c2fdd5ea901e6af1db09eb7e7b18d9829ba12ffcdbbee1f7023d75285d\\ncuda-core==1.3.1 --hash=sha256:22ae812e5cf8e971c3a976637182a6f050eaa59efe783cdc6f5d9b71278084f8\\ncuda-pathfinder==1.10.0 --hash=sha256:5eaf5aa3b8c921c4e4434b5e2118409fc3251b0198cd5fa42a6e24bbfac448c3\\ncuda-toolkit==13.4.3 --hash=sha256:c56be2a9f538653ef5b1aa27787ed046ea08afa10bd55e95335a35fd196ac14e\\ncudf-cu13==26.12.0 --hash=sha256:8b77ee88f8959ccef913d8b9120e80665ff67baa27e61a8f50c84a80de93f880\\ncudf-polars-cu13==26.12.0 --hash=sha256:8e5ad58d444f15b88dcfd31ae928bbc2ae9e1504d65d596d5fcb65e858c80010\\ncudf-streaming-cu13==26.12.0 --hash=sha256:157fcfc75d966d5df70b4736d77e1b372fde87dba04436836d0e46a0137a3d1f\\ncugraph-cu13==26.12.0 --hash=sha256:b0490f2d0d64fc7126f4ee72d6de5a8cdb14bf67fcfe0d7938720aa1513d1a20\\ncuml-cu13==26.12.0 --hash=sha256:c4d77f83146c8b82a8f264a239899bac5a2e125626580fabecfe5126644101ad\\ncupy-cuda13x==14.2.0 --hash=sha256:5b79a606f6639d9bed74ef7072f36756a95a804c86d7adb367b39307ac771600\\ncuvs-cu13==26.12.0 --hash=sha256:e8bb8f12d12f9e7a5e5c849c0d0eb790337d3f5a7b4c9eae712ed570d99cca38\\ndask==2026.7.1 --hash=sha256:985ffd6c5e9d7979ede515e84ae8d39b647d6aa64f77600f15714ff65f578fe6\\ndask-cuda==26.12.0 --hash=sha256:0d6dc2c12f1cfbedbb7e228a33285f1c8eb76d13509eff92cec5810cd2af0d57\\ndask-cudf-cu13==26.12.0 --hash=sha256:9c59dc69b9a22ebb8933bc28e20d7404ef7282f7a4bf6229b8d2e9632f09f579\\ndistributed==2026.7.1 --hash=sha256:64eaf4406a04ad26acdc5b8e32fad6bac522d07539225a530bab49610b0114a9\\ndistributed-ucxx-cu13==0.53.0 --hash=sha256:4ab63b1a13608a18c342321c73d93fb41492ee9ffdf5a1ae9a08c8ac3f59fad8\\nfsspec==2026.9.0 --hash=sha256:8dd6e646e99ea382bd85f97a45e6b526a442d79423a7dc673f1e2756d05fcb5f\\nJinja2==3.1.6 --hash=sha256:85ece4451f492d0c13c5dd7c13a64681a86afae63a5f347908daf103ce6d2f67\\njoblib==1.6.0 --hash=sha256:3dbbf9f6e4b592a2357b854608e980fe6390d131d7a82f011a377ef2ebef7aba\\nkvikio-cu13==26.12.0 --hash=sha256:b458c60053215e82a96b5584f4740d8f87c7ebc25d6dcfdcb7564f6ee5000328\\nlibcudf-cu13==26.12.0 --hash=sha256:456a06e8297f226631ff0049e516047e44bc8a87b6d240484553c7ad0a36054f\\nlibcudf-streaming-cu13==26.12.0 --hash=sha256:1a8ebd8c1fdf9a308b3e44dce5862d867760bcf92ba4f0926a134f3a79b64004\\nlibcugraph-cu13==26.12.0 --hash=sha256:a64c28913e0b81279db81405bcda640bb91b90530b9a6e8d160ea796a35ff39a\\nlibcuml-cu13==26.12.0 --hash=sha256:8b27bca432fc48afa1d225d7e911f39d75b437186baa04252b677cff13db943d\\nlibcuvs-cu13==26.12.0 --hash=sha256:e56178614a3f2b812eb073144a8c8478575b4943fa9ec5489d4c4c617442ce08\\nlibkvikio-cu13==26.12.0 --hash=sha256:962793662dbd980b3b7aa8d0335cd5f58b61ffd5aa62a26fa8612a92b8997665\\nlibnvforest-cu13==26.12.0 --hash=sha256:b16bd28e1bcc1db81f9fcedb24dac5791eecbb670309952e7e6eb143d87f1fe5\\nlibraft-cu13==26.12.0 --hash=sha256:e9579f3497f87d906661b6a0697e04e9ed9f489073d234146a241c7f6ad964de\\nlibrapidsmpf-cu13==26.12.0 --hash=sha256:2c06a4fb1a06e5ef16e99dae4539aeff16704dd240e91784157967e6283f9255\\nlibrmm-cu13==26.12.0 --hash=sha256:51f3a2ae4abc6974d3dbe8e428c90749457e79738d8d95fe2bce00b0a7791fb4\\nlibucx-cu13==1.21.1 --hash=sha256:170d4b78fe3b77bf4cdf4ef9d8dd803404a10ba3d9116ef1ded0e55837429771\\nlibucxx-cu13==0.53.0 --hash=sha256:473bc075b3c9aba2529a88310d1ee3a5a3480595a5edc191209da4073cbed958\\nllvmlite==0.46.0 --hash=sha256:6cc19b051753368a9c9f31dc041299059ee91aceec81bd57b0e385e5d5bf1a54\\nlocket==1.0.0 --hash=sha256:b6c819a722f7b6bd955b80781788e4a66a55628b858d347536b7e81325a3a5e3\\nmarkdown-it-py==4.3.0 --hash=sha256:7aa1511a46c39138de78d9eba92ce47e63124d8003fc98b3a351909e04239efa\\nMarkupSafe==3.0.4 --hash=sha256:434139499bb20b502ed3baa1f169e618f924a97e7a777fea1a49446d80106cf6\\nmdurl==0.1.2 --hash=sha256:84008a41e51615a49fc9966191ff91509e3c40b939176e643fd50a5c2196b8f8\\nmsgpack==1.2.4 --hash=sha256:7fabd415c41e62006c6641fcdf5b3e866f581c4e11c58328c0d0f69584b9577d\\nnarwhals==2.31.0 --hash=sha256:0c24d825592f8dee23e9fc869d7a129456481f6e7708def3091d04f68efafde6\\nnumba==0.64.0 --hash=sha256:703a246c60832cad231d2e73c1182f25bf3cc8b699759ec8fe58a2dbc689a70c\\nnumba_cuda_mlir==0.6.1 --hash=sha256:e3fde4076ac74d4dbbb1a86e9c035d2f3f5b97a12343cd23ecf6cbacd93d9b7c\\nnumpy==2.4.6 --hash=sha256:a7830bab239b79cda9c08c2da014761cafb48da6150e1da17ac06283f43b6089\\nnvforest-cu13==26.12.0 --hash=sha256:ed1688685e117057ec9cbc042a0461a56b488eec4ff436a5fd5aef5eeb80a107\\nnvidia-cublas==13.8.0.4 --hash=sha256:9f17797dfcc048694461f4e47de17d2e3c25adf172ef723d2db0a07cd8744b89\\nnvidia-cuda-crt==13.4.92 --hash=sha256:731ce3de11df8add8306404417a1edaede225dbe27eb233aed37c8de9d4fe720\\nnvidia-cuda-nvcc==13.4.92 --hash=sha256:a1f3bfb27299e060b444d5df1f4bcd762501326cf0fd3141ed61756816ab9a0e\\nnvidia-cuda-nvrtc==13.4.92 --hash=sha256:5ce8c97b00b232c4f50c8c4b5a3b68cafee08bdb82ea86f2052ff01d03194f4a\\nnvidia-cuda-runtime==13.4.92 --hash=sha256:9641f797da20ce1dd8e779b6e96d08cf9ba564cec8e8225458811ee26423f3a5\\nnvidia-cufft==12.4.0.43 --hash=sha256:0e8385013596b112d29c9ce8c63dc575b308d77636c7169104e18714f03961a8\\nnvidia-cufile==1.19.1.55 --hash=sha256:971a830d6ad3e160b52085c7340abd3a683e477b8995de9ff8b7912b4138f319\\nnvidia-curand==10.4.4.72 --hash=sha256:25c3457ae7a224fdd484dab90b0fc5dc0e842fab5db3012afa4a5bd2af4eb7e5\\nnvidia-cusolver==12.3.5.3 --hash=sha256:01f13254cfe9f99cf8d141fa4d00fbe55b235fd1509854017d766fd84442f46a\\nnvidia-cusparse==12.8.6.72 --hash=sha256:a739f6ff51ea2a8a2990b267b9b4d3063a5d94890efb8ccf393bfcab9dd487aa\\nnvidia-libnvcomp-cu13==6.0.0.12 --hash=sha256:d1cf156f7885b9b1ad17ac0059b678e04869466f81207e51fed330f8ffbfcd5a\\nnvidia-ml-py==13.620.70 --hash=sha256:fc0f62c93a180e6b19ab3f95942aca08d6139ed4208968c95863af499605d201\\nnvidia-nccl-cu13==2.32.7 --hash=sha256:aeb74cd018c1825f5bd5a7c3420a288c648001368b85ac3c5569aa4e7658d4ca\\nnvidia-nvfatbin==13.4.92 --hash=sha256:7fb72f39eaca2097e146b588411805074d2c6086e49412c55f553633e40e7f3c\\nnvidia-nvjitlink==13.5.79 --hash=sha256:a5921ccc7a3b110952e60bfac6b4886d296f526d51c07beeef7e51113651dcf0\\nnvidia-nvvm==13.4.92 --hash=sha256:e4c81cb321dd9743bcf871c5e7e8fecd7f05dea607944426e102bdda8d49e137\\nnvtx==0.2.17 --hash=sha256:beb076cef4ec98fde20eb3aef36932c0e9c8f0429719012712d7f4cff99a09c2\\npackaging==26.4 --hash=sha256:81383611a09c1bc0b08b76e0fd5829d7c6824c65b27a6aee339da133f4233ea2\\npandas==3.0.6 --hash=sha256:1e92d9fa834c7d877130027cddc0cad8dcff97c1f6cca26bd6310f847228b658\\npartd==1.4.2 --hash=sha256:978e4ac767ec4ba5b86c6eaa52e5a2a3bc748a2ca839e8cc798f1cc6ce6efb0f\\npillow==13.0.0 --hash=sha256:5f56499c1a74d2b862beb0c33b8016f99d095858455df9d21583bbbc1c15b582\\npolars==2.1.0 --hash=sha256:63c50ce3533f5a03d17c3a2a24f1d0e0c7eda98fbde4268a3cba900d34060e67\\npolars-runtime-32==2.1.0 --hash=sha256:0b838056cf365d7497971d9d9825c547766923338771c48c545b86ead2ebc572\\npsutil==7.2.2 --hash=sha256:076a2d2f923fd4821644f5ba89f059523da90dc9014e85f8e45a5774ca5bc6f9\\npyarrow==26.0.1 --hash=sha256:f71221bbc7707e3fad920d0478db9350791d4714ec445299ee0d56559fbc156c\\nPygments==2.21.0 --hash=sha256:2363c69b61c4a97c838da3b130dcd6468f4848992b21a82f2a63ec34377137d9\\npylibcudf-cu13==26.12.0 --hash=sha256:6417317d51ced961ec0f5f546a2798beeae8369bbfcaff662c1e652874d76877\\npylibcugraph-cu13==26.12.0 --hash=sha256:e5a0bfd449d07c059583913fe8e0fa2fed393e00cee6dcfc841319b61bd4ff26\\npylibraft-cu13==26.12.0 --hash=sha256:2a58971af6072ae01f6571c923b519b4620351131f067b885985f000a4e77530\\npython-dateutil==4.0.0 --hash=sha256:a5e246f79eb80475e691bf93862cead98decd8a498cf53ba0516fcdc0f50dc1c\\nPyYAML==6.0.5 --hash=sha256:7ff4001d34d9ff63ad938638843db68848258d6c7f5d3590b2fd95ace847002e\\nraft-dask-cu13==26.12.0 --hash=sha256:a13c745a2d40bf2425d4872458b7b0b76bac05fae6bfaf4c3e58bd17fad66522\\nrapids-dask-dependency==26.12.0 --hash=sha256:5cecd7fd7ba68c5974032e267b9ace8a5ddbfacbff6dfaa5fbdce7640242cce7\\nrapids-logger==0.3.0 --hash=sha256:9d9094dd241c4e0f2d0c3bad448871e62f9b915e1ef65db41b0a1cf4473b1066\\nrapidsmpf-cu13==26.12.0 --hash=sha256:5ad3c140fbddbeb80a0208dbc1d337e57e72a60864b2a55a4ff51ff381f09642\\nrich==15.0.0 --hash=sha256:33bd4ef74232fb73fe9279a257718407f169c09b78a87ad3d296f548e27de0bb\\nrmm-cu13==26.12.0 --hash=sha256:639a84c04dac566216a6852e96e9efb911a3aba42d53eb4fe556eb4e5f450be3\\nscikit-learn==1.10.0 --hash=sha256:5fd305166f8215a7ce8a0e2dd98627098328fcf6aaaeb0f012c999e2dc2f9102\\nscipy==1.18.1 --hash=sha256:fdaf5ea890a6183d0565f51a61799d67081bd5b1cf03c5f4b3fd3732108625c9\\nsortedcontainers==2.4.0 --hash=sha256:a163dcaede0f1c021485e957a39245190e74249897e2ae4b2aa38595db237ee0\\ntblib==3.2.2 --hash=sha256:26bdccf339bcce6a88b2b5432c988b266ebbe63a4e593f6b578b1d2e723d2b76\\nthreadpoolctl==3.8.0 --hash=sha256:f1b49c82704d50f13ffae019c727b0fa4f6791a58f48f06a09c45face1be66da\\ntoolz==1.2.0 --hash=sha256:890f820b1cb8152785aaf9386d8707770110809035800985ca65cb24ce1120ef\\ntornado==6.6.2 --hash=sha256:5fa3f777a5679422e6147a730cc6fec4eb08affc2683716e6e3a297e18b2c4eb\\ntreelite==4.8.1 --hash=sha256:fc63ee75e5b262a8b68cb141af169daf702f6da96fc0c661795c49ac75a04607\\ntyping_extensions==4.16.0 --hash=sha256:481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8\\ntzdata==2026.6 --hash=sha256:0a10eec6e13ef16b627fabed9a5f2ba61a62b1c67f327305f4e7e412a70b4aec\\nucxx-cu13==0.53.0 --hash=sha256:642bdf9d9d4538bc93209ab1fe53de016acd2a38d0bed0d4c488e912b6c08dac\\nxyzservices==2026.9.1 --hash=sha256:af4fddac0f1fa5f7951834e2c58e10109e722be548cb1fe4f1a8e8b18cef4c09\\nzict==3.0.0 --hash=sha256:5796e36bd0e0cc8cf0fbc1ace6a68912611c1dbd74750a3f3026b9b9d6a327ae\\n"\n    _sdk_hash = "82ae943aef6f6f4a5eb7e8fd5999b9d7dbf223bdbf8b16f602ededb27a20fc54"\n    _wheel = "atalla_ai-0.1.0a15-py3-none-any.whl"\n    _url = "https://github.com/Atalla-AI/atalla/releases/download/v0.1.0-alpha.15/" + _wheel\n    _overlay = Path("/marimo/atalla-rapids-a15")\n    _marker = _overlay / ".atalla-lock-sha256"\n    _lock_hash = _hashlib.sha256(_lock.encode()).hexdigest()\n    if sys.version_info[:2] != (3, 13):\n        raise RuntimeError("This notebook requires Python 3.13.")\n    _gpu = gpu_probe().splitlines()\n    if len(_gpu) != 1 or "RTX PRO 6000" not in _gpu[0] or _gpu[0].split(",")[1].strip() != "12.0":\n        raise RuntimeError("Select a single RTX PRO 6000 Blackwell GPU in molab.")\n    if version("atalla-ai") not in ("not installed", "0.1.0a15"):\n        raise RuntimeError("An incompatible Atalla version is installed; use a fresh molab session.")\n    if _overlay.exists() and (not _marker.is_file() or _marker.read_text().strip() != _lock_hash):\n        raise RuntimeError("Existing overlay has no matching lock marker. Refusing to overwrite it.")\n    _pending = None\n    _before = {d.metadata["Name"].lower(): d.version for d in md.distributions() if d.metadata["Name"]}\n    with _tempfile.TemporaryDirectory(dir="/marimo", prefix="atalla-setup-") as _tmp:\n        _temp = Path(_tmp)\n        if version("atalla-ai") == "not installed":\n            _local = Path("/marimo") / _wheel\n            _download = _temp / _wheel\n            if _local.is_file():\n                _shutil.copyfile(_local, _download)\n            else:\n                _urlrequest.urlretrieve(_url, _download)\n            if _hashlib.sha256(_download.read_bytes()).hexdigest() != _sdk_hash:\n                raise RuntimeError("SDK wheel checksum mismatch.")\n            with _zipfile.ZipFile(_download) as _z:\n                _metadata = _BytesParser().parsebytes(_z.read(next(n for n in _z.namelist() if n.endswith(".dist-info/METADATA"))))\n            for _line in _metadata.get_all("Requires-Dist", []):\n                _req = _Requirement(_line)\n                if _req.marker and not _req.marker.evaluate({"extra": ""}):\n                    continue\n                if version(_req.name) == "not installed" or not _req.specifier.contains(version(_req.name), prereleases=True):\n                    raise RuntimeError(f"Baseline dependency {_req.name} is absent or incompatible; use the guarded Atalla Notebook 21 setup.")\n            subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-cache-dir", str(_download)],\n                           check=True, timeout=300)\n        if not _overlay.exists():\n            _requirements = _temp / "rapids-lock.txt"\n            _requirements.write_text(_lock)\n            _stage = _temp / "overlay"\n            subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(_stage),\n                            "--cache-dir", "/marimo/atalla-a15-setup/pip-cache",\n                            "--require-hashes", "--no-deps", "--only-binary=:all:",\n                            "--extra-index-url", "https://pypi.nvidia.com", "-r", str(_requirements)],\n                           check=True, timeout=3600)\n            (_stage / ".atalla-lock-sha256").write_text(_lock_hash + "\\n")\n            _pending = _stage\n        _after = {d.metadata["Name"].lower(): d.version for d in md.distributions() if d.metadata["Name"]}\n        _changed = {k: (_before[k], _after.get(k)) for k in _before if _after.get(k) != _before[k]}\n        if _changed:\n            raise RuntimeError(f"Unexpected change to baseline: {_changed}")\n        _check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True, timeout=120)\n        if _check.returncode:\n            raise RuntimeError("Baseline pip check failed:\\n" + _check.stdout + _check.stderr)\n        if _pending is not None:\n            _os.rename(_pending, _overlay)\n\n    print("READY: verified SDK and RAPIDS overlay prepared", flush=True)\n    _status.write_text("READY\\n")\nexcept BaseException:\n    _status.write_text("FAILED\\n")\n    traceback.print_exc()\n    raise\n'
    _expected_lock = '8c411d35ee265c0349babc286039831f79ff09a6769f7dba8c0af9680481d4fe'
    with (_root / "install.lock").open("a") as _guard:
        try:
            _fcntl.flock(_guard, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        except BlockingIOError:
            _running = True
        else:
            _running = False
            if _overlay.exists() and (not _marker.is_file() or _marker.read_text().strip() != _expected_lock):
                raise RuntimeError("Existing overlay has no matching lock marker; do not overwrite it.")
            _previous = _status.read_text().strip() if _status.is_file() else ""
            if not (_previous == "READY" and _overlay.is_dir() and version("atalla-ai") == "0.1.0a15"):
                _worker_file.write_text(_WORKER_SOURCE)
                _status.write_text("RUNNING\n")
                with _log.open("a") as _out:
                    _out.write("\n--- New installation attempt ---\n")
                    _out.flush()
                    subprocess.Popen([sys.executable, "-u", str(_worker_file)],
                                     stdin=subprocess.DEVNULL, stdout=_out,
                                     stderr=subprocess.STDOUT, start_new_session=True,
                                     pass_fds=(_guard.fileno(),))
                _running = True
    _state = "RUNNING" if _running else (_status.read_text().strip() if _status.exists() else "UNKNOWN")
    _tail = ""
    if _log.exists():
        with _log.open("rb") as _reader:
            _reader.seek(max(0, _log.stat().st_size - 6000))
            _tail = _reader.read().decode(errors="replace")
    mo.vstack([
        mo.md(f"**Setup status: {_state}.** Press the setup button again to refresh. "
              "Do not start analytics until READY. Keep this molab sandbox alive. "
              "If a run failed, pressing setup retries with the existing download cache."),
        mo.plain_text(_tail),
    ])


@app.cell
def _(mo):
    import os as _os
    overlay = mo.ui.text(value=_os.environ.get("ATALLA_RAPIDS_OVERLAY", "/marimo/atalla-rapids-a15"),
                         label="RAPIDS overlay (absolute molab path)", full_width=True)
    extra = mo.ui.text(value=_os.environ.get("ATALLA_RAPIDS_EXTRA_OVERLAY", ""),
                       label="Optional qualified cuCIM overlay path", full_width=True)
    rows = mo.ui.slider(10_000, 100_000, step=10_000, value=20_000, label="Synthetic transactions")
    run = mo.ui.run_button(label="Run Atalla GPU analytics")
    mo.vstack([overlay, extra, rows, run])
    return extra, overlay, rows, run


@app.cell
def _(Path, overlay):
    p = Path(overlay.value.strip())
    print("value:", overlay.value)
    print("absolute:", p.is_absolute())
    print("exists:", p.exists(), "is_dir:", p.is_dir())
    print("under /marimo:", p.resolve().is_relative_to(Path("/marimo")) if p.exists() else "n/a")
    status = Path("/marimo/atalla-a15-setup/status.txt")
    print("status:", status.read_text().strip() if status.is_file() else "no status file")
    log = Path("/marimo/atalla-a15-setup/install.log")
    print("log tail:", log.read_text()[-2000:] if log.is_file() else "no log")


@app.cell
def _(Path, extra, gpu_probe, mo, overlay, rows, run, sys, version):
    import json
    import hashlib
    import uuid
    mo.stop(not run.value, mo.md("Press **Run Atalla GPU analytics** after setup."))
    if sys.version_info[:2] != (3, 13) or version("atalla-ai") != "0.1.0a15":
        raise RuntimeError("Prepare the exact released SDK 0.1.0a15 first.")
    _devices = gpu_probe().splitlines()
    if len(_devices) != 1 or "RTX PRO 6000" not in _devices[0] or _devices[0].split(",")[1].strip() != "12.0":
        raise RuntimeError("Expected a single RTX PRO 6000 Blackwell device with compute capability 12.0.")
    _status_file = Path("/marimo/atalla-a15-setup/status.txt")
    _status = _status_file.read_text().strip() if _status_file.is_file() else ""
    if _status != "READY":
        raise RuntimeError(
            f"Setup is not READY (status={_status!r}). "
            "Press the setup button and wait for READY before running analytics."
        )
    def _folder(value):
        if not value.strip():
            return None
        p = Path(value.strip())
        if not p.is_absolute():
            raise ValueError(f"Overlay path {value!r} is not absolute.")
        if not p.is_dir():
            raise ValueError(
                f"Overlay directory {value!r} does not exist. "
                "Run setup to completion (status READY) before running analytics."
            )
        resolved = p.resolve()
        if not resolved.is_relative_to(Path("/marimo")):
            raise ValueError(f"Overlay {value!r} resolves to {resolved}, outside /marimo.")
        return resolved
    from atalla import __version__ as sdk_version
    from atalla.engines import gpu_suite, rapids
    if sdk_version != "0.1.0a15":
        raise RuntimeError("Imported SDK differs from pinned wheel; restart kernel or remove source shadowing.")
    _primary = _folder(overlay.value)
    _additional = _folder(extra.value)
    _worker = rapids.RapidsWorker(python=sys.executable, overlay=_primary,
                                  extra_overlays=(_additional,) if _additional else (), timeout=240)
    _report = gpu_suite.run_suite(_worker, rows=int(rows.value), seed=42,
                                  run_id="owner-" + uuid.uuid4().hex[:16],
                                  source="IMPORTED_NOTEBOOK_EVIDENCE", sdk_version=sdk_version)
    document = json.loads(_report.model_dump_json(by_alias=True))
    gpu_suite.validate_report(document)
    payload = json.dumps(document, indent=2, sort_keys=True, allow_nan=False).encode()
    digest = hashlib.sha256(payload).hexdigest()
    outfile = Path("/marimo") / ("atalla-gpu-" + document["run_id"] + ".json")
    outfile.write_bytes(payload)
    mo.md(f"**Report:** {document['run_id']} · SHA-256: `{digest}`")
    return document, outfile, payload


@app.cell
def _(document, mo):
    _d = document.get("device") or {}
    _stats = document["summary"]
    mo.vstack([
        mo.md(f"### Measured GPU results\n**Device:** {_d.get('name', 'unavailable')} · "
              f"CC {_d.get('compute_capability', '?')} · SDK {document['sdk_version']}\n\n"
              f"**PASS:** {_stats.get('PASS', 0)} · **FAIL:** {_stats.get('FAIL', 0)} · "
              f"**BLOCKED:** {_stats.get('BLOCKED', 0)}"),
        mo.ui.table([{"library": o["library"], "operation": o["operation"], "result": o["status"],
                      "backend": o.get("backend"), "seconds": o.get("seconds"), "error": o.get("error_code")}
                     for o in document["operations"]], selection=None),
    ])


@app.cell
def _(document, mo):
    import html
    _a = document.get("analytics")
    mo.stop(_a is None, mo.md("No analytics chart produced. Review the real operation results above."))
    def _bars(title, points, label):
        top = max([p["cents"] for p in points] + [1])
        lines = []
        for p in points:
            value = p["cents"]
            name = html.escape(str(p[label]))
            width = 100 * value / top
            lines.append(f'<div style="display:grid;grid-template-columns:5em 1fr 8em;gap:8px;align-items:center;margin:4px 0">'
                         f'<span>{name}</span><div style="background:#e4e7eb;border-radius:4px">'
                         f'<div style="width:{width:.2f}%;height:14px;background:#307f66;border-radius:4px"></div></div>'
                         f'<span>{value / 100:,.2f}</span></div>')
        return mo.Html(f"<h3>{html.escape(title)}</h3>" + "".join(lines))
    mo.vstack([
        mo.md(f"**Input rows:** {_a['rows']:,} · **Unique:** {_a['unique_rows']:,} · "
              f"**Duplicates:** {_a['duplicates']:,} · **Revenue:** {_a['total_cents']/100:,.2f} synthetic units\n\n"
              f"**Exact CPU reference match:** {_a['reference_match']} · **Parquet round trip:** {_a['parquet_roundtrip_equal']}  \n"
              f"**GPU first/warm:** {_a['gpu_seconds_first']} / {_a['gpu_seconds_warm']} s · "
              f"**CPU reference:** {_a['cpu_reference_seconds']} s (not a speedup benchmark)"),
        _bars("Revenue by region", _a["by_region"], "region"),
        _bars("Daily revenue", sorted(_a["by_day"], key=lambda x: x["day"]), "day"),
    ])


@app.cell
def _(mo, outfile, payload):
    mo.vstack([mo.download(data=payload, filename=outfile.name, mimetype="application/json",
                           label="Download Studio report"),
               mo.md("Open [GPU analytics](https://atalla-ai-studio.web.app/app/analytics), "
                     "scroll to **Import a report** and choose the downloaded file. "
                     "Studio correctly marks it IMPORTED_NOTEBOOK_EVIDENCE, not LIVE_GPU_JOB.")])


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
