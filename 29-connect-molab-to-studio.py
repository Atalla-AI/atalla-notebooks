# %% 01 — preflight: Python 3.13 and the Atalla SDK (no install, no GPU)
# Notebook 29: connect THIS molab notebook to Atalla Studio, the way wandb.login() connects a notebook to W&B.
# Paste each "# %%" block into its own molab cell and run top to bottom. No token belongs in any cell: the Connect code goes into the
# hidden box in cell 02 at run time. Nothing is uploaded; Studio pulls bounded results through the encrypted relay when you ask.
import sys
from importlib import metadata

import marimo as mo

STUDIO = "https://atalla-ai-studio.web.app/app"
SETTINGS = f"{STUDIO}/settings/runtime"
WORKSPACE = f"{STUDIO}/workspace"

try:
    sdk_version = metadata.version("atalla-ai")
except metadata.PackageNotFoundError:
    sdk_version = None
mo.stop(sys.version_info[:2] != (3, 13) or sdk_version is None,
        mo.md("Need molab Python 3.13 with `atalla-ai` in the notebook's packages (0.1.0a20 or newer)."))
mo.md(f"Python {sys.version.split()[0]} · atalla-ai `{sdk_version}`")

# %% 02 — paste the Connect code (hidden)
# In Studio: sign in, open Settings -> Runtime, press "Connect molab GPU", copy the code. It belongs to that one Studio session.
connect_code = mo.ui.text(kind="password", label="Atalla Studio Connect code", full_width=True)
connect = mo.ui.run_button(label="Connect Studio")
mo.vstack([mo.md(f"1. Open [Studio runtime settings]({SETTINGS}) and copy a Connect code.  \n2. Paste it below and press **Connect Studio**."),
           connect_code, connect])

# %% 03 — connect (atalla.login when the SDK has it, otherwise the same worker it wraps)
from atalla.runtime import cloud_worker


def open_session(value):
    import atalla

    if hasattr(atalla, "login"):   # atalla.login exists from the first release after 0.1.0a20
        return atalla.login(value, relogin=True)
    cloud_worker.parse_code(value)
    return cloud_worker.start(value)


mo.stop(not connect.value, mo.md("Paste the code, then press **Connect Studio**."))
_value = (connect_code.value or "").strip()
mo.stop(not _value.startswith("atalla1."), mo.md("That is not an Atalla Connect code. Copy it again from Studio."))
try:
    session_state = open_session(_value)
except cloud_worker.CloudError as problem:
    mo.stop(True, mo.md(f"Not connected: {problem}. Create a new code in Studio and try again."))
mo.md(f"**Studio relay:** `{session_state.get('state')}`")

# %% 04 — wait until Studio can see this notebook (state only; the code is never shown)
import time

_deadline = time.monotonic() + 30
while time.monotonic() < _deadline and cloud_worker.status().get("state") not in ("CONNECTED", "FAILED", "STOPPED"):
    time.sleep(1)
relay_state = cloud_worker.status().get("state")
mo.md(f"**Relay state:** `{relay_state}`" + ("" if relay_state == "CONNECTED" else " — create a new code in Studio and run cells 02-03 again."))

# %% 05 — open the Studio views (links open in a new browser tab; a remote notebook cannot open a tab on your computer)
mo.stop(relay_state != "CONNECTED", mo.md("Not connected yet."))
mo.md(f"""
**Connected.** Open Studio in a new tab (sign in with the same account that created the code):

- [GPU workspace]({WORKSPACE}) — ask about the datasets resident on this GPU
- [GPU analytics]({STUDIO}/analytics) — measured RAPIDS results and charts
- [Runtime settings]({SETTINGS}) — connection state

Results are computed here on the GPU. Studio receives only the bounded, typed answers it asks for.
""")

# %% 06 — disconnect when finished (ends the relay worker; resident GPU data is not touched)
disconnect = mo.ui.run_button(label="Disconnect Studio")
disconnect

# %% 07 — apply the disconnect button
if disconnect.value:
    _ended = cloud_worker.stop()
    mo.md(f"**Studio relay:** `{_ended.get('state')}`. Resident GPU data and the model were not touched.")
else:
    mo.md("Press **Disconnect Studio** above to end the relay worker.")
