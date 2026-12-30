# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "atalla==0.1.0a22",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import marimo as mo
    import atalla

    code_box = mo.ui.text(kind="password", label="Atalla Studio connect code")
    code_box
    return atalla, code_box, mo


@app.cell
def _(atalla, code_box):
    # backend="asgi" checks, in a separate interpreter, that the replacement worker can start before the running one is stopped.
    # If it cannot (for example a missing compiled module after a sandbox restore) the state says FAILED and the old relay keeps running.
    state = atalla.login(code_box.value, relogin=True, backend="asgi") if code_box.value else "paste the connect code above"
    state
    return


@app.cell
def _(atalla):
    atalla.status()
    return


if __name__ == "__main__":
    app.run()
