# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "atalla==0.1.0a20",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import marimo as mo
    import atalla
    import sys
    sys.path.insert(0, "/marimo/atalla-d30")

    code_box = mo.ui.text(
        kind="password",
        label="Atalla Studio connect code"
    )

    code_box
    return atalla, code_box


@app.cell
def _(atalla, code_box):
    print(
        atalla.login(
            code_box.value,
            relogin=True
        )
    )


@app.cell
def _(atalla):
    print(atalla.status())


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()


