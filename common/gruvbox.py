"""Gruvbox medium (light/dark) тема для Plotly. Використання:

    from common.gruvbox import use_gruvbox
    use_gruvbox("dark")  # або "light"
"""

import plotly.graph_objects as go
import plotly.io as pio

_PALETTES = {
    "dark": {
        "bg": "#282828",
        "bg_soft": "#3c3836",
        "grid": "#504945",
        "fg": "#ebdbb2",
        "fg_soft": "#a89984",
        "colors": [
            "#fb4934", "#b8bb26", "#fabd2f", "#83a598",
            "#d3869b", "#8ec07c", "#fe8019", "#d65d0e",
        ],
    },
    "light": {
        "bg": "#fbf1c7",
        "bg_soft": "#ebdbb2",
        "grid": "#d5c4a1",
        "fg": "#3c3836",
        "fg_soft": "#7c6f64",
        "colors": [
            "#cc241d", "#98971a", "#d79921", "#458588",
            "#b16286", "#689d6a", "#d65d0e", "#928374",
        ],
    },
}


def _make_template(mode: str) -> go.layout.Template:
    p = _PALETTES[mode]
    axis = dict(
        gridcolor=p["grid"],
        linecolor=p["grid"],
        zerolinecolor=p["grid"],
        tickfont=dict(color=p["fg_soft"]),
        title=dict(font=dict(color=p["fg"])),
        automargin=True,
    )
    return go.layout.Template(
        layout=go.Layout(
            paper_bgcolor=p["bg"],
            plot_bgcolor=p["bg_soft"],
            font=dict(color=p["fg"], family="Fira Code, JetBrains Mono, monospace"),
            title=dict(font=dict(color=p["fg"], size=18)),
            colorway=p["colors"],
            xaxis=axis,
            yaxis=axis,
            legend=dict(bgcolor=p["bg"], bordercolor=p["grid"], font=dict(color=p["fg"])),
            hoverlabel=dict(bgcolor=p["bg_soft"], font=dict(color=p["fg"])),
            margin=dict(t=60, r=30, b=50, l=60),
        )
    )


pio.templates["gruvbox_dark"] = _make_template("dark")
pio.templates["gruvbox_light"] = _make_template("light")


def use_gruvbox(mode: str = "dark") -> None:
    """Встановити тему gruvbox medium як типову для plotly ("dark" або "light")."""
    if mode not in _PALETTES:
        raise ValueError('mode має бути "dark" або "light"')
    pio.templates.default = f"gruvbox_{mode}"
