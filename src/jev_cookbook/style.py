"""Notebook style: TypeSafe palette, matplotlib theme, run-mode header, chart helpers.

Notebooks use it like this::

    from jev_cookbook.style import apply_style, run_header, show_answer

    apply_style()
    run_header(7, "Triage support tickets", "synthetic")

Everything here is plain Python plus numpy and matplotlib. Importing the module changes no
global state (no rcParams, no colormap registration); call :func:`apply_style` for that.
The chart helpers build non-pyplot ``Figure`` objects, never call ``plt.show()``, and work
on the headless ``Agg`` backend. They apply the theme themselves, so they look the same
whether or not :func:`apply_style` was called.

Answers are read by duck typing, with the attribute names of the typed answers in the
TypeSafe SDK: a Choice has ``choice``, ``probabilities`` and ``confidence``; a Score has
``score``, ``probabilities``, ``confidence`` and ``legend``; a Noul has ``noul`` only;
a Box has a ``box`` mapping of normalized edges and optional ``confidence``.
Every answer also has a ``provenance``. This module imports no SDK; its only cookbook dependency is
lightweight shared validation in ``_canonical``.
"""

from __future__ import annotations

import io
import json
import math
import textwrap
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import matplotlib as mpl
import numpy as np
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.markers import MarkerStyle
from matplotlib.text import Text

from ._canonical import is_iso_date

__all__ = [
    "CATEGORICAL",
    "INK",
    "LEGEND_WIDTH",
    "MAGENTA",
    "PANEL",
    "PAPER",
    "PINK",
    "SEQUENTIAL",
    "SEQUENTIAL_CMAP",
    "SYNTHETIC_NOTICE",
    "RunInfo",
    "apply_style",
    "format_answer",
    "plot_answer_probabilities",
    "plot_confusion_matrix",
    "plot_risk_coverage",
    "plot_threshold_sweep",
    "rc_params",
    "run_header",
    "run_header_text",
    "show_answer",
    "style_context",
]

# --- palette -------------------------------------------------------------------------------

PINK = "#F386A1"
INK = "#1E1E1E"
MAGENTA = "#E551BA"
PANEL = "#DEDEDE"
PAPER = "#FEFEFE"

# Categorical order. Pink and ink come from the TypeSafe palette; blue and amber are added
# because pink and magenta alone collapse into one hue for protanopia. Magenta is reserved
# as the highlight colour (score line, chosen threshold) and is not in the cycle.
BLUE = "#1F78A8"
AMBER = "#E8A33D"
CATEGORICAL: tuple[str, ...] = (INK, PINK, BLUE, AMBER)

# Sequential ramp, light to dark, with strictly decreasing lightness (checked in tests).
SEQUENTIAL: tuple[str, ...] = ("#FBE3EA", PINK, "#B0287A", INK)
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("jev_sequential", SEQUENTIAL)

_MARKERS = ("o", "s", "^", "D")


def rc_params() -> dict[str, Any]:
    """The matplotlib rcParams of the cookbook style, as a fresh dict.

    Figure and axes backgrounds are the opaque paper colour, and saving never makes them
    transparent, so a figure stays readable inside GitHub's dark notebook view.
    """
    return {
        "figure.facecolor": PAPER,
        "figure.edgecolor": PAPER,
        "figure.dpi": 100,
        "figure.figsize": (6.4, 4.0),
        "axes.facecolor": PAPER,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=list(CATEGORICAL), marker=list(_MARKERS)),
        "grid.color": PANEL,
        "grid.linewidth": 0.8,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": True,
        "legend.facecolor": PAPER,
        "legend.edgecolor": PANEL,
        "font.size": 10,
        "image.cmap": "jev_sequential",
        "savefig.facecolor": PAPER,
        "savefig.edgecolor": PAPER,
        "savefig.transparent": False,
        "savefig.bbox": "tight",
        "savefig.dpi": 100,
    }


def _register_cmap() -> None:
    if "jev_sequential" not in mpl.colormaps:
        mpl.colormaps.register(SEQUENTIAL_CMAP, name="jev_sequential")


# Figures a chart helper returned in the current notebook cell that have not been displayed yet,
# by id. Each entry holds the figure itself, not a weak reference: a chart from an unassigned
# ``plot_*(...)`` statement has no other owner, so the garbage collector could free it before
# the end of the cell and the cell would show nothing. Holding it also keeps its id from being
# reused by a later figure. Filled only while the notebook display is registered (see
# _register_notebook_display); emptied at the end of every cell, so nothing outlives its cell.
_UNSHOWN: dict[int, Figure] = {}
_DISPLAY_ACTIVE = False


def _inline_backend_shows(root: Any) -> bool:
    """True when matplotlib's inline backend itself displays ``root`` at the end of the cell.

    A figure pyplot manages (``plt.subplots()``) has a canvas manager; under the inline backend
    its own end-of-cell hook displays it, so showing it here as well would be a second image.
    A helper's own ``Figure()`` has no manager, and the inline backend never sees it.
    """
    manager = getattr(getattr(root, "canvas", None), "manager", None)
    return manager is not None and "inline" in str(mpl.get_backend()).lower()


def _keep_display_mark() -> None:
    """Make sure whichever ``Figure`` PNG formatter is active also marks a figure as displayed.

    ``%matplotlib inline`` replaces the formatter :func:`_register_notebook_display` installed
    with matplotlib's own, so ``display(fig)`` would no longer clear the figure from ``_UNSHOWN``
    and the end-of-cell display would show it a second time. Wrap the current formatter (once)
    so it records "displayed" and then delegates, keeping matplotlib's own rendering.
    """
    shell = _shell()
    formatter = getattr(getattr(shell, "display_formatter", None), "formatters", {}).get(
        "image/png"
    )
    if formatter is None:
        return
    current = formatter.type_printers.get(Figure)
    if current is None or current is _figure_png or getattr(current, "_marks_displayed", False):
        return

    def marking(fig: Figure, *args: Any, **kwargs: Any) -> Any:
        _UNSHOWN.pop(id(fig), None)
        return current(fig, *args, **kwargs)

    marking._marks_displayed = True  # type: ignore[attr-defined]
    formatter.for_type(Figure, marking)


def _track(fig: Any) -> Any:
    """Note that a chart helper returned ``fig``, so the cell shows it even if it is not the
    cell's result (see :func:`_show_unshown`). Returns ``fig`` unchanged."""
    if _DISPLAY_ACTIVE:
        _keep_display_mark()
        root = _root_figure_of(fig)
        if isinstance(root, Figure) and not _inline_backend_shows(root):
            _UNSHOWN[id(root)] = root
    return fig


def _root_figure_of(fig: Any) -> Any:
    try:
        return fig.get_figure(root=True)
    except TypeError:  # matplotlib before 3.10: a subfigure's ``figure`` is the root
        return getattr(fig, "figure", fig)
    except AttributeError:
        return fig


def _forget_unshown() -> None:
    """Start of a cell: drop figures left over from a call made outside a cell run, and make
    sure :func:`_close_result_figure` runs before the inline backend's own end-of-cell hook."""
    _UNSHOWN.clear()
    _keep_display_mark()
    shell = _shell()
    callbacks = getattr(getattr(shell, "events", None), "callbacks", {}).get("post_execute")
    if callbacks and _close_result_figure in callbacks and callbacks[0] is not _close_result_figure:
        callbacks.remove(_close_result_figure)
        callbacks.insert(0, _close_result_figure)


def _shell() -> Any:
    try:
        from IPython import get_ipython
    except ImportError:
        return None
    return get_ipython()


def _close_result_figure() -> None:
    """End of cell, before the inline backend's hook: a pyplot figure that is the cell's result
    was already displayed by the formatter, and the inline backend would display it again (it
    shows, then closes, every open pyplot figure). Close it first when that backend would."""
    shell = _shell()
    count = getattr(shell, "execution_count", 0) or 0
    # This cell's result, if it had one: IPython has already advanced the count by now. With
    # history or the output cache off there is no such entry, and the lookup finds nothing.
    outputs = getattr(shell, "user_ns", {}).get("Out")
    result = None
    if isinstance(outputs, dict) and count > 1:
        result = outputs.get(count - 1)
    if not isinstance(result, Figure):
        return
    root = _root_figure_of(result)
    if not _inline_backend_shows(root):
        return
    try:
        from matplotlib_inline.config import InlineBackend

        if not InlineBackend.instance().close_figures:
            return
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.close(root)


def _show_unshown(result: Any = None) -> None:
    """After a cell, display every helper figure the cell made but did not display.

    A figure reaches the notebook through the PNG formatter only when it is the cell's result,
    so a cell that ends with a ``print`` after its ``plot_*`` call used to commit no image at all,
    with every check green (#232). Running after the cell, this shows such a figure once, below
    the cell's printed output. Whether a figure was the cell's result is decided here from the
    result itself (``result.result``), not from the formatter, because ``%matplotlib inline``
    replaces the formatter and a figure it formats would otherwise be shown a second time.
    """
    figures = dict(_UNSHOWN)
    _UNSHOWN.clear()
    shown = getattr(result, "result", None)
    if isinstance(shown, Figure):
        figures.pop(id(_root_figure_of(shown)), None)
    if not figures:
        return
    from IPython.display import display

    for fig in figures.values():
        display(fig)


def _figure_png(fig: Figure) -> bytes:
    """The figure as PNG bytes, drawn with the Agg canvas (no pyplot, no GUI backend)."""
    _UNSHOWN.pop(id(fig), None)  # displayed: the end-of-cell display must not repeat it
    buffer = io.BytesIO()
    FigureCanvasAgg(fig)  # a non-pyplot Figure has no canvas that can print PNG yet
    fig.savefig(buffer, format="png", bbox_inches="tight")
    return buffer.getvalue()


def _register_notebook_display() -> None:
    """Under IPython, show a returned ``Figure`` as a PNG without ``%matplotlib inline``.

    The chart helpers return figures that are not registered with pyplot, so the inline
    backend never sees them. This registers a PNG formatter for ``Figure`` on the running
    shell's display formatter, and an end-of-cell hook that displays any figure a chart helper
    returned in the cell but that was not the cell's result (a ``print`` after the ``plot_*``
    call), so statement order in a plotting cell cannot drop a figure. Outside IPython (a
    script, pytest) it does nothing, and so does a missing IPython. Registering twice replaces
    the earlier formatter and hook.
    """
    try:
        from IPython import get_ipython
    except ImportError:
        return
    shell = get_ipython()
    if shell is None or not hasattr(shell, "display_formatter"):
        return
    global _DISPLAY_ACTIVE
    shell.display_formatter.formatters["image/png"].for_type(Figure, _figure_png)
    events = getattr(shell, "events", None)
    if events is not None:
        for name, hook in (
            ("pre_execute", _forget_unshown),
            ("post_execute", _close_result_figure),
            ("post_run_cell", _show_unshown),
        ):
            try:
                events.unregister(name, hook)
            except ValueError:  # not registered yet
                pass
            events.register(name, hook)
        _DISPLAY_ACTIVE = True


def apply_style() -> None:
    """Apply the cookbook style to matplotlib globally (call once, near the top).

    Under IPython (a notebook) it also makes a cell that ends with a returned ``Figure``
    display as a PNG, whether or not ``%matplotlib inline`` was run, and a chart helper's
    figure display once at the end of its cell when the cell ends with something else.
    """
    _register_cmap()
    mpl.rcParams.update(rc_params())
    _register_notebook_display()


@contextmanager
def style_context() -> Iterator[None]:
    """Apply the cookbook style only inside a ``with`` block."""
    _register_cmap()
    with mpl.rc_context(rc_params()):
        yield


def _new_figure(ax: Axes | None, figsize: tuple[float, float]) -> tuple[Figure, Axes]:
    """A themed, opaque, non-pyplot figure (or the figure that owns ``ax``)."""
    if ax is not None:
        fig = ax.figure
    else:
        with style_context():
            fig = Figure(figsize=figsize, layout="constrained")
            ax = fig.subplots()
    fig.patch.set_facecolor(PAPER)
    fig.patch.set_alpha(1.0)
    ax.set_facecolor(PAPER)
    return fig, ax


# --- run-mode header -----------------------------------------------------------------------

SYNTHETIC_NOTICE = (
    "Metrics in this run are checks that the pipeline works. They are not Jev results."
)

_MODES = ("synthetic", "scripted", "recorded", "live")


@dataclass(frozen=True)
class RunInfo:
    """The situation a notebook ran in.

    ``mode`` is one of ``synthetic`` (offline replay of synthetic fixtures), ``scripted``
    (offline scripted backend), ``recorded`` (offline replay of recorded fixtures; needs
    ``model`` and ``recorded_on``) or ``live`` (calls made now; needs ``model``).
    ``n_examples`` is an optional sample size, stated in every header: as the size of the
    fixture sample the pipeline check ran on (synthetic, scripted), or as the sample the
    numbers describe (recorded, live).
    ``recorded_until`` (recorded only) is the last capture date when the fixtures were
    recorded on several days; the header then says "between ``recorded_on`` and
    ``recorded_until``".
    """

    mode: str
    model: str | None = None
    recorded_on: str | None = None
    n_examples: int | None = None
    recorded_until: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in _MODES:
            raise ValueError(f"unknown run mode {self.mode!r}; expected one of {list(_MODES)}")
        if self.n_examples is not None and (
            isinstance(self.n_examples, bool)
            or not isinstance(self.n_examples, int)
            or self.n_examples < 1
        ):
            raise ValueError("n_examples must be a positive integer")
        if self.recorded_until and self.mode != "recorded":
            raise ValueError("recorded_until only applies to a recorded run")
        if self.mode in ("synthetic", "scripted"):
            if self.model or self.recorded_on:
                raise ValueError(
                    f"a {self.mode} run was not produced by a model: "
                    "do not pass model or recorded_on"
                )
        elif self.mode == "recorded":
            if not self.model or not self.recorded_on:
                raise ValueError("a recorded run needs both model and recorded_on")
            for name in ("recorded_on", "recorded_until"):
                value = getattr(self, name)
                if value is not None and not is_iso_date(value):
                    raise ValueError(f"{name} must be a date as YYYY-MM-DD, got {value!r}")
            if self.recorded_until and self.recorded_until < self.recorded_on:
                raise ValueError("recorded_until must not be earlier than recorded_on")
        else:
            if not self.model:
                raise ValueError("a live run needs model")
            if self.recorded_on:
                raise ValueError("a live run has no recorded_on")


def _plural(n: int) -> str:
    return f"{n} example" if n == 1 else f"{n} examples"


def _info_from_backend(backend: Any, n_examples: int | None) -> RunInfo:
    """A :class:`RunInfo` read from a backend's ``mode``, ``model`` and ``recorded_dates``."""
    try:
        mode = backend.mode
    except AttributeError:
        raise TypeError(
            f"{type(backend).__name__} has no 'mode'; expected a jev_cookbook backend"
        ) from None
    if mode in ("synthetic", "scripted"):
        # Nothing a model produced is in these runs, so the backend's model name is not shown.
        return RunInfo(mode, n_examples=n_examples)
    if mode == "live":
        return RunInfo(mode, getattr(backend, "model", None), n_examples=n_examples)
    if mode == "recorded":
        dates = sorted(getattr(backend, "recorded_dates", ()) or ())
        if not dates:
            raise ValueError("a recorded backend must have at least one recorded date")
        return RunInfo(
            mode,
            getattr(backend, "model", None),
            dates[0],
            n_examples,
            dates[-1] if dates[-1] != dates[0] else None,
        )
    raise ValueError(f"unknown run mode {mode!r}; expected one of {list(_MODES)}")


def run_header_text(
    recipe: int | str,
    title: str,
    mode: str | RunInfo | None = None,
    *,
    model: str | None = None,
    recorded_on: str | None = None,
    n_examples: int | None = None,
    backend: Any = None,
) -> str:
    """The header text :func:`run_header` prints (three lines, plain text)."""
    if backend is not None:
        if mode is not None or model or recorded_on:
            raise ValueError("pass either a backend or mode, model and recorded_on, not both")
        info = _info_from_backend(backend, n_examples)
    elif mode is None:
        raise ValueError("pass a mode, a RunInfo or a backend")
    elif isinstance(mode, RunInfo):
        if model or recorded_on or n_examples is not None:
            raise ValueError("pass model, recorded_on and n_examples inside the RunInfo")
        info = mode
    else:
        info = RunInfo(mode, model, recorded_on, n_examples)
    number = f"{recipe:02d}" if isinstance(recipe, int) else str(recipe)
    first = f"Recipe {number}: {title}"
    sample = f" of {_plural(info.n_examples)}" if info.n_examples is not None else ""
    counted = _plural(info.n_examples) if info.n_examples is not None else "examples"
    when = (
        f"between {info.recorded_on} and {info.recorded_until}"
        if info.recorded_until and info.recorded_until != info.recorded_on
        else f"on {info.recorded_on}"
    )
    pipeline = (
        f", pipeline check on a fixture sample of {_plural(info.n_examples)}"
        if info.n_examples is not None
        else ""
    )
    if info.mode == "synthetic":
        second = f"Mode: offline replay of synthetic fixtures{pipeline}"
        third = SYNTHETIC_NOTICE
    elif info.mode == "scripted":
        second = f"Mode: offline, scripted backend{pipeline}"
        third = SYNTHETIC_NOTICE
    elif info.mode == "recorded":
        second = "Mode: offline replay of recorded fixtures"
        third = (
            f"The answers were captured from real Jev calls to model {info.model} "
            f"{when}. Any numbers below describe only that recorded sample"
            f"{sample}."
        )
    else:
        second = "Mode: live"
        third = (
            f"Calls are being made now to model {info.model}. "
            f"Any numbers below describe only the {counted} in this run."
        )
    return "\n".join((first, second, third))


def run_header(
    recipe: int | str,
    title: str,
    mode: str | RunInfo | None = None,
    *,
    model: str | None = None,
    recorded_on: str | None = None,
    n_examples: int | None = None,
    backend: Any = None,
) -> None:
    """Print the recipe number, title, run mode and what that mode means. Returns ``None``.

    Use :func:`run_header_text` for the same text as a string. Returning ``None`` means a
    cell that ends with this call shows no second, echoed output.

    ``mode`` is ``"synthetic"``, ``"scripted"``, ``"recorded"`` or ``"live"``, or a
    :class:`RunInfo`. Recorded runs need ``model`` and ``recorded_on``; live runs need
    ``model``. ``n_examples`` adds the sample size to every mode (for synthetic and scripted
    runs, the size of the fixture sample the pipeline check ran on).

    Instead of a mode, pass ``backend=`` (any object with ``mode``, ``model`` and, for
    recorded runs, ``recorded_dates``, such as the backends of ``jev_cookbook.backends``):
    the header is then read from it, and a recorded backend with several dates says
    "between FIRST and LAST". The text never states or implies quality, latency or cost.
    """
    text = run_header_text(
        recipe,
        title,
        mode,
        model=model,
        recorded_on=recorded_on,
        n_examples=n_examples,
        backend=backend,
    )
    print(text)


# --- one typed answer ----------------------------------------------------------------------

_BAR_WIDTH = 20

# The default console wrap width for a Score level's legend text (see format_answer and
# show_answer), matching this repository's ruff line-length (pyproject.toml) so printed
# notebook output lines up with the width the rest of the codebase is formatted to. It is a
# fixed column count, never a terminal width: output is identical on every platform and in
# every terminal size, including a notebook's saved HTML/plain-text output.
LEGEND_WIDTH = 100


def _bar(p: float) -> str:
    return "#" * round(max(0.0, min(1.0, float(p))) * _BAR_WIDTH)


def _provenance(answer: Any) -> str:
    value = getattr(answer, "provenance", None)
    if value is None:
        return "not stated"
    source = getattr(value, "source", None)
    if source is None:
        return str(value)
    model, date = getattr(value, "model", None), getattr(value, "date", None)
    details = ", ".join(str(x) for x in (model, date) if x)
    return f"{source} ({details})" if details else str(source)


def _kind(answer: Any) -> str:
    for name in ("choice", "score", "noul", "box"):
        if hasattr(answer, name):
            return name
    raise TypeError(
        f"cannot display {type(answer).__name__}: expected an answer with a "
        "'choice', 'score', 'noul' or 'box' attribute"
    )


def _level_value(key: Any) -> int | None:
    try:
        return int(key)
    except (TypeError, ValueError):
        return None


def _ordered_levels(probabilities: Mapping[Any, Any]) -> list[Any]:
    """Level keys sorted by integer value (``2`` before ``10``); as given if any is not one."""
    keys = list(probabilities)
    values = [_level_value(k) for k in keys]
    if any(v is None for v in values):
        return keys
    return [k for _, k in sorted(zip(values, keys, strict=True), key=lambda vk: vk[0])]


def _legend_text(value: Any) -> str:
    """A legend value as one readable line: text as is, an object or array as compact JSON."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def _level_label(answer: Any, level: Any) -> str:
    legend = dict(getattr(answer, "legend", None) or {})
    name = _legend_text(legend.get(level, legend.get(str(level), "")))
    return f"{level} {name}".strip()


def _wrap_level_line(label: str, suffix: str, width: int | None) -> str:
    """One Score level's printed line: ``label`` ("LEVEL name"), then ``suffix`` (the two
    spaces, probability and bar), wrapped to ``width`` columns.

    Only the legend name wraps, never the level number: continuation lines are indented to
    line up under where the name starts, not under the two-space margin. ``suffix`` is never
    split and always ends the last line, so the probability and bar stay readable at a glance.
    Wrapping is at word boundaries only (``textwrap``, with long words and hyphenated words
    kept whole), so a legend written as full sentences wraps the way a reader would wrap it
    by hand; a single word longer than ``width`` is left on its own, unbroken, line.

    ``width=None`` disables wrapping: the label prints on one line, however long, exactly as
    this module did before ``width`` existed. A label that already fits in ``width`` columns
    (the common case for a short legend) also prints as exactly one line, byte-identical to
    the unwrapped form, so a short legend's output does not change.
    """
    indent = "  "
    level_part, _, name = label.partition(" ")
    if not name:
        return f"{indent}{level_part}{suffix}"
    prefix = f"{indent}{level_part} "
    if width is None:
        return f"{prefix}{name}{suffix}"
    hang = " " * len(prefix)
    wrapped = textwrap.wrap(
        name,
        width=max(width - len(prefix), 1),
        break_long_words=False,
        break_on_hyphens=False,
    ) or [""]
    lines = [prefix + wrapped[0]]
    lines.extend(hang + piece for piece in wrapped[1:])
    lines[-1] += suffix
    return "\n".join(lines)


def format_answer(answer: Any, *, width: int | None = LEGEND_WIDTH) -> str:
    """One typed answer as readable text (the string :func:`show_answer` prints).

    ``width`` wraps a Score level's legend text in the printed line; it has no effect on a
    Choice, Noul or Box, none of which has a legend. The default, :data:`LEGEND_WIDTH`, wraps
    a legend written as full sentences (as ``score.md`` encourages) onto several lines rather
    than printing one very long line; pass ``width=None`` for the full legend on one line
    however long, or any other column count. Wrapping only changes how this function prints
    ``answer.legend``; the legend itself, what is sent to Jev, and what a replay key compares
    are never touched. A legend that already fits in ``width`` columns, and every Choice and
    Noul answer, prints exactly as :func:`format_answer` printed it before ``width`` existed.
    Box coordinates stay normalized to 0–1; missing confidence is shown as unknown.
    """
    kind = _kind(answer)
    lines: list[str] = []
    if kind == "choice":
        lines.append(f"Choice: {answer.choice} (confidence {float(answer.confidence):.2f})")
        probs = dict(answer.probabilities)
        label_width = max((len(str(k)) for k in probs), default=0)
        for option, p in sorted(probs.items(), key=lambda kv: -float(kv[1])):
            lines.append(f"  {str(option):<{label_width}}  {float(p):.2f}  {_bar(p)}")
    elif kind == "score":
        score, conf = float(answer.score), float(answer.confidence)
        lines.append(f"Score: {score:.2f} (confidence {conf:.2f})")
        probs = dict(answer.probabilities)
        for level in _ordered_levels(probs):
            p = probs[level]
            suffix = f"  {float(p):.2f}  {_bar(p)}"
            lines.append(_wrap_level_line(_level_label(answer, level), suffix, width))
    elif kind == "box":
        confidence = getattr(answer, "confidence", None)
        conf = "unknown" if confidence is None else f"{float(confidence):.2f}"
        lines.append(f"Box: normalized coordinates (confidence {conf})")
        edges = ("top", "bottom", "left", "right")
        lines.append("  " + ", ".join(f"{edge}={float(answer.box[edge]):.2f}" for edge in edges))
    else:
        lines.append(f"Noul: {float(answer.noul):.2f} probability of yes (0 is no, 1 is yes)")
    lines.append(f"Provenance: {_provenance(answer)}")
    return "\n".join(lines)


def show_answer(answer: Any, *, width: int | None = LEGEND_WIDTH) -> None:
    """Print one typed answer readably (returns ``None``; :func:`format_answer` gives the text).

    ``width`` is forwarded to :func:`format_answer`; see there for what it wraps.
    """
    print(format_answer(answer, width=width))


# --- charts --------------------------------------------------------------------------------


def _as_1d(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence")
    return arr


def _shorten(text: str, width: int = 28) -> str:
    return text if len(text) <= width else text[: width - 3].rstrip() + "..."


# Confusion-matrix tick labels longer than this many characters are abbreviated, unless
# abbreviating would make two different labels look the same (see plot_confusion_matrix).
_TICK_WIDTH = 14


def _luminance(rgb: Sequence[float]) -> float:
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(float(c)) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(lum_a: float, lum_b: float) -> float:
    hi, lo = max(lum_a, lum_b), min(lum_a, lum_b)
    return (hi + 0.05) / (lo + 0.05)


def _text_colour(background: Sequence[float]) -> str:
    """Ink or paper, whichever has the higher WCAG contrast against ``background``."""
    lum = _luminance(background)
    ink = _contrast(lum, _luminance(to_rgb(INK)))
    paper = _contrast(lum, _luminance(to_rgb(PAPER)))
    return INK if ink >= paper else PAPER


def _tick_names(labels: Sequence[Any]) -> tuple[list[str], bool]:
    """Tick text for one axis: abbreviated, unless that would merge two different labels.

    Returns the names and whether the abbreviation was given up (the labels are then whole).
    """
    full = [str(x) for x in labels]
    names = [_shorten(x, _TICK_WIDTH) for x in full]
    if len(set(names)) < len(set(full)):
        return full, True
    return names, False


def plot_confusion_matrix(
    counts: Any,
    labels: Sequence[str] | None = None,
    *,
    row_labels: Sequence[str] | None = None,
    col_labels: Sequence[str] | None = None,
    row_axis_title: str = "Gold",
    col_axis_title: str = "Predicted",
    normalize: bool = False,
    title: str | None = None,
    ax: Axes | None = None,
) -> Figure:
    """Confusion matrix. ``counts[i][j]`` is gold label i predicted as label j.

    ``normalize=True`` shows each row as a fraction of its gold label's total. Cells are
    annotated with the numbers, so colour is never the only carrier of the value. Returns
    the ``Figure`` (the one that owns ``ax`` when ``ax`` is given).

    ``counts`` may instead be any object with ``.labels`` and ``.matrix`` (such as the
    evaluation toolkit's ``ConfusionMatrix``); ``labels`` then defaults to ``.labels``.

    ``labels`` names both axes. For a table whose rows and columns are different quantities
    (gold content against the final action, say) pass ``row_labels`` and ``col_labels``
    instead, and ``row_axis_title`` and ``col_axis_title`` to name the axes; ``counts`` is
    then ``len(row_labels)`` rows by ``len(col_labels)`` columns. Either one defaults to
    ``labels``, and the titles default to ``"Gold"`` (rows) and ``"Predicted"`` (columns).
    Passing explicit ``labels`` together with both axis overrides raises ``ValueError``;
    implicit labels from a matrix object may be overridden on both axes.
    A table's own figure (when ``ax`` is not given) is sized from its cell counts and then
    grown as needed to fit the text and keep the matrix readable. A rectangular figure grows
    for its tick labels, axis labels and title. A square figure grows for its whole row and
    column labels (and the axis labels), and its axes stay square. Whole tick labels get
    extra space if they would take over half the width or height. A square figure's title
    that would run past the figure edge is wrapped at word boundaries above the matrix, and
    the figure grows taller by the extra lines, so the matrix is never shrunk and the title
    is never truncated; a single word too long for the figure widens it instead (#683,
    https://github.com/Jev-Engineering/cookbook/issues/683). Explicit line breaks are kept.
    They get the same extra height as wrapped lines, even when the title fits on the canvas
    by squeezing the matrix. A one-line title that fits leaves the figure size unchanged.

    A label longer than 14 characters is abbreviated to its first 11 plus ``...``. If that
    would make two different labels on an axis render as the same tick, no label on that axis
    is abbreviated, so an axis never carries two identical names. Whole labels on the columns
    are also stood on end; whole labels on the rows are not rotated.
    """
    if labels is not None and row_labels is not None and col_labels is not None:
        raise ValueError("labels cannot be combined with both row_labels and col_labels")
    if hasattr(counts, "matrix") and hasattr(counts, "labels"):
        if labels is None:
            labels = counts.labels
        counts = counts.matrix
    rows = labels if row_labels is None else row_labels
    cols = labels if col_labels is None else col_labels
    if rows is None or cols is None:
        missing = " and ".join(
            name for name, value in (("row_labels", rows), ("col_labels", cols)) if value is None
        )
        raise ValueError(
            "labels are required unless counts has .labels and .matrix; "
            f"no labels were given for {missing} (pass labels for both axes, or "
            "row_labels and col_labels)"
        )
    arr = np.asarray(counts, dtype=float)
    n_rows, n_cols = len(rows), len(cols)
    if arr.shape != (n_rows, n_cols):
        raise ValueError(
            f"counts must be {n_rows}x{n_cols} (one row per row label, one column per "
            f"column label; labels names both axes, row_labels and col_labels one each), "
            f"got shape {arr.shape}"
        )
    shown = arr
    if normalize:
        totals = arr.sum(axis=1, keepdims=True)
        shown = np.divide(arr, totals, out=np.zeros_like(arr), where=totals > 0)
    own_figure = ax is None
    fig, ax = _new_figure(ax, (max(4.0, 0.9 * n_cols + 2.5), max(4.0, 0.9 * n_rows + 2.5)))
    with style_context():
        vmax = float(shown.max()) if shown.max() > 0 else 1.0
        ax.imshow(shown, cmap=SEQUENTIAL_CMAP, vmin=0.0, vmax=vmax)
        ax.grid(False)
        # Each axis is checked on its own: a collision among the row labels says nothing
        # about the column labels. Whole labels on the columns are stood on end so long names
        # do not run into each other.
        row_names, _ = _tick_names(rows)
        col_names, col_whole = _tick_names(cols)
        ax.set_xticks(range(n_cols), labels=col_names, rotation=90 if col_whole else 0)
        ax.set_yticks(range(n_rows), labels=row_names)
        ax.set_xlabel(col_axis_title)
        ax.set_ylabel(row_axis_title)
        for i in range(n_rows):
            for j in range(n_cols):
                value = shown[i, j]
                colour = _text_colour(SEQUENTIAL_CMAP(value / vmax)[:3])
                text = f"{value:.2f}" if normalize else f"{round(value)}"
                ax.text(j, i, text, ha="center", va="center", color=colour)
        for spine in ax.spines.values():
            spine.set_visible(True)
        heading = ax.set_title(title) if title else None
    if own_figure and heading is not None and "\n" in heading.get_text():
        # Reserve the extra line heights before constrained layout can squeeze the
        # matrix to make room for them or give up on a very tall title.
        renderer = FigureCanvasAgg(fig).get_renderer()
        original = heading.get_text()
        height = heading.get_window_extent(renderer).height
        heading.set_text("M")
        extra = height - heading.get_window_extent(renderer).height
        if n_rows == n_cols:
            # Size the one-line square for whole tick labels first. Otherwise the
            # extra height can let a long column label fit by squeezing the matrix.
            _grow_to_fit_text(fig, ax, None)
        heading.set_text(original)
        fig.set_figheight(fig.get_figheight() + extra / fig.dpi)
    if own_figure and n_rows != n_cols:
        _grow_to_fit_text(fig, ax, heading)
    elif own_figure:
        # Measuring runs the layout engine, which changes how the figure's first draw
        # comes out. Probe a copy, and keep the original (so a square that already fits is
        # rendered exactly as before) unless the copy had to change. The labels are grown
        # for first, without the title (the probe's centre title is empty: the cookbook
        # style places the real one at the left). The title is then wrapped, not measured
        # for growth, so the matrix keeps its size (#683).
        probe = deepcopy(fig)
        probe_ax = probe.axes[0]
        _grow_to_fit_text(probe, probe_ax, None)
        changed = not np.array_equal(probe.get_size_inches(), fig.get_size_inches())
        if heading is not None:
            changed = (
                _wrap_square_title(probe, probe_ax, _title_artist(probe_ax, heading)) or changed
            )
        if changed:
            fig = probe
    return _track(fig)


def _title_artist(ax: Axes, heading: Text) -> Text:
    """The title ``Text`` of ``ax`` that matches ``heading`` (taken from another copy)."""
    for child in ax.get_children():
        if (
            isinstance(child, Text)
            and child.get_text() == heading.get_text()
            and child.get_horizontalalignment() == heading.get_horizontalalignment()
            and tuple(child.get_position()) == tuple(heading.get_position())
        ):
            return child
    raise LookupError("the copied figure has no title matching the original")


def _wrap_words(text: str, fits: Any) -> str:
    """Greedy word wrap: each line takes as many whole words as ``fits(line)`` allows.

    Lines break only between words; a word is never split, so a word that is too long for
    the width alone keeps its own line. Line breaks already in ``text`` are kept.
    """
    out: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            out.append("")
            continue
        line = words[0]
        for word in words[1:]:
            candidate = f"{line} {word}"
            if fits(candidate):
                line = candidate
            else:
                out.append(line)
                line = word
        out.append(line)
    return "\n".join(out)


def _wrap_square_title(
    fig: Figure, ax: Axes, heading: Text, rounds: int = 12, pad_px: float = 2.0
) -> bool:
    """Wrap a square table's title above the matrix so it fits inside ``fig`` (#683).

    Returns ``False``, and changes nothing, when a one-line title already fits the figure.
    Otherwise the title is wrapped at word boundaries to the width between its left
    end and the figure's right edge. Line breaks already in the title are kept, and a word is
    never split.

    The vertical rule is the same for wrapped lines and explicit line breaks.
    The figure grows taller until the whole title sits inside the canvas,
    above the matrix, and the matrix is at least as large as it was with a one-line title.
    Height is judged from the title's own extent, not from the layout engine's matrix size,
    because a collapsed layout can leave the matrix at stale dimensions while the title runs
    past the top. The figure grows wider only if a single word is wider than the figure
    allows. The matrix axes keep their equal aspect throughout.
    """
    original = heading.get_text()
    if not original.strip():
        return False
    annotations = [(text, text.get_in_layout()) for text in ax.texts]
    for text, _ in annotations:
        text.set_in_layout(False)
    FigureCanvasAgg(fig)
    layout = fig.get_layout_engine()

    def settle() -> Any:
        # Lay out twice: the first pass places the title for the new text, and only the
        # second reserves the top margin it really needs (what a draw would show).
        for _ in range(2):
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="constrained_layout not applied", category=UserWarning
                )
                layout.execute(fig)
            renderer = fig.canvas.get_renderer()
            ax.get_tightbbox(renderer, for_layout_only=True, bbox_extra_artists=[])
        return renderer

    try:
        renderer = settle()
        box = heading.get_window_extent(renderer)
        inside_x = 0.0 <= box.x0 and box.x1 <= fig.bbox.width
        inside_y = 0.0 <= box.y0 and box.y1 <= fig.bbox.height
        # Explicit lines can fit only because constrained layout shrank the matrix
        # until its annotations overlap. Check them against the one-line size below.
        if inside_x and inside_y and "\n" not in original:
            return False
        # Measure against one line that fits. Even the first word can be wide
        # enough to squeeze the reference matrix, so use a short stand-in then.
        heading.set_text(original.split()[0])
        if heading.get_window_extent(renderer).x1 > fig.bbox.width:
            heading.set_text("M")
        renderer = settle()
        reference = ax.get_window_extent(renderer)
        target_w, target_h = reference.width, reference.height
        heading.set_text(original)
        rewrapped = False
        for _ in range(rounds):
            limit = fig.bbox.width - pad_px

            def fits(line: str, renderer: Any = renderer, limit: float = limit) -> bool:
                heading.set_text(line)
                return heading.get_window_extent(renderer).x1 <= limit

            heading.set_text(_wrap_words(original, fits))
            renderer = settle()
            box = heading.get_window_extent(renderer)
            matrix = ax.get_window_extent(renderer)
            over_x = max(0.0, box.x1 - (fig.bbox.width - pad_px), -box.x0)
            # The axes keep an equal aspect, so a matrix squeezed by the taller top margin is
            # short by the same amount on both sides; only more height gives it back.
            short = max(0.0, target_w - matrix.width, target_h - matrix.height)
            # The title's own extent decides the height, since a collapsed layout can leave
            # the matrix at stale dimensions while the title runs past the top. It must lie
            # inside the canvas and above the matrix.
            over_y = max(
                0.0,
                box.y1 - (fig.bbox.height - pad_px),
                pad_px - box.y0,
                matrix.y1 - box.y0,
            )
            if over_x <= 0.0 and over_y <= 0.0 and short <= 0.5:
                return True
            w, h = fig.get_size_inches()
            if (short > 0.5 and over_x <= 0.0) or over_y > 0.0:
                # A word sticking out sideways can squeeze the matrix too. Let the
                # width adjustment below handle that before adding height for a
                # short matrix. Vertical overflow always needs room immediately.
                extra = max(
                    short + pad_px if short > 0.5 else 0.0,
                    2 * (over_y + pad_px) if over_y > 0.0 else 0.0,
                )
                fig.set_size_inches(w, h + extra / fig.dpi)
                rewrapped = False
            elif not rewrapped:
                # The wrap was measured before the last layout moved the title; wrap again
                # where it now starts before widening anything.
                rewrapped = True
            else:
                # Only a single word wider than the figure allows is left over. Constrained
                # layout re-centres the axes, so widen by twice the overflow.
                fig.set_size_inches(w + 2 * (over_x + pad_px) / fig.dpi, h)
                rewrapped = False
            renderer = settle()
        # Never leave a title cut off: if the rounds ran out, grow for whatever still
        # overflows (growing only enlarges the matrix).
        _grow_to_fit_text(fig, ax, heading)
        return True
    finally:
        for text, in_layout in annotations:
            text.set_in_layout(in_layout)


def _grow_to_fit_text(
    fig: Figure, ax: Axes, heading: Text | None, rounds: int = 4, pad_px: float = 2.0
) -> None:
    """Enlarge a confusion matrix until its tick labels, axis labels and title fit.

    ``heading`` is the title to measure. A rectangular table passes its title; a square
    table passes none, because its title is wrapped instead (see :func:`_wrap_square_title`).

    Cell annotations sit inside the axes. Exclude them while computing constrained layout,
    and measure only the decorations that can overflow the figure. Executing the layout
    engine directly avoids a full draw, including a draw of every annotation, when the
    initial figure already fits. The annotations' layout flags are restored before returning.
    """
    rows, cols = ax.get_yticklabels(), ax.get_xticklabels()
    labels = [*cols, *rows, ax.xaxis.label, ax.yaxis.label]
    if heading is not None:
        labels.append(heading)
    annotations = [(text, text.get_in_layout()) for text in ax.texts]
    for text, _ in annotations:
        text.set_in_layout(False)
    # Give the layout engine a renderer without falling back to drawing the whole figure.
    FigureCanvasAgg(fig)
    layout = fig.get_layout_engine()
    try:
        # A whole tick label can fit by squeezing the matrix until the counts
        # overlap. Reserve at least half of each side for the square and its
        # other decorations, including when the columns are rotated.
        if len(rows) == len(cols):
            renderer = fig.canvas.get_renderer()
            width = max(
                (
                    t.get_window_extent(renderer).width
                    for t in rows
                    if len(t.get_text()) > _TICK_WIDTH
                ),
                default=0,
            )
            height = max(
                (
                    t.get_window_extent(renderer).height
                    for t in cols
                    if len(t.get_text()) > _TICK_WIDTH
                ),
                default=0,
            )
            if 2 * width > fig.bbox.width or 2 * height > fig.bbox.height:
                w, h = fig.get_size_inches()
                fig.set_size_inches(max(w, 2 * width / fig.dpi), max(h, 2 * height / fig.dpi))
        for _ in range(rounds):
            with warnings.catch_warnings():
                # An intermediate size can be too small for constrained layout; grow again.
                warnings.filterwarnings(
                    "ignore", message="constrained_layout not applied", category=UserWarning
                )
                layout.execute(fig)
            renderer = fig.canvas.get_renderer()
            # Layout moves the axes after measuring their decorations. Refresh label/title
            # positions against the final axes geometry before checking the full extents.
            # Extra artists are excluded so no cell annotation is measured here.
            ax.get_tightbbox(renderer, for_layout_only=True, bbox_extra_artists=[])
            boxes = [
                text.get_window_extent(renderer)
                for text in labels
                if text.get_visible() and text.get_text().strip()
            ]
            if not boxes:
                return
            width_px, height_px = fig.bbox.width, fig.bbox.height
            over_x = max(0.0, -min(b.x0 for b in boxes), max(b.x1 for b in boxes) - width_px)
            over_y = max(0.0, -min(b.y0 for b in boxes), max(b.y1 for b in boxes) - height_px)
            if over_x == 0.0 and over_y == 0.0:
                return
            w, h = fig.get_size_inches()
            # Constrained layout re-centres the axes, so grow by twice the overflow.
            grow_w = 2 * (over_x + pad_px) / fig.dpi if over_x else 0.0
            grow_h = 2 * (over_y + pad_px) / fig.dpi if over_y else 0.0
            fig.set_size_inches(w + grow_w, h + grow_h)
    finally:
        for text, in_layout in annotations:
            text.set_in_layout(in_layout)


_LEGEND_CORNERS = ("lower right", "upper right")
_LEGEND_CLEARANCE_PX = 2.0


def _place_score_legend(ax: Axes) -> None:
    """Put the score legend in a corner that no bar value label sits under.

    The y axis is inverted, so the highest level is the bottom bar and a confident answer's
    value label lands at the far right of the bottom row: exactly where a fixed
    ``loc="lower right"`` legend sits. This tries the lower-right corner first (so a figure
    that never collided is drawn exactly as before), then the upper-right one, keeping the
    first whose box clears every value label in the axes by at least a couple of pixels.
    A normalised answer has at most one very probable level, so one of the two corners is
    clear in practice; if neither is, the legend moves outside the axes, to the right, where
    it cannot collide with anything drawn inside them.

    Placement is measured on a draw without rendering, so it needs no particular backend, and
    on the whole top-level figure, so ``ax`` may sit in a subfigure or a grid. Call it last,
    after the title and labels are set: under constrained layout they move the axes, and the
    clearance is only a guarantee for the layout it was measured on.
    """
    # A SubFigure shares the root Figure's canvas, including on matplotlib before 3.10.
    fig = ax.figure.canvas.figure
    labels = ax.texts
    for loc in _LEGEND_CORNERS:
        legend = ax.legend(loc=loc)
        fig.draw_without_rendering()
        box = legend.get_window_extent().padded(_LEGEND_CLEARANCE_PX)
        if not any(box.overlaps(t.get_window_extent()) for t in labels):
            return
        legend.remove()
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)


def plot_answer_probabilities(
    answer: Any,
    *,
    highlight: str | None = None,
    title: str | None = None,
    ax: Axes | None = None,
) -> Figure:
    """Probability bars for one answer.

    ``answer`` is a Choice (bars per option, the chosen option highlighted), a Score
    (bars per level in level order, with a line at the score), a Noul (a no bar and a yes
    bar), or a plain mapping from option to probability (pass ``highlight`` to mark one).
    """
    score: float | None = None
    score_pos: float | None = None
    chosen = highlight
    default_title: str | None = None
    if isinstance(answer, Mapping):
        probs = {str(k): float(v) for k, v in answer.items()}
    else:
        kind = _kind(answer)
        if kind == "choice":
            probs = {str(k): float(v) for k, v in answer.probabilities.items()}
            chosen = str(answer.choice) if highlight is None else highlight
            default_title = f"{answer.choice} (confidence {float(answer.confidence):.2f})"
        elif kind == "score":
            raw = dict(answer.probabilities)
            order = _ordered_levels(raw)
            probs = {_shorten(_level_label(answer, level)): float(raw[level]) for level in order}
            values = [_level_value(level) for level in order]
            score = float(answer.score)
            if all(v is not None for v in values):
                # Map the score from level units to bar positions (levels need not be 0..k-1).
                score_pos = float(np.interp(score, values, range(len(values))))
            default_title = f"Score {score:.2f} (confidence {float(answer.confidence):.2f})"
        elif kind == "box":
            raise ValueError("Box answers have no probabilities to plot")
        else:
            p_yes = float(answer.noul)
            probs = {"no": 1.0 - p_yes, "yes": p_yes}
            default_title = f"Noul {p_yes:.2f} probability of yes"
    if not probs:
        raise ValueError("answer has no probabilities to plot")
    names = list(probs)
    values = [probs[k] for k in names]
    fig, ax = _new_figure(ax, (6.4, 0.45 * len(names) + 1.6))
    with style_context():
        colors = [PINK if (chosen is not None and k == chosen) else PANEL for k in names]
        ypos = np.arange(len(names))
        ax.barh(ypos, values, color=colors, edgecolor=INK, linewidth=1.0, height=0.65)
        ax.set_yticks(ypos, labels=names)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.12)
        ax.set_xlabel("Probability")
        ax.grid(axis="y", visible=False)
        for y, v in zip(ypos, values, strict=True):
            ax.text(min(v, 1.0) + 0.015, y, f"{v:.2f}", va="center", color=INK)
        heading = title if title is not None else default_title
        if heading:
            ax.set_title(heading)
        if score_pos is not None:
            # Bars sit at 0..k-1 in level order and the y axis is inverted. The legend goes
            # last: where it can go depends on the layout the title leaves.
            ax.axhline(score_pos, color=MAGENTA, linestyle="--", linewidth=2.0, label="score")
            _place_score_legend(ax)
    return _track(fig)


_SWEEP_METRICS = ("precision", "recall", "f1")


def _is_threshold_points(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, str)
        and len(value) > 0
        and all(hasattr(p, "threshold") for p in value)
    )


def plot_threshold_sweep(
    thresholds: Any,
    metrics: Mapping[str, Any] | None = None,
    *,
    chosen: float | None = None,
    title: str | None = None,
    ax: Axes | None = None,
) -> Figure:
    """One line per metric against a decision threshold, with the chosen threshold marked.

    ``metrics`` maps a metric name to values aligned with ``thresholds``. Lines differ by
    colour and marker, so they can be told apart without colour.

    Instead, pass a list of objects with ``.threshold`` and ``.precision``, ``.recall``
    and ``.f1`` attributes (such as the evaluation toolkit's ``ThresholdPoint`` list) as
    the only positional argument; each of those three metrics the objects carry is drawn,
    and an undefined (NaN) value leaves a gap.
    """
    if _is_threshold_points(thresholds):
        if metrics is not None:
            raise ValueError("pass either a list of threshold points or thresholds and metrics")
        points = list(thresholds)
        names = [m for m in _SWEEP_METRICS if all(hasattr(p, m) for p in points)]
        if not names:
            raise ValueError(f"threshold points need at least one of {list(_SWEEP_METRICS)}")
        metrics = {m: [float(getattr(p, m)) for p in points] for m in names}
        thresholds = [float(p.threshold) for p in points]
    x = _as_1d(thresholds, "thresholds")
    if not metrics:
        raise ValueError("metrics must not be empty")
    fig, ax = _new_figure(ax, (6.4, 4.0))
    with style_context():
        for name, values in metrics.items():
            y = _as_1d(values, f"metrics[{name!r}]")
            if y.shape != x.shape:
                raise ValueError(f"metrics[{name!r}] has {y.size} values, expected {x.size}")
            ax.plot(x, y, label=str(name), markevery=max(1, x.size // 10))
        if chosen is not None:
            ax.axvline(chosen, color=MAGENTA, linestyle="--", linewidth=2.0)
            ax.annotate(
                f"chosen: {chosen:g}",
                (chosen, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(4, -4),
                textcoords="offset points",
                va="top",
                color=INK,
            )
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Metric value")
        ax.legend(loc="best")
        if title:
            ax.set_title(title)
    return _track(fig)


def plot_risk_coverage(
    coverage: Any,
    risk: Any = None,
    *,
    label: str | None = None,
    reference_risk: float | None = None,
    connect: bool = True,
    title: str | None = None,
    ax: Axes | None = None,
) -> Figure:
    """Risk and coverage curve: error rate on the answered cases against the fraction answered.

    ``coverage`` and ``risk`` are aligned 1-D arrays. ``reference_risk`` draws a dashed line,
    for example the error rate when every case is answered.

    The points are joined by a line in the order given, which is right for a curve such as a
    ``SelectiveCurve`` (its coverage is monotone) and wrong for separate policies, where a
    line implies a frontier that does not exist. For those pass ``connect=False``: the same
    coordinates are drawn as markers only, in the order given, with no line between them,
    unclipped (so a policy at coverage 1.0 shows whole), and always with a visible marker,
    even on an axes created outside the style. Nothing is sorted either way.

    ``coverage`` may instead be any object with ``.coverage`` and ``.risk`` arrays (such as
    the evaluation toolkit's ``SelectiveCurve``), with ``risk`` left out.
    """
    if risk is None:
        if not (hasattr(coverage, "coverage") and hasattr(coverage, "risk")):
            raise ValueError("pass risk, or an object with .coverage and .risk")
        coverage, risk = coverage.coverage, coverage.risk
    x = _as_1d(coverage, "coverage")
    y = _as_1d(risk, "risk")
    if x.shape != y.shape:
        raise ValueError(f"coverage has {x.size} values but risk has {y.size}")
    fig, ax = _new_figure(ax, (6.4, 4.0))
    with style_context():
        if connect:
            ax.plot(x, y, label=label)
        else:
            # Markers are then the only mark: draw them unclipped so a policy at coverage 1.0
            # is not cut in half by the axes edge, and give them a marker of the style's own
            # when the axes was made outside style_context (matplotlib's default cycle has none).
            (points,) = ax.plot(x, y, label=label, linestyle="none", clip_on=False)
            if not MarkerStyle(points.get_marker()):
                points.set_marker(_MARKERS[0])
        if reference_risk is not None and not math.isnan(reference_risk):
            ax.axhline(
                reference_risk,
                color=MAGENTA,
                linestyle="--",
                linewidth=2.0,
                label="reference risk",
            )
        ax.set_xlim(0, 1.0)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Coverage (fraction of cases answered)")
        ax.set_ylabel("Risk (error rate on answered cases)")
        if label or reference_risk is not None:
            ax.legend(loc="best")
        if title:
            ax.set_title(title)
    return _track(fig)
