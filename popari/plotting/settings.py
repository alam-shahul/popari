"""Global plotting presets."""

import warnings
from typing import Literal

import matplotlib
import scanpy as sc
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.patches import Rectangle


def set_notebook_mode(mode: Literal["publication", "exploration"] = "exploration") -> None:
    """Configure plotting and warning behavior for a notebook workflow.

    Args:
        mode: ``"publication"`` preserves PDF text as editable TrueType text,
            rasterizes dense Scanpy scatter artists, and suppresses all Python
            warnings. With the inline backend, notebook previews use PNG at
            100 dpi without changing saved-figure resolution.
            ``"exploration"`` restores default PDF fonts, disables
            Scanpy's vector-friendly rasterization, and shows warnings normally.
            Both modes disable axes grids.

    Raises:
        ValueError: If ``mode`` is not supported.

    """

    if mode == "publication":
        matplotlib.rcParams["pdf.fonttype"] = 42
        sc.set_figure_params(vector_friendly=True)
        if matplotlib.get_backend().lower() in ("inline", "module://matplotlib_inline.backend_inline"):
            from matplotlib_inline.backend_inline import set_matplotlib_formats

            set_matplotlib_formats("png", dpi=100)
        matplotlib.rcParams["axes.grid"] = False
        warnings.simplefilter("ignore")
    elif mode == "exploration":
        matplotlib.rcParams["pdf.fonttype"] = matplotlib.rcParamsDefault["pdf.fonttype"]
        sc.set_figure_params(vector_friendly=False)
        matplotlib.rcParams["axes.grid"] = False
        warnings.simplefilter("default")
    else:
        raise ValueError("mode must be 'publication' or 'exploration'.")


def rasterize_scatter(axes: Axes | list[Axes]) -> None:
    """Rasterize scatter points with an opaque background for reliable PDF
    export.

    Text, legends, ticks, and other artists remain vectorized. Grouping the
    scatter with its axes background avoids indexed-color soft masks that some
    PDF editors import incorrectly.

    Args:
        axes: One axes or an iterable of axes containing scatter collections.

    """

    selected_axes = [axes] if isinstance(axes, Axes) else list(axes)
    for axis in selected_axes:
        axis.add_patch(
            Rectangle(
                (0, 0),
                1,
                1,
                transform=axis.transAxes,
                facecolor=axis.get_facecolor(),
                edgecolor="none",
                zorder=-2,
            ),
        )
        for collection in axis.collections:
            if isinstance(collection, PathCollection):
                collection.set_zorder(-1)
        axis.set_rasterization_zorder(0)


__all__ = [rasterize_scatter.__name__, set_notebook_mode.__name__]
