"""
Very specific plots which are harder to create from the general templates
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ..helpers.gain_and_level import to_db
from ..helpers.other import find_nearest_points_index_in_vector
from ..plots._style import _get_pyplot

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def _zp_plot(
    z: NDArray[np.complex128],
    p: NDArray[np.complex128],
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    if ax is None:
        fig, ax = _get_pyplot().subplots(1, 1, figsize=(5, 5))
    else:
        from matplotlib.figure import Figure

        figure = ax.get_figure()
        assert isinstance(figure, Figure), "The axes do not belong to a figure"
        fig = figure
    from matplotlib.patches import Circle

    circle = Circle(
        (0, 0),
        1,
        fill=False,
        linestyle="dashed",
        alpha=0.6,
        color="xkcd:grey",
        label="Unit circle",
    )
    ax.add_patch(circle)
    ax.plot(np.real(z), np.imag(z), "o", label="Zeros")
    ax.plot(np.real(p), np.imag(p), "x", label="Poles")
    ax.set_xlabel(r"$Re(z)$")
    ax.set_ylabel(r"$Im(z)$")
    ax.legend()
    fig.tight_layout()
    return fig, ax


def _csm_plot(
    f: NDArray[np.float64],
    csm: NDArray[np.complex128],
    range_x: tuple[float, float] | None = None,
    log: bool = True,
    with_phase: bool = True,
    ax: NDArray | None = None,
) -> tuple[Figure, NDArray]:
    """Function to plot cross-spectral matrix. Since it is very specialized,
    it is not in the plots module. `ax` expects a (channel, channel) grid of
    axes, which is created when None is given.

    """
    from matplotlib.ticker import ScalarFormatter

    ch = csm.shape[1]
    if range_x is not None:
        id0, id1 = find_nearest_points_index_in_vector(range_x, f)
    else:
        id0, id1 = 0, -1
    f = f[id0:id1]
    csm = csm[id0:id1]
    if ax is None:
        fig, axes = _get_pyplot().subplots(
            ch, ch, figsize=(2.5 * ch, 2.5 * ch), sharex=True, sharey=True
        )
        axes = np.asarray(axes).reshape(ch, ch)
    else:
        axes = np.asarray(ax).reshape(ch, ch)
        from matplotlib.figure import Figure

        figure = axes[0, 0].get_figure()
        assert isinstance(figure, Figure), "The axes do not belong to a figure"
        fig = figure
    for c1 in range(ch):
        axes[c1, 0].set_ylabel("dB")
        for c2 in range(ch):
            if log:
                axes[c1, c2].set_xscale("log")
                ticks = np.array(
                    [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
                )
                if range_x is not None:
                    ticks = ticks[(ticks > range_x[0]) & (ticks < range_x[-1])]
                axes[c1, c2].set_xticks(ticks)
                axes[c1, c2].get_xaxis().set_major_formatter(ScalarFormatter())
            axes[c1, c2].plot(f, to_db(csm[:, c1, c2], False))
            ax_right = None
            if with_phase and c1 != c2:
                ax_right = axes[c1, c2].twinx()
                ax_right.plot(
                    f,
                    np.unwrap(np.angle(csm[:, c1, c2])),
                    alpha=0.6,
                    color="xkcd:orange",
                    linestyle="dotted",
                )
                ax_right.grid(False)
            if c1 == ch - 1:
                axes[c1, c2].set_xlabel("Hz")
            if c2 == ch - 1 and ax_right is not None:
                ax_right.set_ylabel("rad")
    fig.tight_layout()
    return fig, axes
