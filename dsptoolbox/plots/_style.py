"""
Access to matplotlib, which is only loaded when something is plotted, and the
default style of the plots
"""

from types import ModuleType

_style_was_applied = False


def use_default_style() -> bool:
    """Apply the package's default seaborn style to matplotlib's global
    settings.

    The first plot that this package creates does this automatically, but
    keeps the settings that were changed before. Call it explicitly to have
    the style earlier, e.g., for other plots.

    Returns
    -------
    bool
        True when the style was applied, False when seaborn is not installed.

    """
    global _style_was_applied
    _style_was_applied = True
    try:
        from seaborn import set_style
    except ModuleNotFoundError:
        return False

    set_style("whitegrid")
    return True


def _get_pyplot() -> ModuleType:
    """Return `matplotlib.pyplot`. The first call applies the default style.

    Importing matplotlib takes long, above all when it has to find the
    system's fonts, so that it must not happen while importing this package.

    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    if not _style_was_applied:
        # Reading the backend would select one
        changed = {
            key: mpl.rcParams[key]
            for key in mpl.rcParams
            if not key.startswith("backend")
            and mpl.rcParams[key] != mpl.rcParamsOrig[key]
        }
        use_default_style()
        mpl.rcParams.update(changed)
    return plt
