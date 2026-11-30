import matplotlib
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.ticker import StrMethodFormatter


def save_series_plot(observed, labels, title, path, *, forecast=None):
    """Save stacked time series with an optional projection from the cutoff."""
    fig, axes = plt.subplots(
        len(labels), 1, sharex=True, figsize=(10, 2 * len(labels) + 1),
        layout="constrained", squeeze=False,
    )
    try:
        for axis, (column, label) in zip(axes[:, 0], labels.items()):
            axis.plot(observed.index, observed[column], color="#175671",
                      label="Processed observations")
            if forecast is not None:
                projection = pd.concat([observed[column].tail(1),
                                        forecast[column]])
                axis.plot(projection.index, projection, color="#b24a1c",
                          linestyle="--", label="Forecast")
                axis.axvline(observed.index[-1], color="#6b7280",
                             linewidth=1, alpha=0.65)
            axis.set_title(label, loc="left", fontsize=11)
            axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            axis.grid(axis="y", alpha=0.25)
        if forecast is not None:
            axes[0, 0].legend(loc="best", frameon=False)
        date_axis = axes[-1, 0].xaxis
        locator = AutoDateLocator(minticks=4, maxticks=7)
        date_axis.set_major_locator(locator)
        date_axis.set_major_formatter(ConciseDateFormatter(locator))
        axes[-1, 0].set_xlabel("Date")
        fig.suptitle(title, fontsize=15)
        fig.savefig(path, dpi=140)
    finally:
        plt.close(fig)
