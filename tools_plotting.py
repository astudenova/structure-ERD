"""
Functions for plotting.
"""
import os
import numpy as np

from tools_external import label_idx_whole_brain
from tools_general import load_json

PLOT_INSPECT_KWARGS = dict(
    views="lat",
    hemi="split",
    size=(800, 400),
    subject="fsaverage",
    subjects_dir=None,
    background="w",
    colorbar=True,
    time_viewer=True,
    show_traces=False,
    transparent=False
)


def topoplot_with_colorbar(data, raw_info, vmin=None, vmax=None, cmap='bone', mask=None, return_fig=False, sphere=None,
                           ch_type='eeg', cbarlabel='Amplitude, uV'):
    """
    Plot topography with a colorbar on the right side

    :param data: data to plot, should be size (channels,)
    :param mne.Info raw_info: instance of mne.Infor corresponding to the data
    :param float vmin: lower limit
    :param float vmax: upper limit
    :param cmap: either str or instance of LinearSegmentedColormap, colormap to use, default = 'bone'
    :param mask: mask corresponding the data, will be plotted in black 'x', default = None
    :param bool return_fig: flag to return figure instance, default = False
    :param float sphere: parameter for adjusting the spread of electrodes, default=None
    :param str ch_type: plot eeg or meg, default = 'eeg'
    :param str cbarlabel: label for a colorbar, default=Amplitude, uV
    :return:
        fig : instance of Figure
    """
    import mne
    from matplotlib import colors, cm
    import matplotlib.pyplot as plt

    cmap_inst = cm.get_cmap(cmap)
    center_color = colors.to_hex(cmap_inst(0.5)[:-1])

    mask_params = dict(marker='X', markerfacecolor=center_color, markeredgecolor='k',
                       linewidth=0, markersize=7)

    # create a figure and plot topography
    fig, ax1 = plt.subplots(ncols=1)
    im, cm = mne.viz.plot_topomap(data, raw_info, vlim=(vmin, vmax),
                                  ch_type=ch_type, cmap=cmap, axes=ax1,
                                  show=False, mask=mask, mask_params=mask_params, sphere=sphere)
    # insert colorbar and adjust the position
    ax_x_start = 0.85
    ax_x_width = 0.04
    ax_y_start = 0.05
    ax_y_height = 0.85
    cbar_ax = fig.add_axes([ax_x_start, ax_y_start, ax_x_width, ax_y_height])
    clb = fig.colorbar(im, cax=cbar_ax)
    clb.ax.set_ylabel(cbarlabel, rotation=90, va="top")

    if return_fig:
        return fig


def topoplot_with_colorbar_x(data, raw_info, num_col, titles, vmin=None, vmax=None, fraction=0.05, cmap='bone',
                             mask=None, return_fig=False, sphere=None, ch_type='eeg'):
    """

    Plot several topographies with a colorbar on the right side

    :param data: data to plot, should be size (channels,)
    :param mne.Info raw_info: instance of mne.Infor corresponding to the data
    :param int num_col: number of plots to plot
    :param list titles: titles for each subplot
    :param float vmin: lower limit
    :param float vmax: upper limit
    :param float fraction: the scaling coefficient for the colorbar
    :param cmap: either str or instance of LinearSegmentedColormap, colormap to use, default = 'bone'
    :param mask: mask corresponding the data, will be plotted in black 'x', size of data, default = None
    :param bool return_fig: flag to return figure instance
    :param float sphere: parameter for adjusting the spread of electrodes, default=None
    :param str ch_type: plot eeg or meg, default = 'eeg'
    :return:
        fig : instance of Figure
    """
    import mne
    from matplotlib import colors, cm
    import matplotlib.pyplot as plt

    cmap_inst = cm.get_cmap(cmap)
    center_color = colors.to_hex(cmap_inst(0.5)[:-1])

    mask_params = dict(marker='X', markerfacecolor=center_color, markeredgecolor='k',
                       linewidth=0, markersize=7)

    fig, ax1 = plt.subplots(ncols=num_col)
    for i in range(num_col):
        if mask is None:
            im, cm = mne.viz.plot_topomap(data[i], raw_info, vlim=(vmin, vmax), ch_type=ch_type, cmap=cmap, axes=ax1[i],
                                          show=False, sphere=sphere)
            ax1[i].set_title(titles[i])
            clb = fig.colorbar(im, ax=ax1[i], fraction=fraction)
        else:
            im, cm = mne.viz.plot_topomap(data[i], raw_info, vlim=(vmin, vmax), ch_type=ch_type, cmap=cmap, axes=ax1[i],
                                          show=False, mask=mask[i], mask_params=mask_params, sphere=sphere)
            ax1[i].set_title(titles[i])
            clb = fig.colorbar(im, ax=ax1[i], fraction=fraction)

    if return_fig:
        return fig


def parula_map():
    """
    Creates parula map with colors as in Matlab
    :returns:
    parula_map : instance of matplotlib.colors.LinearSegmentedColormap
    """
    from matplotlib.colors import LinearSegmentedColormap

    cm_data = [[0.2081, 0.1663, 0.5292],
               [0.2116238095, 0.1897809524, 0.5776761905],
               [0.212252381, 0.2137714286, 0.6269714286],
               [0.2081, 0.2386, 0.6770857143],
               [0.1959047619, 0.2644571429, 0.7279],
               [0.1707285714, 0.2919380952, 0.779247619],
               [0.1252714286, 0.3242428571, 0.8302714286],
               [0.0591333333, 0.3598333333, 0.8683333333],
               [0.0116952381, 0.3875095238, 0.8819571429],
               [0.0059571429, 0.4086142857, 0.8828428571],
               [0.0165142857, 0.4266, 0.8786333333],
               [0.032852381, 0.4430428571, 0.8719571429],
               [0.0498142857, 0.4585714286, 0.8640571429],
               [0.0629333333, 0.4736904762, 0.8554380952],
               [0.0722666667, 0.4886666667, 0.8467],
               [0.0779428571, 0.5039857143, 0.8383714286],
               [0.079347619, 0.5200238095, 0.8311809524],
               [0.0749428571, 0.5375428571, 0.8262714286],
               [0.0640571429, 0.5569857143, 0.8239571429],
               [0.0487714286, 0.5772238095, 0.8228285714],
               [0.0343428571, 0.5965809524, 0.819852381],
               [0.0265, 0.6137, 0.8135],
               [0.0238904762, 0.6286619048, 0.8037619048],
               [0.0230904762, 0.6417857143, 0.7912666667],
               [0.0227714286, 0.6534857143, 0.7767571429],
               [0.0266619048, 0.6641952381, 0.7607190476],
               [0.0383714286, 0.6742714286, 0.743552381],
               [0.0589714286, 0.6837571429, 0.7253857143],
               [0.0843, 0.6928333333, 0.7061666667],
               [0.1132952381, 0.7015, 0.6858571429],
               [0.1452714286, 0.7097571429, 0.6646285714],
               [0.1801333333, 0.7176571429, 0.6424333333],
               [0.2178285714, 0.7250428571, 0.6192619048],
               [0.2586428571, 0.7317142857, 0.5954285714],
               [0.3021714286, 0.7376047619, 0.5711857143],
               [0.3481666667, 0.7424333333, 0.5472666667],
               [0.3952571429, 0.7459, 0.5244428571],
               [0.4420095238, 0.7480809524, 0.5033142857],
               [0.4871238095, 0.7490619048, 0.4839761905],
               [0.5300285714, 0.7491142857, 0.4661142857],
               [0.5708571429, 0.7485190476, 0.4493904762],
               [0.609852381, 0.7473142857, 0.4336857143],
               [0.6473, 0.7456, 0.4188],
               [0.6834190476, 0.7434761905, 0.4044333333],
               [0.7184095238, 0.7411333333, 0.3904761905],
               [0.7524857143, 0.7384, 0.3768142857],
               [0.7858428571, 0.7355666667, 0.3632714286],
               [0.8185047619, 0.7327333333, 0.3497904762],
               [0.8506571429, 0.7299, 0.3360285714],
               [0.8824333333, 0.7274333333, 0.3217],
               [0.9139333333, 0.7257857143, 0.3062761905],
               [0.9449571429, 0.7261142857, 0.2886428571],
               [0.9738952381, 0.7313952381, 0.266647619],
               [0.9937714286, 0.7454571429, 0.240347619],
               [0.9990428571, 0.7653142857, 0.2164142857],
               [0.9955333333, 0.7860571429, 0.196652381],
               [0.988, 0.8066, 0.1793666667],
               [0.9788571429, 0.8271428571, 0.1633142857],
               [0.9697, 0.8481380952, 0.147452381],
               [0.9625857143, 0.8705142857, 0.1309],
               [0.9588714286, 0.8949, 0.1132428571],
               [0.9598238095, 0.9218333333, 0.0948380952],
               [0.9661, 0.9514428571, 0.0755333333],
               [0.9763, 0.9831, 0.0538]]

    parula_map = LinearSegmentedColormap.from_list('parula', cm_data)
    return parula_map


def plot_with_sem_one_line(x, y, ax, ax_num, xlim=None, ylim=None, color_y='blue', color_y_sem='grey',
                           label_y=None, marker_y=None, alpha_level=1,
                           xlabel='Time, s', ylabel='Amplitude, V'):
    """
    Plots a line with standard error of the mean

    :param numpy.ndarray x: data on the x-axis
    :param numpy.ndarray y: corresponding data on the y-axis
    :param numpy.ndarray ax: axis handle
    :param int ax_num: number of the axis into which to plot
    :param list xlim: lower and upper limit for the x-axis, default = None
    :param list ylim: lower and upper limit for the y-axis, default = None
    :param str color_y: color of the line, default = blue
    :param str color_y_sem: color of the sem-shadow, default = grey
    :param str label_y: label to the legend, default = None
    :param str marker_y: marker to draw on the line, default = None
    :param float alpha_level: the alpha level for the sem transparency, default = 1
    :param str xlabel: label for x-axis, default = 'Time, s'
    :param str ylabel: label for y-axis, default = 'Amplitude, V'
    """

    from scipy.stats import sem

    # plot the filling
    ax[ax_num].fill_between(x,
                            np.mean(y, axis=0) - sem(y, axis=0),
                            np.mean(y, axis=0) + sem(y, axis=0),
                            color=color_y_sem, alpha=alpha_level)
    # plot the line
    ax[ax_num].plot(x, np.mean(y, axis=0), marker=marker_y, color=color_y, label=label_y)

    if label_y is not None:
        ax[ax_num].legend()
    ax[ax_num].set_xlabel(xlabel)
    ax[ax_num].set_ylabel(ylabel)
    if xlim:
        ax[ax_num].set_xlim(xlim)
    if ylim:
        ax[ax_num].set_ylim(ylim)


def plot_with_sem(
    x,
    y,
    ax,
    color="C0",
    sem_color=None,
    alpha=0.3,
    label=None,
    xlabel="Time, s",
    ylabel="Amplitude, V",
    xlim=None,
    ylim=None,
    show_sem=True,
    legend=True,
):
    """
    Plot one or multiple traces with SEM shading.

    Parameters
    ----------
    x : array-like
        X-axis values.

    y : ndarray or list of ndarray
        Data to plot.
        Each ndarray should have shape (n_trials, n_timepoints).

    ax : matplotlib.axes.Axes
        Axis to plot on.

    color : str or list, default='C0'
        Line color(s).

    sem_color : str or list, optional
        Color(s) for SEM shading. If None, uses the line color.

    alpha : float or list, default=0.3
        Transparency of SEM shading.

    label : str or list, optional
        Label(s) for the legend.

    xlabel, ylabel : str
        Axis labels.

    xlim, ylim : tuple, optional
        Axis limits.

    show_sem : bool, default=True
        Whether to plot SEM shading.

    legend : bool, default=True
        Whether to display the legend.

    Returns
    -------
    matplotlib.axes.Axes
        The modified axis.
    """
    from scipy.stats import sem
    # Convert single input into a list
    if not isinstance(y, (list, tuple)):
        y = [y]

    n = len(y)

    # Expand scalar arguments into lists
    if not isinstance(color, (list, tuple)):
        color = [color] * n

    if sem_color is None:
        sem_color = color
    elif not isinstance(sem_color, (list, tuple)):
        sem_color = [sem_color] * n

    if not isinstance(alpha, (list, tuple)):
        alpha = [alpha] * n

    if label is None:
        label = [None] * n
    elif not isinstance(label, (list, tuple)):
        label = [label] * n

    for yi, yval in enumerate(y):
        mean = np.mean(yval, axis=0)
        error = sem(yval, axis=0)

        if show_sem:
            ax.fill_between(
                x,
                mean - error,
                mean + error,
                color=sem_color[yi],
                alpha=alpha[yi],
            )

        ax.plot(
            x,
            mean,
            color=color[yi],
            label=label[yi],
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if xlim is not None:
        ax.set_xlim(xlim)

    if ylim is not None:
        ax.set_ylim(ylim)

    if legend and any(l is not None for l in label):
        ax.legend()

    return ax


def plot_with_sem_color(x, y, ax, ax_num, xlim, ylim, color_y, color_y_sem, alpha_level, label_y,
                        xlabel='Time, s', ylabel='Amplitude, V'):
    """
    Plots several lines with standard error of the mean

    :param numpy.ndarray x: data on the x-axis
    :param list y: corresponding data on the y-axis, list os list or list of numpy.ndarray
    :param numpy.ndarray ax: axis handle
    :param int ax_num: number of the axis into which to plot
    :param list xlim: lower and upper limit for the x-axis
    :param list ylim: lower and upper limit for the y-axis
    :param list color_y: colors for each line
    :param list color_y_sem: colors of the sem-shadow for each line
    :param list alpha_level: the alpha level for each sem-shadow
    :param list label_y: labels of each line to the legend
    :param str xlabel: label for x-axis, default = 'Time, s'
    :param str ylabel: label for y-axis, default = 'Amplitude, V'

    """
    from scipy.stats.stats import sem

    # plot each sem and line in a loop
    if ax_num:
        for yi, yval in enumerate(y):
            ax[ax_num].fill_between(x,
                                    np.mean(yval, axis=0) - sem(yval, axis=0),
                                    np.mean(yval, axis=0) + sem(yval, axis=0),
                                    color=color_y_sem[yi], alpha=alpha_level[yi])
            ax[ax_num].plot(x, np.mean(yval, axis=0), color=color_y[yi], label=label_y[yi])

        ax[ax_num].legend()
        ax[ax_num].set_xlabel(xlabel)
        ax[ax_num].set_ylabel(ylabel)
        ax[ax_num].set_xlim(xlim)
        ax[ax_num].set_ylim(ylim)
    else:
        for yi, yval in enumerate(y):
            ax.fill_between(x, np.mean(yval, axis=0) - sem(yval, axis=0),
                            np.mean(yval, axis=0) + sem(yval, axis=0),
                            color=color_y_sem[yi], alpha=alpha_level[yi])
            ax.plot(x, np.mean(yval, axis=0), color=color_y[yi], label=label_y[yi])

        ax.legend()
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)


def annotated_heatmap(x_labels, y_labels, data, cbarlabel, cmap='winter', fontsize=10):
    """
    Plots heatmap with numbers

    The function is adapted from matplotlib documentation
    https://matplotlib.org/stable/gallery/images_contours_and_fields/image_annotated_heatmap.html

    :param list x_labels: list of labels for each cell on the x-axis
    :param list y_labels: list of labels for each cell on the x-axis
    :param numpy.ndarray data: data to plot (dimensions - 2D)
    :param str cbarlabel: label for a colorbar
    :param cmap: either str or instance of LinearSegmentedColormap, colormap to use, default = 'winter'
    :param int fontsize: the size on the font on the faces, default = 10
    """
    import matplotlib.pyplot as plt
    # create a figure and plot the data
    fig, ax = plt.subplots()
    vmin = -np.max(np.abs(data))
    vmax = np.max(np.abs(data))
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=10)
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels)

    # add text annotations
    for i in range(len(y_labels)):
        for j in range(len(x_labels)):
            ax.text(j, i, data[i, j],
                    ha="center", va="center", color="k", fontsize=fontsize)
    # add colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel(cbarlabel, rotation=90, va="bottom")
    fig.tight_layout()
    plt.show()


def parula_map_backward():
    """Creates parula map with colors as in Matlab but inverted (the blue is the highest values)
    :return:
    parula_back_map : instance of matplotlib.colors.LinearSegmentedColormap
    """
    from matplotlib.colors import LinearSegmentedColormap

    cm_data = [[0.2081, 0.1663, 0.5292],
               [0.2116238095, 0.1897809524, 0.5776761905],
               [0.212252381, 0.2137714286, 0.6269714286],
               [0.2081, 0.2386, 0.6770857143],
               [0.1959047619, 0.2644571429, 0.7279],
               [0.1707285714, 0.2919380952, 0.779247619],
               [0.1252714286, 0.3242428571, 0.8302714286],
               [0.0591333333, 0.3598333333, 0.8683333333],
               [0.0116952381, 0.3875095238, 0.8819571429],
               [0.0059571429, 0.4086142857, 0.8828428571],
               [0.0165142857, 0.4266, 0.8786333333],
               [0.032852381, 0.4430428571, 0.8719571429],
               [0.0498142857, 0.4585714286, 0.8640571429],
               [0.0629333333, 0.4736904762, 0.8554380952],
               [0.0722666667, 0.4886666667, 0.8467],
               [0.0779428571, 0.5039857143, 0.8383714286],
               [0.079347619, 0.5200238095, 0.8311809524],
               [0.0749428571, 0.5375428571, 0.8262714286],
               [0.0640571429, 0.5569857143, 0.8239571429],
               [0.0487714286, 0.5772238095, 0.8228285714],
               [0.0343428571, 0.5965809524, 0.819852381],
               [0.0265, 0.6137, 0.8135],
               [0.0238904762, 0.6286619048, 0.8037619048],
               [0.0230904762, 0.6417857143, 0.7912666667],
               [0.0227714286, 0.6534857143, 0.7767571429],
               [0.0266619048, 0.6641952381, 0.7607190476],
               [0.0383714286, 0.6742714286, 0.743552381],
               [0.0589714286, 0.6837571429, 0.7253857143],
               [0.0843, 0.6928333333, 0.7061666667],
               [0.1132952381, 0.7015, 0.6858571429],
               [0.1452714286, 0.7097571429, 0.6646285714],
               [0.1801333333, 0.7176571429, 0.6424333333],
               [0.2178285714, 0.7250428571, 0.6192619048],
               [0.2586428571, 0.7317142857, 0.5954285714],
               [0.3021714286, 0.7376047619, 0.5711857143],
               [0.3481666667, 0.7424333333, 0.5472666667],
               [0.3952571429, 0.7459, 0.5244428571],
               [0.4420095238, 0.7480809524, 0.5033142857],
               [0.4871238095, 0.7490619048, 0.4839761905],
               [0.5300285714, 0.7491142857, 0.4661142857],
               [0.5708571429, 0.7485190476, 0.4493904762],
               [0.609852381, 0.7473142857, 0.4336857143],
               [0.6473, 0.7456, 0.4188],
               [0.6834190476, 0.7434761905, 0.4044333333],
               [0.7184095238, 0.7411333333, 0.3904761905],
               [0.7524857143, 0.7384, 0.3768142857],
               [0.7858428571, 0.7355666667, 0.3632714286],
               [0.8185047619, 0.7327333333, 0.3497904762],
               [0.8506571429, 0.7299, 0.3360285714],
               [0.8824333333, 0.7274333333, 0.3217],
               [0.9139333333, 0.7257857143, 0.3062761905],
               [0.9449571429, 0.7261142857, 0.2886428571],
               [0.9738952381, 0.7313952381, 0.266647619],
               [0.9937714286, 0.7454571429, 0.240347619],
               [0.9990428571, 0.7653142857, 0.2164142857],
               [0.9955333333, 0.7860571429, 0.196652381],
               [0.988, 0.8066, 0.1793666667],
               [0.9788571429, 0.8271428571, 0.1633142857],
               [0.9697, 0.8481380952, 0.147452381],
               [0.9625857143, 0.8705142857, 0.1309],
               [0.9588714286, 0.8949, 0.1132428571],
               [0.9598238095, 0.9218333333, 0.0948380952],
               [0.9661, 0.9514428571, 0.0755333333],
               [0.9763, 0.9831, 0.0538]][::-1]

    parula_back_map = LinearSegmentedColormap.from_list('parula', cm_data)
    return parula_back_map



def plot_brain_views_with_parc(data, colorbar_label='var',clim=None, filename='brain', cmap='bone', transparent=False, full=False, parcellation=None, mask=None):
    """
    Plots 4 brain views of the chosen data and store it to .png files.

    :param numpy.ndarray data: data to plot, should be the size of source space (dimensions - 1D)
    :param str colorbar_label: varible name
    :param dict clim: color limits
    :param str filename: the beginning of the file name
    :param cmap: either str or instance of LinearSegmentedColormap, colormap to use, default = 'bone'
    :param bool transparent: flag to make some values transparent, default = False
    :param bool full: what template to use, if True 163842 vert per hemi, if False 4098 vert per hemi
    :param parcellation: if needed parcellation can be overlayed, default = None
    :param mask: if needed mask can be overlayed, default = None
    """
    import matplotlib
    import mne
    import matplotlib.image as mpimg
    from matplotlib import pyplot as plt
    import matplotlib.cm as cm
    import matplotlib.colorbar as colorbar

    if not clim:
        clim = dict(kind='value', lims=[np.nanmin(data), np.nanmean(data), np.nanmax(data)])

    if full:
        stc_fixed = mne.read_source_estimate('stc_fixed_full','fsaverage')
    else:
        stc_fixed = mne.read_source_estimate('stc_fixed','fsaverage')
    stc_plot = stc_fixed.copy().crop(tmin=0, tmax=0)
    stc_plot._data = data

    # Plot each view on the corresponding axis
    views = ['lateral', 'medial', 'dorsal']
    hemis = ['rh', 'lh']

    first_brain = None
    tmp_files = []

    for hemi in hemis:
        for view in views:
            tmp_filename = f"{filename}_{hemi}_{view}.png"
            tmp_files.append(tmp_filename)

            # Generate and save each plot individually
            brain = stc_plot.copy().plot(
                hemi=hemi,
                size=(600, 500),
                clim=clim,
                colormap=cmap,
                background='white',
                transparent=transparent,
                views=view,
                time_viewer=False,
                colorbar=False
            )
            if first_brain is None:
                first_brain = stc_plot.copy().plot(
                hemi=hemi,
                size=(600, 500),
                clim=clim,
                colormap=cmap,
                background='white',
                transparent=transparent,
                views=view,
                time_viewer=False
                )

            # add mask if any
            if mask is not None:
                paths = load_json('dirs_files.json', os.getcwd())
                subjects_dir = paths['subjects_dir']
                subject = 'fsaverage'
                if full:
                    src = mne.setup_source_space(subject, spacing='all', subjects_dir=subjects_dir, add_dist=False,
                                                 n_jobs=10)
                    # only build/add the label for the hemisphere currently being plotted
                    hemi_idx = 0 if hemi == 'lh' else 1
                    n_lh = len(stc_fixed.vertices[0])
                    if hemi == 'lh':
                        hemi_mask = mask[:n_lh]
                    else:
                        hemi_mask = mask[n_lh:]
                    idx_use = src[hemi_idx]['vertno'][hemi_mask.astype(bool)]
                    this_rr = src[hemi_idx]['rr'][idx_use]
                    label = mne.Label(idx_use, this_rr, None, hemi, "Label from stc", subject=subject,
                                      color='black')
                    brain.add_label(label, alpha=1, color='black', borders=2)
                else:
                    src = mne.setup_source_space(subject, spacing='oct6', subjects_dir=subjects_dir, add_dist=False,
                                                 n_jobs=10)
                    stc_masked = mne.SourceEstimate(mask, stc_fixed.vertices, tmin=0, tstep=0)
                    mask_label = mne.stc_to_label(stc_masked, src=src, subjects_dir=subjects_dir, smooth=True,
                                                  connected=True)
                    lab_idx = 1 if hemi == 'rh' else 0
                    for ilabel in mask_label[lab_idx]:
                        brain.add_label(ilabel, alpha=1, color='black', borders=2)

            # ➕ Add parcellation
            if parcellation is not None:
                brain.add_annotation(parcellation, hemi=hemi)

            brain.save_image(tmp_filename)
            brain.close()

    # Combine the saved images into one figure
    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    fig.subplots_adjust(
        left=0.01,
        right=0.99,
        top=0.99,
        bottom=0.20,
        wspace=-0.59,
        hspace=-0.05
    )

    hemi_order = ['rh', 'lh']
    view_order = ['lateral', 'medial', 'dorsal']

    for ax, img_path, (hemi, view) in zip(
            axes.flatten(),
            tmp_files,
            [(h, v) for h in hemi_order for v in view_order]
    ):
        img = mpimg.imread(img_path)
        ax.imshow(img)
        ax.axis('off')
        os.remove(img_path)

    # plt.tight_layout(rect=[0, 0.20, 1, 1])  # leave space at bottom for colorbar

    # Add a unified colorbar
    clim_brain = first_brain.data['clim']
    first_brain.close()

    vmin = clim_brain['lims'][0]
    vmax = clim_brain['lims'][2]

    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    cbar_ax = fig.add_axes([0.30, 0.15, 0.40, 0.04])  # [left, bottom, width, height]
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')

    # Set larger font
    cbar.ax.tick_params(labelsize=24)

    # Add colorbar label
    cbar.set_label(colorbar_label, fontsize=36, labelpad=20)

    # Force exact limits as ticks
    tick_values = [vmin, (vmin + vmax) / 2, vmax]
    tick_labels = [f"{val:.2f}".replace("-", "–") for val in tick_values]
    cbar.set_ticks(tick_values)
    cbar.set_ticklabels(tick_labels)

    plt.savefig(filename, dpi=300)
    plt.close()


def plot_brain_views(data, clim=None, filename='brain', cmap='bone', transparent=False, full=False, title='', surface='inflated'):
    import mne
    import matplotlib
    from matplotlib import pyplot as plt
    import matplotlib.cm as cm

    paths = load_json('dirs_files.json', os.getcwd())
    subjects_dir = paths['subjects_dir_fs']

    if not clim:
        clim = dict(kind='value', lims=[np.nanmin(data), np.nanmean(data), np.nanmax(data)])

    if full:
        src = mne.setup_source_space('fsaverage', spacing='all', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)
    else:
        src = mne.setup_source_space('fsaverage', spacing='oct6', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)

    fig, ax = plt.subplots(2, 2, figsize=(20, 10))
    fig.subplots_adjust(
        left=0.01,
        right=0.99,
        top=0.99,
        bottom=0.20,
        wspace=-0.59,
        hspace=0.09
    )

    view_hemi_pairs = [
        ('lat', 'lh', ax[0, 0]),
        ('med', 'lh', ax[0, 1]),
        ('lat', 'rh', ax[1, 0]),
        ('med', 'rh', ax[1, 1]),
    ]

    for view, hemi, this_ax in view_hemi_pairs:
        plot_data_on_brain(data, src,
                            plot_title='', make_screenshot=True,
                            ax=this_ax, views=view, hemi=hemi,
                            clim=clim, colormap=cmap, transparent=transparent, surface=surface, colorbar=False)
        this_ax.axis('off')

    # Add a unified colorbar, matching plot_brain_views_with_parc
    vmin = clim['lims'][0]
    vmax = clim['lims'][2]

    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    cbar_ax = fig.add_axes([0.30, 0.15, 0.40, 0.04])  # [left, bottom, width, height]
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')

    cbar.ax.tick_params(labelsize=24)
    cbar.set_label(title if title else 'var', fontsize=36, labelpad=20)

    tick_values = [vmin, (vmin + vmax) / 2, vmax]
    tick_labels = [f"{val:.2f}".replace("-", "–") for val in tick_values]
    cbar.set_ticks(tick_values)
    cbar.set_ticklabels(tick_labels)

    fig.savefig(filename, dpi=300)
    plt.close()


def plot_data_on_brain(data, src, plot_title=None, make_screenshot=False,
                       ax=None, **kwargs):
    plot_kwargs = PLOT_INSPECT_KWARGS.copy()
    plot_kwargs.update(kwargs)
    brain = data2stc(data, src).plot(**plot_kwargs)
    if plot_title is not None:
        brain.add_text(0.1, 0.9, plot_title, "title", font_size=16)

    if not make_screenshot:
        return brain

    assert ax is not None
    screenshot = make_cropped_screenshot(brain)
    ax.imshow(screenshot)
    ax.axis('off')


def make_cropped_screenshot(brain, close=True):
    # Make the screenshot
    screenshot = brain.screenshot()
    if close:
        brain.close()

    # Crop the white space around the brain plot
    nonwhite_pix = (screenshot != 255).any(-1)
    nonwhite_row = nonwhite_pix.any(1)
    nonwhite_col = nonwhite_pix.any(0)
    cropped_screenshot = screenshot[nonwhite_row][:, nonwhite_col]

    return cropped_screenshot


def data2stc(data, src):
    import mne
    vertno = [s['vertno'] for s in src]
    return mne.SourceEstimate(
        data=data, vertices=vertno, tmin=0, tstep=0.01, subject='fsaverage'
    )


def plot_topo_of_point_sources(vert_source, raw_info, leadfield):
    """
    Plots a topography of a simulated point-source
    :param int vert_source: dipole position of the source
    :param mne.Info raw_info: info instance
    :param numpy.ndarray leadfield: leafield corresponding to the number of channels in info
    """

    topoplot_with_colorbar(leadfield[:, vert_source], raw_info)


def plot_locations_of_point_sources(vert_source, hemi='both'):
    """

    :param vert_source: indecies of sources, in 8196 dimensions
    :param hemi: hemisphere to plot, default='both'
    """
    from tools_general import load_pickle
    import mne
    sources_all = np.zeros((8196,))
    sources_all[vert_source] = 1
    stc_fixed = mne.read_source_estimate('stc_fixed', 'fsaverage')
    stc_plot = stc_fixed.copy().crop(tmin=0, tmax=0)
    stc_plot._data = sources_all.reshape((-1, 1))
    stc_plot.plot(hemi=hemi, colormap='plasma', colorbar=False)


def diverging_cmap(cmap_name):
    from matplotlib import colors, cm

    cmap_inst = cm.get_cmap(cmap_name)
    color_list = [colors.to_hex(cmap_inst(i)) for i in range(cmap_inst.N)]
    two_maps = np.append(np.array(color_list)[::-1], np.array(color_list))

    return colors.LinearSegmentedColormap.from_list('div_' + cmap_name, two_maps[::2])


def plot_brain_regions(regions, labels, file='test', correct_names='3.1', colors=None,
                        hemiplot='both', borders=True, surface='inflated', cortex='classic'):
    from matplotlib import pyplot as plt
    import matplotlib.image as mpimg
    import mne

    if colors is None:
        colors = ['b'] * len(regions)

    mapping31 = {'5M': '5ma', '5Ci': '5mb', '6ma': 'presma', '6v0': '6v1', '7A': 'pc2', 'CoS1': 'ots1',
                 'FG1': 'GF1', 'FG2': 'GF2', 'FG3': 'fg3', 'FG4': 'fg4', 'FG5': 'fg5', 'Fp1': 'ba10p',
                 'Id4': 'aId1', 'Op2': 'OP2', 'STS1': 'Te4', 'STS2': 'Te5', 'hIP1': 'ip1', 'hIP2': 'ip2',
                 'hOc1': 'V1', 'hOc2': 'V2', 'hOc4la': 'V4la', 'hOc4lp': 'V4lp', 'hOc4v': 'V4v',
                 'hIP3': 'pc2'}

    Brain = mne.viz.get_brain_class()
    brain = Brain('fsaverage', hemiplot, surface,  background='white', cortex=cortex)

    for i, ilabel in enumerate(np.unique(regions)):
        if correct_names == '3.0.3':
            hemi = 'lh' if ilabel[-4:] == 'left' else 'rh'
            ilabel_name = ilabel.split(' ')[:-1]
            ilabel_ed = str(' ').join(ilabel_name) + '-' + hemi
        elif correct_names == '3.1':
            hemi = 'lh' if ilabel[-4:] == 'left' else 'rh'
            ilabel_name = ilabel.split(' ')[:-1]
            if ilabel_name[0] == 'Area' and ilabel_name[1] == '2':
                ilabel_ed = 'area' + str(' ').join(ilabel_name[1:2]) + '-' + hemi
            elif ilabel_name[0] == 'Area' and ilabel_name[1] == 'Te':
                ilabel_ed = str('').join(ilabel_name[1:3]).replace('.', '') + '-' + hemi
            elif ilabel_name[0] == 'Area' and ilabel_name[1] in mapping31.keys():
                ilabel_ed = str('').join(ilabel_name[1:2]).replace(ilabel_name[1], mapping31[ilabel_name[1]]) + '-' + hemi
            else:
                ilabel_ed = str(' ').join(ilabel_name[1:2]) + '-' + hemi
        else:
            ilabel_ed = ilabel
        try:
            plot_label = [label for label in labels if label.name == ilabel_ed][0]
            brain.add_label(plot_label, color=colors[i], borders=borders)
        except Exception:
            print(ilabel_ed)
            print(ilabel + ' is wrong!!')

    # Generate and save each view individually, at the same size as plot_brain_views_with_parc
    views = ['lateral', 'medial', 'dorsal', 'ventral']
    tmp_files = []
    for view in views:
        tmp_filename = f"{file}_{view}.png"
        tmp_files.append(tmp_filename)
        brain.show_view(view=view)
        brain.save_image(tmp_filename)
    brain.close()

    # Combine saved images into one tightly-packed figure, mirroring plot_brain_views_with_parc's layout
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.subplots_adjust(
        left=0.01,
        right=0.99,
        top=0.99,
        bottom=0.05,
        wspace=-0.5,
        hspace=-0.1
    )

    for ax, img_path in zip(axes.flatten(), tmp_files):
        img = mpimg.imread(img_path)
        ax.imshow(img)
        ax.axis('off')
        os.remove(img_path)

    plt.savefig(file, dpi=300)
    plt.close()


def custom_colormap(colors=None):
    from matplotlib.colors import LinearSegmentedColormap
    if not colors:
        colors = ['#b5ca8d', '#8bb174', '#222e50', '#426b69', '#2a4849']
    custom_cmap = LinearSegmentedColormap.from_list('custom_colormap', colors)
    return custom_cmap


def get_colors(n, cmap='viridis'):
    import matplotlib.pyplot as plt
    cmap_obj = plt.get_cmap(cmap)
    colors = cmap_obj(np.linspace(0, 1, n))
    return colors

def collect_stc_manual(var_data,label_names,labels_vert,n_source,n_lh):
    regions = np.array(list(var_data.keys()))
    data_plot = np.full((n_source,),np.nan)
    for isource in range(n_source):
        if isource<n_lh:
            idx = labels_vert[0][isource]
            if idx in label_names.keys():
                reg_name = label_names[idx] + 'left'
                reg_idx = np.where(regions==reg_name)[0]
                if len(reg_idx)>0:
                    data_plot[isource] = var_data[reg_name]
        else:
            idx = labels_vert[1][isource-n_lh]
            if idx in label_names.keys():
                reg_name = label_names[idx] + 'right'
                reg_idx = np.where(regions==reg_name)[0]
                if len(reg_idx) > 0:
                    data_plot[isource] = var_data[reg_name]
    return data_plot

def collect_stc(var_data,labels,src):
    n_source = src[0]['nuse'] + src[1]['nuse']
    data_plot = np.full((n_source,),np.nan)
    for label in labels:
        value = var_data.get(label.name, 0)
        idxs = label_idx_whole_brain(src,label)[0]
        data_plot[idxs] = value
    return data_plot