import numpy as np
import os
from harmoni.extratools import hilbert_,zero_pad_to_pow2

def rearrange_labels(labels, order='anterior_posterior'):

    """
    adopted from https://martinos.org/mne/stable/auto_examples/connectivity/plot_mne_inverse_label_connectivity.html
    :param labels: is the label list
    :return:
    """
    label_names = [label.name for label in labels]

    lh_labels_idx = [i for i in range(len(labels)) if labels[i].hemi == 'lh']
    rh_labels_idx = [i for i in range(len(labels)) if labels[i].hemi == 'rh']

    lh_labels = [name for name in label_names if name.endswith('lh')]
    rh_labels = [name for name in label_names if name.endswith('rh')]

    # Get the y-location of the label
    label_ypos_lh = list()
    for name in lh_labels:
        idx = label_names.index(name)
        ypos = np.mean(labels[idx].pos[:, 1])
        label_ypos_lh.append(ypos)

        """
            if order == 'anterior_posterior':
        sort_idx_lh = np.argsort(label_ypos_lh)  # [::-1]
    elif  order == 'posterior_anterior':
        sort_idx_lh = np.argsort(label_ypos_lh)[::-1]
        """
    sort_idx_lh = np.argsort(label_ypos_lh)[::-1]
    lh_labels_idx = np.asarray([lh_labels_idx[idx] for idx in sort_idx_lh])

    label_ypos_rh = list()
    for name in rh_labels:
        idx = label_names.index(name)
        ypos = np.mean(labels[idx].pos[:, 1])
        label_ypos_rh.append(ypos)
        if order == 'anterior_posterior':
            sort_idx_rh = np.argsort(label_ypos_rh)  # [::-1]
        elif order == 'posterior_anterior':
            sort_idx_rh = np.argsort(label_ypos_rh)[::-1]

    sort_idx_rh = np.argsort(label_ypos_rh)
    rh_labels_idx = np.asarray([rh_labels_idx[idx] for idx in sort_idx_rh])

    labels_sorted = [None] * len(labels)
    labels_sorted[0:len(lh_labels_idx)] = list(np.array(labels)[lh_labels_idx])
    labels_sorted[len(lh_labels_idx):] = list(np.array(labels)[rh_labels_idx])
    # labels_sorted = list(np.array(labels)[lh_labels_idx]).append(list(np.array(labels)[rh_labels_idx]))

    sorted_labels_idx = np.concatenate((lh_labels_idx, rh_labels_idx), axis=0)
    return labels_sorted, sorted_labels_idx

def inverse_operator(size1, fwd, raw_info):
    import mne
    from mne.minimum_norm import make_inverse_operator
    data = np.random.normal(loc=0.0, scale=1.0, size=size1)
    raw1 = mne.io.RawArray(data, raw_info)
    noise_cov = mne.compute_raw_covariance(raw1, tmin=0, tmax=None)

    inv_op = make_inverse_operator(raw_info, fwd, noise_cov, fixed=False, loose=0.2, depth=0.8)
    return inv_op

def extract_parcel_time_series(data, labels, src, method='svd', n_select=1, fs=None, freqs=None, weights=None,n_jobs=1):
    """

    :param stc:
    :param labels: should be of class ModifiedLabel
    :param src:
    :param mode:
    :param n_select:
    :param n_jobs:
    :return:
    """
    from mne.parallel import parallel_func
    from functools import partial
    # from tools_general import _extract_correlated
    from tools_general import save_json_from_numpy
    import os

    n_parc = len(labels)

    if method == 'svd':
        print('applying svd on each parcel... it may take some time')
        func = partial(_extract_svd, data, src, n_select)
        parallel, extract_svd_prl, _ = parallel_func(func, n_jobs=n_jobs)
        parcel_series = parallel(extract_svd_prl(label) for label in labels)
    elif method == 'corr':
        print('applying extraction on each parcel... it may take some time')
        func = partial(_extract_correlated, data, src, n_select)
        parallel, extract_correlated_prl, _ = parallel_func(func, n_jobs=n_jobs)
        parcel_series = parallel(extract_correlated_prl(label) for label in labels)

    elif method == 'ssd':
        print('applying ssd on each parcel... it may take some time')
        parcel_series = [None] * n_parc
        spatial_patterns = [None] * n_parc
        for this_parc, label in enumerate(labels):
            this_parc == int(n_parc / 2) and print('... We are half way done! ;-)')
            parcel_series[this_parc] = _extract_ssd(data, label, src, fs, freqs, n=n_select)

    return parcel_series

def _extract_ssd(data_orig_src, label, src, fs, freqs, n=1):
    """

    :param stc:
    :param labels_mod: should be of class ModifiedLabel
    :return:
    """
    lbl_idx, _ = label_idx_whole_brain(src, label)
    data_lbl = data_orig_src[lbl_idx, :]
    x_ssd_, _, _, _ = ssd(data_lbl, fs, fc=freqs)
    n = x_ssd_.shape[0] if n is None else n

    # !!! the next line was changed
    return x_ssd_[:n, :]

def ssd(data, fs, fc, method='filter', n_keep=None):
    """
    The function implimenting Spatio-Spectral Decomposition
    Nikulin,  V.V.,  Nolte,  G.,  Curio,  G.,  2011.    A  novel  method  for  reliableand  fast  extraction  of
    neuronal EEG/MEG  oscillations  on  the  basis  of spatio-spectral decomposition.  NeuroImage 55, 1528–1535.
    doi:10.1016/j.neuroimage.2011.01.057
    parameters
    -----------
    :param data: numpy array [channel x time]:
    :param fs: integer
               sampling frequency
    :param freqs: numpy ndarray [3 x 2]
    :param method: string
                   'time' or 'fft'
    :param n_keep:
    :return:
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    (c) Mina Jamshidi Idaji, Nov. 2020
    minajamshidi91@gmail.com
    github.com/minajamshidi
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS
    OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY
    AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER
    OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
    DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
    DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
    IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
    OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
    """
    from scipy.signal import butter, filtfilt
    from scipy.linalg import eig, lstsq

    x = np.real(data)

    if method == 'filter':
        freqs = np.array([[fc - 1, fc + 1], [fc - 3, fc + 3], [fc - 2, fc + 2]])
        b_s, a_s = butter(2, freqs[0, :] / fs * 2, 'bandpass')
        xs = hilbert_(filtfilt(b_s, a_s, x))
        b_n1, a_n1 = butter(2, freqs[1, :] / fs * 2, 'bandpass')
        y1 = filtfilt(b_n1, a_n1, x)
        b_n2, a_n2 = butter(2, freqs[2, :] / fs * 2, 'bandstop')
        xn = hilbert_(filtfilt(b_n2, a_n2, y1))

        cov_sig = np.real(np.cov(xs))
        cov_noise = np.real(np.cov(xn))

    eig_val, eig_vec = eig(cov_sig)
    eig_val, eig_vec = np.real(eig_val), np.real(eig_vec)

    ev_sorted = np.sort(eig_val)[::-1]
    sort_idx = np.argsort(eig_val)[::-1]
    eig_vec = eig_vec[:, sort_idx]
    tol = ev_sorted[0] * 10 ** -6
    r = np.sum(ev_sorted > tol)

    if r < x.shape[0]:
        lambda2 = ev_sorted[0:r].reshape((1, r))
        whitening_mat = eig_vec[:, 0:r] * (1 / np.sqrt(lambda2))
    else:
        whitening_mat = np.eye(cov_sig.shape[0], cov_sig.shape[1])

    cov_s_r = np.dot(np.dot(whitening_mat.T, cov_sig), whitening_mat)
    cov_n_r = np.dot(np.dot(whitening_mat.T, cov_noise), whitening_mat)

    eig_val, spatial_filter = eig(cov_s_r, cov_s_r + cov_n_r)

    sort_idx = np.argsort(eig_val)[::-1]
    eig_val = eig_val[sort_idx]
    spatial_filter = spatial_filter[:, sort_idx]
    spatial_filter = spatial_filter[:, 0:n_keep] if n_keep is not None else spatial_filter

    spatial_filter = np.dot(whitening_mat, spatial_filter)
    spatial_pattern = lstsq(np.linalg.multi_dot([spatial_filter.T, cov_sig, spatial_filter]), np.dot(spatial_filter.T, cov_sig))[0]
    spatial_pattern = spatial_pattern.T
    #!!! next line was changed
    x_ssd = np.dot(spatial_filter.T, x)

    return x_ssd, spatial_pattern, spatial_filter, eig_val

def _extract_svd(data, src, n, label):
    from sklearn.decomposition import TruncatedSVD
    """
    - apply svd on time series of the voxels of the given parcel
    - if n=None, as many as the svd components are selected.pkl that they explain >=95% of the variance
    - if n=n_select, n_select components are selected.pkl
    :param data: [vertex x time]
    :param n:
    :return:
    """
    lbl_idx, _ = label_idx_whole_brain(src, label)
    data_lbl = data[lbl_idx, :]
    svd = TruncatedSVD(n_components=n)
    svd.fit(data_lbl)
    component = svd.components_ * svd.singular_values_[np.newaxis, :].T
    return component

def label_idx_whole_brain(src, label):
    """
    finding the vertex numbers corresponding to vertices in parcel specified in label
    :param src: source spaces
    :param label: label object of the desired parcel
    :return: parc_idx: indexes of the vertices in label,
             parc_hemi_idx: indexes of the vertices in label, but in the corresponding hemisphere
    """
    offset = src[0]['vertno'].shape[0]
    this_hemi = 0 if (label.hemi == 'lh') else 1
    idx, _, parc_hemi_idx = np.intersect1d(label.vertices, src[this_hemi]['vertno'], return_indices=True)
    # parc_hemi_idx = np.searchsorted(src[this_hemi]['vertno'], idx)
    parc_idx = parc_hemi_idx + offset * this_hemi

    return parc_idx, parc_hemi_idx

def plot_colorbar(data, cmap, ori='vertical'):
    import matplotlib as mpl
    from matplotlib import pyplot as plt
    data = np.sort(data, axis=0)
    if ori == 'vertical':
        fig, ax = plt.subplots(figsize=(1, 6))
        fig.subplots_adjust(right=0.5)
    elif ori == 'horizontal':
        fig, ax = plt.subplots(figsize=(6, 1))
        fig.subplots_adjust(bottom=0.5)
    norm = mpl.colors.Normalize(vmin=data[0], vmax=data[-1])
    cb1 = mpl.colorbar.ColorbarBase(ax, cmap=cmap, norm=norm, orientation=ori)
    return fig

def _get_global_reject_epochs(raw, decim):
    """
    Author: Denis Engemann <denis.engemann@gmail.com>
    Computes the threshold for global rejection of epochs based on the amplitude
    Parameters
    ________
    raw : instance of mne.Raw
        Raw instance with signals to be cleaned
    decim : int
        decimation factor, used only for computation
    Returns
    -------
    reject : dict
        threshold for various types of channels, key - sensor type, value - rejection threshold
    """
    import mne
    from autoreject import get_rejection_threshold

    duration = 3.
    events = mne.make_fixed_length_events(
        raw, id=3000, start=0, duration=duration)

    epochs = mne.Epochs(
        raw, events, event_id=3000, tmin=0, tmax=duration, proj=False,
        baseline=None, reject=None)
    epochs.apply_proj()
    epochs.load_data()
    epochs.pick_types(meg=True)
    reject = get_rejection_threshold(epochs, decim=decim)
    return reject


def euclid(x, y, axis=0):
    # from Travers et al.
    if axis is None:
        return np.sqrt(np.sum(np.power(x-y, 2)))
    else:
        return np.sqrt(np.sum(np.power(x - y, 2),axis=axis))

def surface_laplacian(epochs, leg_order=50, m=4, smoothing=1e-5, montage='standard_1020'):
    # from Travers et al.
    """
    This function attempts to compute the surface laplacian transform to an mne Epochs object. The
    algorithm follows the formulations of Perrin et al. (1989) and it consists for the most part in a
    nearly-literal translation of Mike X Cohen's 'Analyzing neural time series data' corresponding MATLAB
    code (2014).

    INPUTS are:
        - epochs: mne Epochs object
        - leg_order: maximum order of the Legendre polynomial
        - m: smothness parameter for G and H
        - smoothing: smothness parameter for the diagonal of G
        - montage: montage to reconstruct the transformed Epochs object (same as in raw data import)

    OUTPUTS are:
        - before: unaffected reconstruction of the original Epochs object
        - after: surface laplacian transform of the original Epochs object

    References:
        - Perrin, F., Pernier, J., Bertrand, O. & Echallier, J.F. (1989). Spherical splines for scalp
          potential and current density mapping. Electroencephalography and clinical Neurophysiology, 72,
          184-187.
        - Cohen, M.X. (2014). Surface Laplacian In Analyzing neural time series data: theory and practice
          (pp. 275-290). London, England: The MIT Press.
    """
    # import libraries
    import numpy as np
    from scipy import special
    import math
    import mne

    epochs = epochs.copy().pick_types(eeg=True)
    # get electrodes positions
    locs = epochs._get_channel_positions()

    x = locs[:,0]
    y = locs[:,1]
    z = locs[:,2]

    # arrange data
    # n_eeg = np.argmin([ch['kind'] == 2 for ch in epochs.info['chs']])
    # data = epochs.get_data()[:, :n_eeg] # data
    data = epochs.get_data() # data
    data = np.rollaxis(data, 0, 3)
    orig_data_size = np.squeeze(data.shape)

    numelectrodes = len(x)

    # normalize cartesian coordenates to sphere unit
    def cart2sph(x, y, z):
        hxy = np.hypot(x, y)
        r = np.hypot(hxy, z)
        el = np.arctan2(z, hxy)
        az = np.arctan2(y, x)
        return az, el, r

    junk1, junk2, spherical_radii = cart2sph(x,y,z)
    maxrad = np.max(spherical_radii)
    x = x/maxrad
    y = y/maxrad
    z = z/maxrad

    # compute cousine distance between all pairs of electrodes
    cosdist = np.zeros((numelectrodes, numelectrodes))
    for i in range(numelectrodes):
        for j in range(i+1,numelectrodes):
            cosdist[i,j] = 1 - (((x[i] - x[j])**2 + (y[i] - y[j])**2 + (z[i] - z[j])**2)/2)

    cosdist = cosdist + cosdist.T + np.identity(numelectrodes)

    # get legendre polynomials
    legpoly = np.zeros((leg_order, numelectrodes, numelectrodes))
    for ni in range(leg_order):
        for i in range(numelectrodes):
            for j in range(i+1, numelectrodes):
                #temp = special.lpn(8,cosdist[0,1])[0][8]
                legpoly[ni,i,j] = special.lpn(ni+1,cosdist[i,j])[0][ni+1]

    legpoly = legpoly + np.transpose(legpoly,(0,2,1))

    for i in range(leg_order):
        legpoly[i,:,:] = legpoly[i,:,:] + np.identity(numelectrodes)

    # compute G and H matrixes
    twoN1 = np.multiply(2, range(1, leg_order+1))+1
    gdenom = np.power(np.multiply(range(1, leg_order+1), range(2, leg_order+2)), m, dtype=float)
    hdenom = np.power(np.multiply(range(1, leg_order+1), range(2, leg_order+2)), m-1, dtype=float)

    G = np.zeros((numelectrodes, numelectrodes))
    H = np.zeros((numelectrodes, numelectrodes))

    for i in range(numelectrodes):
        for j in range(i, numelectrodes):
            g = 0
            h = 0
            for ni in range(leg_order):
                g = g + (twoN1[ni] * legpoly[ni,i,j]) / gdenom[ni]
                h = h - (twoN1[ni] * legpoly[ni,i,j]) / hdenom[ni]
            G[i,j] = g / (4*math.pi)
            H[i,j] = -h / (4*math.pi)
    G = G + G.T
    H = H + H.T
    G = G - np.identity(numelectrodes) * G[1,1] / 2
    H = H - np.identity(numelectrodes) * H[1,1] / 2
    if np.any(orig_data_size==1):
        data = data[:]
    else:
        data = np.reshape(data, (orig_data_size[0], np.prod(orig_data_size[1:3])))

    # compute C matrix
    Gs = G + np.identity(numelectrodes) * smoothing
    GsinvS = np.sum(np.linalg.inv(Gs), 0)
    dataGs = np.dot(data.T, np.linalg.inv(Gs))
    C = dataGs - np.dot(np.atleast_2d(np.sum(dataGs, 1)/np.sum(GsinvS)).T, np.atleast_2d(GsinvS))

    # apply transform
    # original = np.reshape(data, orig_data_size)
    surf_lap = np.reshape(np.transpose(np.dot(C,np.transpose(H))), orig_data_size)

    # re-arrange data into mne's Epochs object
    events = epochs.events
    event_id = epochs.event_id
    ch_names = epochs.ch_names
    sfreq = epochs.info['sfreq']
    tmin = epochs.tmin

    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types='eeg')

    # original = np.rollaxis(original, 2, 0)
    surf_lap = np.rollaxis(surf_lap, 2, 0)

    # before = mne.EpochsArray(data=original, info=info, events=events, event_id=event_id, tmin=tmin, on_missing='ignore')
    after = mne.EpochsArray(data=surf_lap, info=info, events=events, event_id=event_id, tmin=tmin, on_missing='ignore')
    after.metadata = epochs.metadata.copy()
    return after

def laplacian_derrivation(locs,leg_order=50, m=4, smoothing=1e-5):

    import math
    from scipy import special

    x = locs[:,0]
    y = locs[:,1]
    z = locs[:,2]

    numelectrodes = len(x)

    # normalize cartesian coordenates to sphere unit
    def cart2sph(x, y, z):
        hxy = np.hypot(x, y)
        r = np.hypot(hxy, z)
        el = np.arctan2(z, hxy)
        az = np.arctan2(y, x)
        return az, el, r

    junk1, junk2, spherical_radii = cart2sph(x,y,z)
    maxrad = np.max(spherical_radii)
    x = x/maxrad
    y = y/maxrad
    z = z/maxrad

    # compute cousine distance between all pairs of electrodes
    cosdist = np.zeros((numelectrodes, numelectrodes))
    for i in range(numelectrodes):
        for j in range(i+1,numelectrodes):
            cosdist[i,j] = 1 - (((x[i] - x[j])**2 + (y[i] - y[j])**2 + (z[i] - z[j])**2)/2)

    cosdist = cosdist + cosdist.T + np.identity(numelectrodes)

    # get legendre polynomials
    legpoly = np.zeros((leg_order, numelectrodes, numelectrodes))
    for ni in range(leg_order):
        for i in range(numelectrodes):
            for j in range(i+1, numelectrodes):
                #temp = special.lpn(8,cosdist[0,1])[0][8]
                legpoly[ni,i,j] = special.lpn(ni+1,cosdist[i,j])[0][ni+1]

    legpoly = legpoly + np.transpose(legpoly,(0,2,1))

    for i in range(leg_order):
        legpoly[i,:,:] = legpoly[i,:,:] + np.identity(numelectrodes)

    # compute G and H matrixes
    twoN1 = np.multiply(2, range(1, leg_order+1))+1
    gdenom = np.power(np.multiply(range(1, leg_order+1), range(2, leg_order+2)), m, dtype=float)
    hdenom = np.power(np.multiply(range(1, leg_order+1), range(2, leg_order+2)), m-1, dtype=float)

    G = np.zeros((numelectrodes, numelectrodes))
    H = np.zeros((numelectrodes, numelectrodes))

    for i in range(numelectrodes):
        for j in range(i, numelectrodes):
            g = 0
            h = 0
            for ni in range(leg_order):
                g = g + (twoN1[ni] * legpoly[ni,i,j]) / gdenom[ni]
                h = h - (twoN1[ni] * legpoly[ni,i,j]) / hdenom[ni]
            G[i,j] = g / (4*math.pi)
            H[i,j] = -h / (4*math.pi)
    G = G + G.T
    H = H + H.T
    G = G - np.identity(numelectrodes) * G[1,1] / 2
    H = H - np.identity(numelectrodes) * H[1,1] / 2

    # compute C matrix
    Gs = G + np.identity(numelectrodes) * smoothing
    GsinvS = np.sum(np.linalg.inv(Gs), 0)

    return G, Gs, GsinvS, H

def laplacian_toarray(data, locs):

    # data should be electrodes by time
    G, Gs, GsinvS, H = laplacian_derrivation(locs)
    dataGs = np.dot(data.T, np.linalg.inv(Gs))
    C = dataGs - np.dot(np.atleast_2d(np.sum(dataGs, 1)/np.sum(GsinvS)).T, np.atleast_2d(GsinvS))
    surf_lap = np.transpose(np.dot(C,np.transpose(H)))

    return surf_lap

def write_texture(tex_data, filename, intent=None):
    """ Write the n-dimensional numpy array 'text_data' into filename
    using gifti (.gii) or tex format.
    """
    import nibabel

    if intent is None:
        intent = 'NIFTI_INTENT_NONE'
        #intent = 'dimensionless' #?fg
        #dtype = 'NIFTI_TYPE_FLOAT32'
        tex_data.astype(np.float32)

        gii_array = nibabel.gifti.GiftiDataArray.from_array(tex_data, intent)
        gmeta_data = None
        tex_gii = nibabel.gifti.GiftiImage(darrays=[gii_array,], meta=gmeta_data)
        nibabel.gifti.write(tex_gii, filename)

def leadfield_of_patch(vert, patch_area_cm2, label, subjects_dir,src, leadfield):
    # adapted from Nick Kapralov
    import mne
    from roiextract.utils import get_label_mask

    # 3. Calculate patch_radius in mm (!) [S = pi * r^2]
    patch_radius_mm = 10 * np.sqrt(patch_area_cm2 / np.pi)
    # 5. Get the index of this vertex in the label
    seed_idx = np.where(label.vertices == vert)[0][0]
    # 6. Use MNE function to extend seed to patch_radius_mm
    #    The function returns a usual mne.Label structure
    patch = mne.label.select_sources('fsaverage', label, seed_idx,
                                     patch_radius_mm, subjects_dir=subjects_dir)
    # 7. Get label mask (vector of 1s and 0s, 1 - source is within the ROI, 0 - outside)
    mask = get_label_mask(patch, src)
    # 8. Calculate the leadfield of the patch
    L_patch = leadfield[:, mask].sum(axis=1)

    return L_patch

def _read_vtk(file):
    '''
    From nighres
    Reads ASCII coded vtk files using pandas,
    returning vertices, faces and data as three numpy arrays.
    '''
    import pandas as pd
    import csv
    # read full file while dropping empty lines
    try:
        vtk_df = pd.read_csv(file, header=None, engine='python')
    except csv.Error:
        raise ValueError(
            'This vtk file appears to be binary coded currently only ASCII '
            'coded vtk files can be read')
    vtk_df = vtk_df.dropna()
    # extract number of vertices and faces
    number_vertices = int(vtk_df[vtk_df[0].str.contains(
                                            'POINTS')][0].iloc[0].split()[1])
    number_faces = int(vtk_df[vtk_df[0].str.contains(
                                            'POLYGONS')][0].iloc[0].split()[1])
    # read vertices into df and array
    start_vertices = (vtk_df[vtk_df[0].str.contains(
                                            'POINTS')].index.tolist()[0]) + 1
    vertex_df = pd.read_csv(file, skiprows=range(start_vertices),
                            nrows=number_vertices, delim_whitespace=True,
                            header=None, engine='python')
    if np.array(vertex_df).shape[1] == 3:
        vertex_array = np.array(vertex_df)
    # sometimes the vtk format is weird with 9 indices per line,
    # then it has to be reshaped
    elif np.array(vertex_df).shape[1] == 9:
        vertex_df = pd.read_csv(file, skiprows=range(start_vertices),
                                nrows=int(number_vertices / 3) + 1,
                                delim_whitespace=True, header=None,
                                engine='python')
        vertex_array = np.array(vertex_df.iloc[0:1, 0:3])
        vertex_array = np.append(vertex_array, vertex_df.iloc[0:1, 3:6],
                                 axis=0)
        vertex_array = np.append(vertex_array, vertex_df.iloc[0:1, 6:9],
                                 axis=0)
        for row in range(1, (int(number_vertices / 3) + 1)):
            for col in [0, 3, 6]:
                vertex_array = np.append(vertex_array, np.array(
                    vertex_df.iloc[row:(row + 1), col:(col + 3)]), axis=0)
        # strip rows containing nans
        vertex_array = vertex_array[~np.isnan(vertex_array)].reshape(
                                                            number_vertices, 3)
    else:
        print("vertex indices out of shape")
    # read faces into df and array
    start_faces = (vtk_df[vtk_df[0].str.contains(
                                            'POLYGONS')].index.tolist()[0]) + 1
    face_df = pd.read_csv(file, skiprows=range(start_faces),
                          nrows=number_faces, delim_whitespace=True,
                          header=None, engine='python')
    face_array = np.array(face_df.iloc[:, 1:4])
    # read data into df and array if exists
    if vtk_df[vtk_df[0].str.contains('POINT_DATA')].index.tolist() != []:
        start_data = (vtk_df[vtk_df[0].str.contains(
                                        'POINT_DATA')].index.tolist()[0]) + 3
        number_data = number_vertices
        data_df = pd.read_csv(file, skiprows=range(start_data),
                              nrows=number_data, delim_whitespace=True,
                              header=None, engine='python')
        data_array = np.array(data_df)
    else:
        data_array = None

    return vertex_array, face_array, data_array