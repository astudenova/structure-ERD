"""
Functions for signal processing and data processing.
"""
import numpy as np
import mne
from scipy.signal import butter, filtfilt, welch, find_peaks


def peak_in_spectrum(Pxx, f, band_lb=8., band_hb=12., many_peaks_choice='max', fillin_value=10.):
    """
    Computes peak frequency in the alpha band 8-12 Hz from the given spectrum

    :param numpy.ndarray Pxx: amplitude spectrum, recommended resolution - 0.1 Hz,
        recommended window - more than 5 sec (for smoothness) (dimensions - 1D)
    :param numpy.ndarray f: frequencies corresponding to the spectrum (dimensions - 1D)
    :param float band_lb: lower border of the band in which to perform a search, default 8 Hz
    :param float band_hb: higher border of the band in which to perform a search, default 8 Hz
    :param str many_peaks_choice: the action in case several peaks are found, 'avg' - compute average of peaks,
        'max' - choose peak with maximum power
    :param float fillin_value: the value that will be used if no peaks were found, default 10 Hz
    :returns: alpha_peak (float) - peak frequency in the alpha band
    """

    # find peak that are sufficiently far apart
    peak_locs, _ = find_peaks(Pxx, distance=40)

    # find all peaks that landed into te band
    alphapks = []
    for pk in peak_locs:
        if f[pk] > band_lb and f[pk] < band_hb:
            alphapks.append(f[pk])

    # if multiple peaks were found, take average
    # if no peaks were found, set peak frequency to 10 Hz
    if len(alphapks) > 1:
        if many_peaks_choice=='avg':
            alpha_peak = np.mean(alphapks)
        elif many_peaks_choice=='max':
            alpha_peak = alphapks[np.argmax(Pxx[time_to_samples(alphapks,f)])]
        else:
            raise ValueError('Possible keywords for actions in case several peaks are found are \'avg\' or \'max\'.')
    elif len(alphapks) == 1:
        alpha_peak = alphapks[0]
    else:
        alpha_peak = fillin_value

    return alpha_peak


def filtfilt_with_padding(signal, b_coeff, a_coeff, padlen):
    """
    Filters signal using manual padding with mirroring

    :param numpy.ndarray signal: signal to filter (dimensions - 1D)
    :param numpy.ndarray b_coeff: filter coefficients (dimensions - 1D)
    :param numpy.ndarray a_coeff: filter coefficients (dimensions - 1D)
    :param int padlen: the desirable window for padding
    :returns: x_filt (numpy.ndarray, 1D) - filtered signal
    """

    # make sure it is a column vector
    if len(np.array(signal).shape) > 1 and np.array(signal).shape[0] == 1:
        signal = signal.reshape((-1))
    if len(np.array(signal).shape) > 1 and np.array(signal).shape[1] == 1:
        signal = signal.reshape((-1))

    x_pad = np.hstack((np.flip(signal)[-padlen:], signal, np.flip(signal[-padlen:])))
    x_padded = filtfilt(b_coeff, a_coeff, x_pad, padtype=None)
    x_filt = x_padded[padlen:-padlen]

    return x_filt


def bsi_pearson(x_ampl, x_lowpass, n_bins=20):
    """
    Computes the baseline-shift index
    Computation is based on Nikulin et al., Clinical Neurophysiology, 2010

    :param numpy.ndarray x_ampl: amplitude envelope of frequency band of interest
        (dimensions - 1D)
    :param numpy.ndarray x_lowpass: filtered signal in the band that roughly corresponds
        to x_ampl frequency content (dimensions - 1D)
    :param int n_bins: number of bins for binning of the amplitude, default = 20
    :returns:
        bsi (float) - the baseline-shift index for a given set of two signals,
            which is essentially just a degree of correlation
        V_alpha (numpy.ndarray, 1D) - array of average values in each bin
            for the frequency band of interest
        V_bs (numpy.ndarray, 1D) - array of average values in each bin for the baseline shifts
    """

    binned_ampl = np.zeros(len(x_ampl), )
    V_alpha = np.zeros((n_bins,))
    V_bs = np.zeros((n_bins,))
    # bin data
    bin_step = int(100 / n_bins)
    bin_borders = np.percentile(np.sort(x_ampl), np.arange(0, 100, bin_step))
    bin_borders = np.append(bin_borders, np.max(x_ampl))
    for ai in range(n_bins):
        binned_ampl = binned_ampl + ai * ((bin_borders[ai] <= x_ampl) * (x_ampl < bin_borders[ai + 1]))

    # fill arrays with mean values of the bins
    for bi in range(n_bins):
        V_alpha[bi] = np.mean(x_ampl[binned_ampl == bi])
        V_bs[bi] = np.mean(x_lowpass[binned_ampl == bi])

    # calculate the slope
    M_l = np.vstack((np.ones((n_bins,)), V_alpha)).T
    M_r = V_bs
    c, _, _, _ = np.linalg.lstsq(M_l, M_r, rcond=None)
    # turn the slope into Pearson correlation coefficient
    bsi = c[1] * (np.std(V_alpha) / np.std(V_bs))

    return bsi, V_alpha, V_bs


def bsi(signal, fs, padlen=5000, alpha_peak=None, n_perm=None, beta=False):
    """
    Precomputes signals for further the baseline-shift index calculation with bsi_pearson

    :param numpy.ndarray X: signal for which computation will be carries out (dimensions - 1D)
    :param float fs: sampling frequency
    :param int padlen: number of samples that will be used for padding the signal
        when filtering, default = 50000 samples
    :param alpha_peak: peak frequency of the band of interest if precomputed before, default = None
    :param int n_perm: number of permutations to test a significance if willing, default = False,
        i.e. no permutation test will be performed
    :param bool beta: flag to compute BSI in the range [20-30] Hz, default=False
    :returns: bsi (float) - the baseline-shift index
    """

    from scipy.signal import hilbert, filtfilt

    # if alpha_peak is not precomputed, compute it here
    if alpha_peak is None:
        f, Pxx = welch(signal, fs=fs, nperseg=int(10 * fs), noverlap=int(5 * fs),
                       nfft=int(10 * fs), detrend=False)
        alpha_peak = peak_in_spectrum(Pxx, f)

    x_lowpass = filter_in_low_frequency(signal, fs, padlen=padlen, padding_mirror=True)
    if beta:
        b20, a20 = butter(N=2, Wn=np.array([20, 30]) / fs * 2, btype='bandpass')
        x_passband = filtfilt(b20, a20, signal, padlen=padlen)
    else:
        x_passband = filter_in_alpha_band(signal, fs, padlen=padlen, alpha_peak=alpha_peak, padding_mirror=True)
    x_ampl = np.abs(hilbert(x_passband))

    bsi, V_alpha, V_bs = bsi_pearson(x_ampl, x_lowpass)

    if n_perm:
        # test significance
        bsi_perm = np.zeros((n_perm,))
        for iperm in range(n_perm):
            perm_idx = np.random.permutation(np.arange(0, len(V_alpha), 1))
            # calculate the slope
            M_l = np.vstack((np.ones((len(V_alpha),)), V_alpha)).T
            M_r = V_bs[perm_idx]
            c, _, _, _ = np.linalg.lstsq(M_l, M_r, rcond=None)
            # turn the slope into Pearson correlation coefficient
            bsi_perm[iperm] = c[1] * (np.std(V_alpha) / np.std(V_bs[perm_idx]))
        if bsi > 0:
            p_val = np.sum(bsi_perm > bsi) /n_perm
        else:
            p_val = np.sum(bsi_perm < bsi) / n_perm

    if n_perm:
        return bsi, p_val
    else:
        return bsi


def filter_in_low_frequency(signal, fs, padlen, padding_mirror=False, lf=3):
    """
    Filters input in low-frequency band at 0-3Hz

    :param numpy.ndarray signal: signal to filter (dimensions - 1D if padding_mirror=True,
        otherwise can be 2D, 3D)
    :param float fs: sampling frequency
    :param padlen: the length of padded samples
    :param bool padding_mirror: whether to use mirroring when padding,
        default=False - using zero padding
    :param float lf: low frequency cut-off, defaulf=3Hz
    :return: lowpass (numpy.ndarray) - filtered signal
    """

    b_lf, a_lf = butter(N=4, Wn=lf / fs * 2, btype='lowpass')
    if padding_mirror:
        lowpass = filtfilt_with_padding(signal, b_lf, a_lf, padlen)
    else:
        lowpass = filtfilt(b_lf, a_lf, signal, padlen=padlen)

    return lowpass


def compute_envelope(data, n_epoch, n_ch, fs, alpha_peaks=None, subtract=False, beta=False, gamma=False, gammaband=False):
    """
    Computes amplitude envelope from epoched data

    :param numpy.ndarray epochs: broadband data (dimensions - 3D)
    :param int n_epoch: number of epochs
    :param int n_ch: number of channels in the data
    :param numpy.ndarray alpha_peaks: peak frequencies for each channel, if None
        will be computed inside the function (dimensions - 1D)
    :param bool subtract: flag to whether on not subtract average ER from each trial
    :returns: env_epoch (numpy.ndarray, 3D) - amplitude envelope
        with dimensions epochs x channels x time
    """
    from harmoni.extratools import hilbert_

    # if array is not 3D - return an error
    if len(data.shape) != 3:
        raise ValueError('Input data should be 3D.')

    data, epochs, channels, times = check_dimensions_3D(data, n_epoch, n_ch)

    env_epoch = np.zeros((data.shape))

    # compute average ER
    if subtract:
        epochs_avg = np.mean(data, axis=0)
        data = np.array([data[i_ep] - epochs_avg for i_ep in range(epochs)])

    # estimate padlen
    if times < 10 * fs:
        padlen = int(times / 5)
    else:
        padlen = int(10 * fs)

    if beta:
        b20, a20 = butter(N=2, Wn=np.array([20, 30]) / fs * 2, btype='bandpass')
        for i_ch in range(channels):
            beta = filtfilt(b20, a20, data[:, i_ch], padlen=1000, axis=-1)
            env_epoch[:, i_ch] = np.abs(hilbert_(beta))

        return env_epoch

    if gamma:
        b20, a20 = butter(N=2, Wn=np.array([gammaband[0], gammaband[1]]) / fs * 2, btype='bandpass')
        for i_ch in range(channels):
            beta = filtfilt(b20, a20, data[:, i_ch], padlen=1000, axis=-1)
            env_epoch[:, i_ch] = np.abs(hilbert_(beta))

        return env_epoch

    # compute spectrum for each channel
    if alpha_peaks is None:
        data_cont = np.array([data[:, i, :].reshape((-1)) for i in range(channels)])
        f, Pxx = welch(data_cont, fs=fs, nperseg=10 * fs, noverlap=5 * fs,
                       nfft=10 * fs, detrend=False)
        alpha_peaks = np.array([peak_in_spectrum(Pxx[i_ch], f) for i_ch in range(channels)])
    else:
        if len(alpha_peaks) != channels:
            raise ValueError('alpha_peaks should contain value for each channel.')

    for i_ch in range(channels):
        alpha_peak = alpha_peaks[i_ch]
        alpha = filter_in_alpha_band(data[:, i_ch], fs, padlen=padlen, alpha_peak=alpha_peak)
        # extract envelope
        env_epoch[:, i_ch] = np.abs(hilbert_(alpha))

    return env_epoch


def filter_in_alpha_band(signal, fs, padlen, alpha_peak=10, padding_mirror=False):
    """
    Filters input in alpha band based on peak frequency +/- 2Hz

    :param numpy.ndarray signal: signal to filter (dimensions - 1D if padding_mirror=True,
        otherwise can be 2D, 3D)
    :param float fs: sampling frequency
    :param padlen: the length of padded samples
    :param alpha_peak: peak frequency, default=10 Hz
    :param bool padding_mirror: whether to use mirroring when padding,
        default=False - using zero padding
    :return: alpha (numpy.ndarray) - filtered signal
    """

    adj_band = np.array([alpha_peak - 2, alpha_peak + 2])
    b10, a10 = butter(N=2, Wn=adj_band / fs * 2, btype='bandpass')
    # filter in the alpha band
    if padding_mirror:
        alpha = filtfilt_with_padding(signal, b10, a10, padlen)
    else:
        alpha = filtfilt(b10, a10, signal, padlen=padlen, axis=-1)

    return alpha


def project_eog(raw, decim=1, reject_with_threshold=False):
    """
    Computes the projections for eye-movements subspace

    Adapted from Denis Engemann <denis.engemann@gmail.com>

    :param mne.Raw raw: Raw instance to which projections will be added
    :param int decim: decimation factor, used only for computation, default = 1 (no decimation)
    :param bool reject_with_threshold: additional rejection
        of eye-movement epochs based on the amplitude, default False
    :returns: raw (mne.Raw) - instance of mne.Raw with projections added
    """
    from autoreject import get_rejection_threshold

    if reject_with_threshold:
        raw_copy = raw.copy()
        eog_epochs = mne.preprocessing.create_eog_epochs(raw_copy, ch_name=['VEOG', 'HEOG'])
        if len(eog_epochs) >= 5:
            reject_eog = get_rejection_threshold(eog_epochs, decim=decim)
            del reject_eog['eog']
        else:
            reject_eog = None
    else:
        reject_eog = None

    proj_eog = mne.preprocessing.compute_proj_eog(
        raw, average=True, reject=reject_eog, n_mag=1, n_grad=1, n_eeg=1, ch_name=['VEOG', 'HEOG'])

    raw.add_proj(proj_eog[0])


def pk_latencies_amplitudes(data, win, times, direction):
    """
    Computes peak latency and amplitude of a slow-varying process such as
    evoked response or amplitude change

    :param numpy.ndarray data: signal for which computation will be carried out
        (dimensions - 2D, epochs x time)
    :param numpy.ndarray win: window in time, where peak should be present,
        2 values - start and stop (dimensions - 1D)
    :param numpy.ndarray times: vector of time, corresponding to the data signal (dimensions - 1D)
    :param str direction: 'pos' or 'neg' direction of the peak to be found, positive is upwards, negative is downwards
    :returns: peaks (numpy.ndarray, 2D) - array with peak sample, peak latency,
        and peak amplitude computed for each epoch, i.e. with a shape (n_epochs x 3)
    """

    # if array is not 2D - return an error
    if len(data.shape) > 2:
        raise ValueError('Input data should be 2D.')
    # if data is a vector, add one dimension
    if len(data.shape) < 2:
        data = data[np.newaxis, :]
    # reshape the data, if first dimension is time
    if data.shape[0] > data.shape[1]:
        data = data.T

    n_epoch = data.shape[0]
    win_samples = np.array([np.argmin(np.abs(times - win[0])), np.argmin(np.abs(times - win[1]))])

    peaks = np.zeros((n_epoch, 3))
    for e_i in range(n_epoch):
        # cut the chunk of data according to predefined window
        epoch = data[e_i, win_samples[0]:win_samples[1]]

        if direction == 'pos':
            peak_locs, _ = find_peaks(epoch)
        elif direction == 'neg':  # if direction is negative flip the signal
            peak_locs, _ = find_peaks(-epoch)
        else:
            raise ValueError('The direction should be either \'pos\' or \'neg\'.')

        # if peaks are not found, quit the computations for current epoch
        if np.sum(peak_locs) == 0:
            print('Peaks are not found for epoch #' + str(e_i))
            continue
        # account for the window
        peak_locs = peak_locs + win_samples[0]
        pk_time = times[peak_locs]
        pk_ampl = epoch[peak_locs - win_samples[0]]
        # if several peaks, take the most extreme one
        if len(pk_ampl) > 1:
            if direction == 'pos':
                idx_max = np.argmax(pk_ampl)
            if direction == 'neg':
                idx_max = np.argmin(pk_ampl)
            peaks[e_i] = np.array([peak_locs[idx_max], pk_time[idx_max], pk_ampl[idx_max]])
        else:
            peaks[e_i] = np.array([peak_locs, pk_time, pk_ampl])[:,0]

    return peaks


def create_noise_cov(data_size, data_info):
    """
    Computes identity noise covariance with a bias of data length

    Method is by Mina Jamshidi Idaji (minajamshidi91@gmail.com)

    :param tuple data_size: size of original data (dimensions - 1D)
    :param mne.Info data_info: info that corresponds to the original data
    :returns: noise_cov (mne.Covariance) - noise covariance for further source reconstruction
    """

    data1 = np.random.normal(loc=0.0, scale=1.0, size=data_size)
    raw1 = mne.io.RawArray(data1, data_info)
    noise_cov = mne.compute_raw_covariance(raw1, tmin=0, tmax=None)

    return noise_cov


def lda_(signal, noise, win, time_vec):
    """
    Computes LDA weights for two signals

    The method is based on Blankertz et al., Single-trial analysis and classification
    of ERP components - a tutorial, NeuroImage, 2011

    The code is adapted from https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.LinearDiscriminantAnalysis.html

    :param numpy.ndarray signal: the data that will be treated as signal,
        epochs x channels x time (dimensions - 3D)
    :param numpy.ndarray noise: the data that will be treated as noise,
        epochs x channels x time (dimensions - 3D)
    :param list win: time window in which signals will be averaged
    :param numpy.ndarray time_vec: time that corresponds to the data (dimensions - 1D)
    :returns:
        clf_weights (numpy.array, 1D) - weights of the LDA filter, have dimensions (channels,)
        clf_pattern(numpy.array, 1D) - spatial pattern that corresponds to LDA filter,
        have dimensions (channels,)
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    # if array is not 3D - return an error
    if len(signal.shape) != 3 or len(noise.shape) != 3:
        raise ValueError('Input data should be 3D.')

    # compute samples corresponding to window
    win_samples = np.array([np.argmin(np.abs(time_vec - win[0])),
                            np.argmin(np.abs(time_vec - win[1]))])
    # average signal and noise within predefined window
    sig_avg = np.mean(signal[:, :, win_samples[0]:win_samples[1]], axis=2)
    noise_avg = np.mean(noise[:, :, win_samples[0]:win_samples[1]], axis=2)
    # prepare arrays for LDA
    trials = np.hstack((np.ones((signal.shape[0],)), np.zeros((signal.shape[0],))))
    data = np.vstack((sig_avg,
                      noise_avg[np.random.random_integers(0, noise.shape[0] - 1, size=signal.shape[0])]))
    # run lda
    clf = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
    clf.fit(data, trials)
    clf_weights = clf.coef_.T
    cov_data = np.cov(data.T)
    clf_pattern = (cov_data @ clf_weights) @ np.linalg.pinv((clf_weights.T @ cov_data) @ clf_weights)

    return clf_weights.reshape((-1)), clf_pattern.reshape((-1))


def from_cont_to_epoch(data, n_epoch, n_times):
    """
    Reshapes continuous data with dimensions channels x time
    to epoched data with dimensions epochs x channels x time

    :param numpy.ndarray data: data to reshape (dimensions - 2D)
    :param int n_epoch: number of epochs
    :param int n_times: number of time points in each epoch
    :returns: data_ep (numpy.ndarray, 3D) - epoched data with dimensions epochs x channels x time
    """
    # if data is not 2D - return an error
    if len(data.shape) != 2:
        raise ValueError('Input data should be 2D.')

    (_, times) = data.shape
    # if data array is time x channels - reshape
    if n_epoch * n_times != times:
        data = data.T

    data_ep = np.array([data[:, e_i * n_times:(e_i + 1) * n_times] for e_i in range(n_epoch)])

    return data_ep


def from_epoch_to_cont(data, n_ch, n_epoch, wings=None):
    """
    Reshapes epoched data with dimensions epochs x channels x time
    to continuous data with dimensions channels x time

    :param numpy.ndarray data: data to reshape, epochs x channels x time (dimensions - 3D)
    :param int n_ch: number of channels in the data
    :param int n_epoch: number of epochs
    :param int wings: number of sample to cut from each side to avoid artifacts, default = None
    :returns: data_cont (numpy.ndarray, 3D) - continuous data with dimensions channels x time
    """
    # if array is not 3D - return an error
    if len(data.shape) != 3:
        raise ValueError('Input data should be 3D.')

    data, epochs, channels, times = check_dimensions_3D(data, n_epoch, n_ch)

    if wings is None:
        data_cont = np.zeros((channels, epochs * times))
        for i in range(epochs):
            data_cont[:, i * times:(i + 1) * times] = data[i, :channels]
    else:
        data_cont = np.zeros((channels, epochs * (times - 2 * wings)))
        for i in range(epochs):
            data_cont[:, i * (times - 2 * wings):(i + 1) * (times - 2 * wings)] = \
                data[i, :channels, wings:-wings]

    return data_cont


def apply_spatial_filter(data, spat_filter, spat_pattern, n_ch, n_epoch):
    """
    Applies spatial filter to the data and normalized on spatial pattern

    :param numpy.ndarray data: data to filter, epochs x channels x time (dimensions - 3D)
    :param numpy.ndarray spat_filter: a single spatial filter, the length of the vector
        should be equal number of channels (dimensions - 1D)
    :param numpy.ndarray spat_pattern: a corresponding spatial pattern, the length
        of the vector should be equal number of channels (dimensions - 1D)
    :param int n_ch: number of channels in the data
    :param int n_epoch: number of epochs
    :returns: data_spat (numpy.ndarray, 2D) - continuous data with dimensions epochs x time
    """
    # if array is not 3D - return an error
    if len(data.shape) != 3:
        raise ValueError('Input data should be 3D.')

    data, epochs, channels, _ = check_dimensions_3D(data, n_epoch, n_ch)

    data_spat = np.array([spat_filter.T @ data[i, :channels] for i in range(epochs)])
    data_spat = data_spat * np.std(spat_pattern)

    return data_spat


def check_dimensions_3D(data, n_epoch, n_ch):
    """
    Check the dimensions of 3D array
    Should be epochs x channels x time

    :param numpy.ndarray data: data to check (dimensions - 3D)
    :param int n_ch: number of channels in the data
    :param int n_epoch: number of epochs
    :returns:
        data (numpy.ndarray, 2D) - data with dimensions epochs x channels x time;
        epochs (int) - number of epochs;
        channels (int) - number of channels;
        times (int) - number of time samples
    """
    (epochs, channels, times) = data.shape

    # check if first dimension is epochs
    if epochs != n_epoch:
        epoch_dim = np.where(np.array(data.shape) == n_epoch)[0][0]
        data = np.swapaxes(data, epoch_dim, 0)
        epochs = n_epoch
    # check if second dimension is channels
    if channels != n_ch:
        sen_dim = np.where(np.array(data.shape) == n_ch)[0][0]
        data = np.swapaxes(data, sen_dim, 1)
        channels = n_ch

    times = data.shape[2]

    return data, epochs, channels, times


def alpha_env_flat(data, fs, n_ch, nperseg=10, noverlap=5):
    """
    Computes envelope of the signal

    :param numpy.ndarray data: broadband signal channels x time (dimension - 2D)
    :param float fs: sampling frequency
    :param int n_ch: number of channels
    :param float nperseg: number of points for a segment, for spectrum computation
    :param float noverlap: number of points for an overlap, for spectrum computation
    :return: env (numpy.ndarray, 2D) - alpha amplitude envelope of the signal
    """
    from scipy.signal import filtfilt, welch, butter, hilbert

    if data.shape[0] != n_ch:
        data = data.T
    f, Pxx = welch(data, fs=fs, nperseg=int(nperseg * fs),
                   noverlap=int(noverlap * fs), nfft=int(10 * fs), detrend=False)
    alpha_peak = peak_in_spectrum(np.mean(Pxx, axis=0), f)
    adj_band = np.array([alpha_peak - 2, alpha_peak + 2])
    b10, a10 = butter(N=2, Wn=adj_band / fs * 2, btype='bandpass')
    # filter in the alpha band
    alpha = filtfilt(b10, a10, data, padlen=500, axis=-1)
    # hilbert, envelope
    env = np.abs(hilbert(alpha))

    return env

def sorted_sensors(raw_ch_names, seq=None, seq_num=None):
    import itertools
    ch_map = {}
    for ch in raw_ch_names:
        if len(ch) < 4:
            ch_map.update({ch: [ch[0], ch[-1]]})
        else:
            ch_map.update({ch: [ch[0], ch[-2:]]})

    if not seq:
        seq = ['A', 'F', 'C', 'T', 'P', 'O']
    if not seq_num:
        seq_num = ['9', '7', '5', '3', '1', 'z', '2', '4', '6', '8', '10']
    seq_pairs = [s for s in itertools.product(seq, seq_num)]
    sen_sorted = []
    for s in seq_pairs:
        for k, v in ch_map.items():
            if v[0] == s[0] and v[1] == s[1]:
                sen_sorted.append(k)

    sen_sorted_idx = [raw_ch_names.index(sen_sorted[i]) for i in range(len(sen_sorted))]

    return sen_sorted, sen_sorted_idx


def time_to_samples(win, times):
    """
    Computes time samples from time window

    :param win: starting and stopping time points (or more)
    :param times: time vector
    :return: win_samp (numpy.ndarray, 1D) - samples of the time window
    """
    win_samp = []
    for iwin in win:
        win_samp.append(np.argmin(np.abs(times - iwin)))

    return np.array(win_samp)

def create_raw_for_source_reconstruction(raw, fs, decim=5):
    """
    Prepare the data for source reconstruction

    :param mne.Raw raw: data to prepare
    :param float fs: sampling frequency
    :param int decim: decimation factor, default decim = 5
    :returns: evoked_raw (mne.EvokedArray) - data that can be passed to source reconstruction
    """

    # create new info without eog and ecg channels
    noneeg_ch = [str(raw.info['chs'][i]['kind'])[:2] != '2 ' for i in range(len(raw.ch_names))]
    if np.sum(noneeg_ch) > 0:
        # if ecg and eog channels are present
        raw_info = mne.create_info(ch_names=raw.info.ch_names[:-np.sum(noneeg_ch)], sfreq=fs,
                               ch_types=['eeg'] * len(raw.info.ch_names[:-np.sum(noneeg_ch)]))
    else:
        raw_info = mne.create_info(ch_names=raw.info.ch_names, sfreq=fs,
                               ch_types=['eeg'] * len(raw.info.ch_names))

    # create new raw
    raw_data = raw.get_data(picks='eeg')
    evoked_raw = mne.EvokedArray(raw_data, raw_info, tmin=0, nave=1)
    evoked_raw.decimate(decim)
    evoked_raw.set_eeg_reference(projection=True)

    return evoked_raw

def create_erp_for_source_reconstruction(erp, decim=10, n_ch=62):
    """
    Prepare the data for source reconstruction
    :param mne.Epochs erp: data to prepare
    :param int decim: decimation factor, default decim = 10
    :param int n_ch: number of channels (electrodes, sensors) in the data, default n_ch = 62
    :returns: evoked_erp (mne.EvokedArray) - data that can be passed to source reconstruction
    """

    # extract the data
    if decim>1:
        erp.decimate(decim)
    erp_data = erp.get_data()

    # if data array is not 3D - return an error
    if len(erp_data.shape) != 3:
        raise ValueError('Input data should be epoched.')

    epochs, channels, times = erp_data.shape
    # check if first dimension is epochs
    if epochs != len(erp.events):
        epoch_dim = np.where(np.array(erp_data.shape) == len(erp.events))[0][0]
        erp_data = np.swapaxes(erp_data, epoch_dim, 0)
        epochs = len(erp.events)

    # check if second dimension is channels
    if channels != n_ch:
        erp_data = np.swapaxes(erp_data, 2, 1)
        channels, times = times, channels

    # flatten the data
    erp_full = from_epoch_to_cont(erp_data, channels, epochs)

    # create evoked array for further reconstruction
    evoked_erp = mne.EvokedArray(erp_full, erp.info, tmin=0, nave=erp_full.shape[0])
    evoked_erp.set_eeg_reference(projection=True)

    return evoked_erp


def source_of_topo_with_eloreta(patterns, epochs_array, noise_cov, forward, num_comp):
    """
    Finds a dipole location with maximal power for a matrix of spatial topographies based on eLORETA

    :param numpy.array patterns: spatial topographies channels x num_comp
    :param mne.EpochsArray epochs_array: template instance
    :param mne.Covariance noise_cov: noise covariance
    :param mne.Forward forward: forward solution
    :param int num_comp: number of spatially filtered components
    :return:
    vertices_all_order (numpy.array) - numbers of vertices with maximal power for each component num_comp x 1,
    var_exp (numpy.array) - explained variance of eLORETA solution num_comp x 1
    """

    inv_op = mne.minimum_norm.make_inverse_operator(epochs_array.info, forward, noise_cov,
                                                    loose=1.0, fixed=False)
    vertices_all_order = np.zeros((num_comp,), dtype=int)
    var_exp = np.zeros((num_comp,))
    for comp in range(num_comp):
        epochs_array._data = patterns[:, comp].reshape((-1, 1))

        stc_el, res = mne.minimum_norm.apply_inverse(epochs_array.copy(), inverse_operator=inv_op,
                                                     lambda2=0.05, method='eLORETA', pick_ori='normal',
                                                     return_residual=True)
        var_exp[comp] = 1 - np.var(res._data) / np.var(epochs_array._data)
        vertices_all_order[comp] = np.argmax(np.abs(stc_el.data))

    return vertices_all_order, var_exp


def source_of_topo_with_dipfit(patterns, epochs_array, noise_cov, src, bem_sol_dir, trans_dir, num_comp):
    """
    Finds a dipole location for a matrix of spatial topographies based on dipole fitting

    :param numpy.array patterns: spatial topographies channels x num_comp
    :param mne.EpochsArray epochs_array: template instance
    :param mne.Covariance noise_cov: noise covariance
    :param mne.SourceSpaces src: source space to map dipole location to
    :param str bem_sol_dir: file with bem solution
    :param str trans_dir: file with head->MRI transform
    :param int num_comp: number of spatially filtered components
    :return: vertices_all_order (numpy.array) - numbers of vertices for each component num_comp x 1,
    """

    vertices_all_order = np.zeros((num_comp,), dtype=int)
    for comp in range(num_comp):
        epochs_array._data = patterns[:, comp].reshape((-1, 1))

        dip, res = mne.fit_dipole(epochs_array, noise_cov, bem_sol_dir,
                                  trans_dir, min_dist=5, n_jobs=20)
        dip_loc_grid = dip_pos_to_voxel(src, dip.pos[0])
        hemi = 1 if np.isnan(dip_loc_grid[0]) else 0
        vertices_all_order[comp] = collapse_vert_tonorm(dip_loc_grid[hemi], hemi, src)

    return vertices_all_order


def dip_pos_to_voxel(src, dip_pos):
    lh = src[0]
    rh = src[1]
    lh_dist = []
    rh_dist = []
    lh_loc = np.nan
    rh_loc = np.nan
    for i, pos in enumerate(lh['rr']):
        if lh['inuse'][i]:
            lh_dist.append(np.linalg.norm(pos - dip_pos))
    for i, pos in enumerate(rh['rr']):
        if rh['inuse'][i]:
            rh_dist.append(np.linalg.norm(pos - dip_pos))
    lh_dist_min = np.min(lh_dist)
    rh_dist_min = np.min(rh_dist)
    if lh_dist_min > rh_dist_min:
        # put dipole into right hemi
        rh_loc = int(rh['vertno'][np.argmin(rh_dist)])
    else:
        # put dipole into left hemi
        lh_loc = int(lh['vertno'][np.argmin(lh_dist)])

    return [lh_loc, rh_loc]


def collapse_vert_tonorm(vertex, hemi, src):
    # adapted from vertex_index_full
    n_vox_lh = src[0]['vertno'].shape[0]
    vert_full = np.append(src[0]['vertno'], n_vox_lh + src[1]['vertno'])
    _, idx1, idx2 = np.intersect1d(vertex, vert_full, return_indices=True)
    if hemi == 0:
        return idx2
    else:
        return idx2 + n_vox_lh




def find_trend(data):
    """
    Finding a trend in the chuck of data
    :param numpy.ndarray data: data vector, dimension 1D
    :return:
    the trend
    """
    from scipy.stats import pearsonr
    return pearsonr(data, np.arange(0, len(data), 1))[0]

def find_slope(data):
    """
    Finding a slope in the chuck of data with linreg
    :param numpy.ndarray data: data vector, dimension 1D
    :return:
    the slope
    """
    M_l = np.vstack((np.ones((len(data),)), np.arange(0, len(data), 1))).T
    M_r = data
    c, _, _, _ = np.linalg.lstsq(M_l, M_r, rcond=None)
    return c[1]

def find_power_ratio(Pxx, f, alpha_peak=None, rangehz = None, mode='peak'):

    '''
    The function computes power as a ration.

    :param numpy.ndarray Pxx: power spectra at one channels
    :param numpy.ndarray f: corresponding frequency vector
    :param float alpha_peak: value of peak frequency, if mode is 'peak', default = None
    :param list rangehz: list of values of frequency range, if the mode is 'range', default = None
    :param str mode: flag to compute either peak based power (mode='peak') or range based power (mode='range')
    :return: float power ratio
    '''

    if mode == 'peak':
        if not alpha_peak:
            raise ValueError('The mode is peak; please provide peak value.')
        band_win = time_to_samples([alpha_peak-2, alpha_peak+2], f)
        noise_win = time_to_samples([alpha_peak-3, alpha_peak+3], f)
        # find power ratio
        band_power = np.mean(Pxx[band_win[0]:band_win[1]])
        noise_power = 0.5 * (np.mean(Pxx[noise_win[0]:band_win[0]]) + np.mean(
            Pxx[band_win[1]:noise_win[1]]))
        power_ratio = band_power / noise_power
    elif mode == 'range':
        if not rangehz:
            raise ValueError('The mode is range; please provide range consisting of two values.')
        if len(rangehz) !=2:
            raise ValueError('The mode is range; please provide range consisting of two values.')
        band_win = time_to_samples([rangehz[0], rangehz[1]], f)
        noise_win = time_to_samples([1, 50], f)
        band_power = np.mean(Pxx[band_win[0]:band_win[1]])
        noise_power = np.mean(Pxx[noise_win[0]:noise_win[1]])
        power_ratio = band_power / noise_power

    return power_ratio

def alpha_fooofed(X,fs, many_peaks_choice='max'):
    '''
    The function computes frequency and power of alpha rhythm based on fooof estimate.

    :param numpy.ndarray X: braodband time series from one channel, timex1
    :param float fs: sampling frequency
    :param str many_peaks_choice: the action in case several peaks are found, 'avg' - compute average of peaks,
        'max' - choose peak with maximum power
    :return: a list where first value is frequency of the peak and second the peak power
    '''

    from fooof import FOOOF
    from scipy.signal import welch

    fm = FOOOF(max_n_peaks=5, min_peak_height=0.1, verbose=False)
    freq_range = [2, 50]

    f, Pxx = welch(X, fs=fs, nperseg=5*fs, noverlap=2.5*fs, nfft=5*fs, detrend=False)

    fm.fit(f, Pxx, freq_range)

    idx = (fm.peak_params_[:, 0] > 7) * (fm.peak_params_[:, 0] < 13)
    alpha_pk = fm.peak_params_[idx,0]
    if len(alpha_pk) == 0:
        return [np.nan, np.nan]
    if len(alpha_pk) == 1:
        return [fm.peak_params_[idx, 0][0],fm.peak_params_[idx, 1][0]]
    else:
        if many_peaks_choice == 'avg':
            cntr_pk = len(alpha_pk)//2
            return [fm.peak_params_[idx, 0][cntr_pk],fm.peak_params_[idx, 1][cntr_pk]]
        elif many_peaks_choice == 'max':
            cntr_pk = np.argmax(fm.peak_params_[idx, 1])
            return [fm.peak_params_[idx, 0][cntr_pk], fm.peak_params_[idx, 1][cntr_pk]]
        else:
            raise ValueError('many_peaks_choice can be either \'avg\' or \'max\'.')


def aperiodic_exp(X, fs, freq_range, return_intercept=False):
    '''
    The function computes slope of aperiodic spectral component (1/f slope) with fooof estimate.

    :param numpy.ndarray X: broadband time series from one channel, timex1
    :param float fs: sampling frequency
    :param list freq_range: the range of frequencies to fit the model
    :param bool return_intercept:flag to return int intercept of the fit, default = False
    :return: float of a 1/f slope, if return intercept=True than list [1/f slope, 1/f intercept]
    '''

    from fooof import FOOOF
    from scipy.signal import welch

    fm = FOOOF(max_n_peaks=5, min_peak_height=0.1, verbose=False)

    f, Pxx = welch(X, fs=fs, nperseg=5*fs, noverlap=2.5*fs, nfft=5*fs, detrend=False)

    fm.fit(f, Pxx, freq_range)

    if return_intercept:
        return [fm.aperiodic_params_[1],fm.aperiodic_params_[0]]
    else:
        return fm.aperiodic_params_[1]


def delta_TtTc(X, fs):
    """
    Computes delta CT which estimated the non-sinusoidality of oscillations,
    as if further from zero the more non-sinusoidal oscillations are

    :param numpy.array X: data time x 1
    :param float fs: sampling frequency
    :return: delta_ct (float) : value for input data
    """
    from scipy.signal import filtfilt, butter
    b1, a1 = butter(N=2, Wn=np.array([7, 25]) / fs * 2, btype='bandpass')
    X_filt = filtfilt(b1, a1, X)

    zero_crossings = np.where(np.diff(np.sign(X_filt)))[0]
    first_period = np.sign(X_filt[zero_crossings[0] + 1])
    num_periods = len(zero_crossings) // 2 - 1
    Tt = np.zeros((num_periods,))
    Tc = np.zeros((num_periods,))
    time_vec = np.arange(0, len(X)/fs, 1/fs)
    for pi in range(num_periods):
        if first_period < 0:
            Tt[pi] = time_vec[zero_crossings[2 * pi + 1]] - time_vec[zero_crossings[2 * pi]]
            Tc[pi] = time_vec[zero_crossings[2 * (pi + 1)]] - time_vec[zero_crossings[2 * pi + 1]]
        else:
            Tc[pi] = time_vec[zero_crossings[2 * pi + 1]] - time_vec[zero_crossings[2 * pi]]
            Tt[pi] = time_vec[zero_crossings[2 * (pi + 1)]] - time_vec[zero_crossings[2 * pi + 1]]
    delta_ct = np.mean(Tc - Tt) / np.mean(Tc + Tt)

    return delta_ct

def find_cos(pattern1, pattern2):
    """
    Find similarity between two topographies with cosine angle

    :param numpy.array pattern1: first topography
    :param numpy.array pattern2: second topography
    :return: (float) : value of similarity

    """
    return np.dot(pattern1,pattern2)/(np.linalg.norm(pattern1)*np.linalg.norm(pattern2))

def run_dfa(alpha_env_cumsum, fs, dfa_x, dfa_overlap=0.5, dfa_smalltime=0.5, dfa_largetime=180, dfa_smaltimefit=2, dfa_largetimefit=25):
    """
    Computes DFA
    Code adapted from Nadine Herzhog

    :param numpy.array alpha_env_cumsum: cumulative sum of alpha envelope at a signle sensor / vertex
    :param float fs: sampling frequency
    :param numpy.ndarray dfa_x: x-axis for dfa
    :param float dfa_overlap: overlap between windows, default = 0.5
    :param float dfa_smalltime: smallest time window (in seconds) to be computed in DFA, default = 0.5
    :param float dfa_largetime: largest time window (in seconds) to be computed in DFA, default = 180
    :param float dfa_smaltimefit: smallest time window (in seconds) to be included in DFA fit, default = 2
    :param float dfa_largetimefit: smallest time window (in seconds) to be included in DFA fit, default = 25
    :return: (float) : value of similarity

    """
    from scipy.signal import detrend
    dfa_y = np.zeros((dfa_x.shape[0],))
    for idf in range(dfa_x.shape[0]):
        D = []
        for nn in np.arange(0, alpha_env_cumsum.shape[0] - dfa_x[idf], dfa_x[idf] * (1 - dfa_overlap)):
            D.append(np.mean(detrend(alpha_env_cumsum[int(nn):int(nn + dfa_x[idf])]) ** 2) ** .5)
        dfa_y[idf] = np.mean(D)
    dfa_smalltime_logsample = np.min(np.where(dfa_x >= dfa_smalltime * fs))
    dfa_largetime_logsample = np.max(np.where(dfa_x <= dfa_largetime * fs))
    dfa_smalltimefit_logsample = np.min(np.where(dfa_x >= dfa_smaltimefit * fs))
    dfa_largetimefit_logsample = np.max(np.where(dfa_x <= dfa_largetimefit * fs))
    X = [np.ones((int(dfa_largetimefit_logsample - dfa_smalltimefit_logsample)), ),
         np.log10(dfa_x[int(dfa_smalltimefit_logsample):int(dfa_largetimefit_logsample)])]
    Y = np.log10(dfa_y[int(dfa_smalltimefit_logsample):int(dfa_largetimefit_logsample)])

    res = np.linalg.lstsq(np.vstack(X).T, Y, rcond=None)
    dfa_exp = res[0][1]

    return dfa_exp

def create_modulation(peaktime, flank1_width, flank2_width, t_vec, direction='down'):
    """
    Creates a time series in a form of uneven gaussian that represent modulation of a signal

    :param float peaktime: the time of gaussian peak
    :param float flank1_width: the width of the left flanck of a gaussian
    :param float flank2_width: the width of the right flanck of a gaussian
    :param numpy.ndarray t_vec: time vector
    :param str direction: defines upward or downward facing gaussian,
                            could be 'down' or 'up', default = 'down'
    :return:
    ampl_mod (numpy.ndarray) - modulation vector, 1D
    """
    n_sample = len(t_vec)
    peak_time_smp = np.argmin(np.abs(t_vec - peaktime))
    widths = [flank1_width, flank2_width]
    if direction == 'down':
        gauss1 = (0.1 + np.ones((n_sample,)) -
                  np.exp(-(t_vec - peaktime) ** 2 / (2 * widths[0] ** 2)))
        gauss2 = (0.1 + np.ones((n_sample,)) -
                  np.exp(-(t_vec - peaktime) ** 2 / (2 * widths[1] ** 2)))
    elif direction == 'up':
        gauss1 = np.exp(-(t_vec - peaktime) ** 2 / (2 * widths[0] ** 2))
        gauss2 = np.exp(-(t_vec - peaktime) ** 2 / (2 * widths[1] ** 2))
    ampl_mod = np.hstack((gauss1[:peak_time_smp], gauss2[peak_time_smp:]))
    ampl_mod = ampl_mod / np.max(ampl_mod)

    return ampl_mod