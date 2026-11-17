"""
Functions for input and output, and some statistics.
"""
import os.path as op
import json
import pickle
import numpy as np



def save_json_from_numpy(filename, folder, var):
    """
    Save numpy array as json file

    :param str filename: the name of the saved file
    :param str folder: the name of the folder to save
    :param var: variable to save
    """

    with open(op.join(folder, filename), "w") as f:
        json.dump(var.tolist(), f)


def load_json_to_numpy(filename, folder):
    """
    Load json file and convert to a numpy array

    :param str filename: the name of the saved file
    :param str folder: the name of the folder to save
    :return: var - variable
    """

    with open(op.join(folder, filename), "r") as f:
        saved_data = json.load(f)

    var = np.array(saved_data)
    return var


def save_json(filename, folder, var):
    """
    Save list as json file

    :param str filename: the name of the saved file
    :param str folder: the name of the folder to save
    :param var: variable to save
    """

    with open(op.join(folder, filename), "w") as f:
        json.dump(var, f)


def load_json(filename, folder):
    """
    Load list from json file

    :param str filename: the name of the saved file
    :param str folder: the name of the folder to save
    :return: var - variable
    """

    with open(op.join(folder, filename), "r") as f:
        saved_data = json.load(f)

    var = saved_data
    return var


def save_pickle(filename, folder, var):
    """
    Save array as pickle file

    by Mina Jamshidi Idaji (minajamshidi91@gmail.com)

    :param str filename: the name of the saved file
    :param str folder: the name of the folder to save
    :param var: variable to save
    """

    with open(op.join(folder, filename), "wb") as output_file:
        pickle.dump(var, output_file)


def load_pickle(filename, folder):
    """
    Load array from pickle file

    by Mina Jamshidi Idaji (minajamshidi91@gmail.com)

    :param str filename: the name of the saved file
    :param str folder: the name of the folder to save
    :return: var - variable
    """

    with open(op.join(folder, filename), "rb") as input_file:
        var = pickle.load(input_file)
    return var


def eta_squared(aov):
    """
    Compute effect size based on output of a model

    :param aov: model (anova, lsq, ets.)
    :return: aov - model
    """

    aov['eta_sq'] = 'NaN'
    aov['eta_sq'] = aov[:-1]['sum_sq'] / sum(aov['sum_sq'])
    return aov


def list_from_many(ids, dir_read, file_ext, type_read='json'):
    """
    Load several files containing participants data and convert into array

    :param numpy.ndarray ids: ids of participants for whom loading is needed
    :param str dir_read: directory with files
    :param str file_ext: the appendix of the file, for instance, for subj000_erp, _erp is an appendix
    :param str type_read: either 'json' or 'pickle' or 'numpy, type of file the derivatives are stored in
    :returns:
        output (numpy.ndarray) - data from all participants in ids
        not_found (list) - list of subject ids for which data were not found
    """
    output = []
    not_found = []
    for subj in ids:
        try:
            if type_read == 'json':
                output.append(load_json_to_numpy(subj + file_ext, dir_read))
            elif type_read == 'pickle':
                output.append(load_pickle(subj + file_ext, dir_read))
            elif type_read == 'numpy':
                output.append(np.load(os.path.join(dir_read, subj + file_ext)))
            else:
                print('please specify correct type')
        except FileNotFoundError:
            print(subj + ' is not found.')
            not_found.append(subj)

    return output, not_found


def scaler_transform(data, scaler='standard'):
    """
    Scaler data according to chosen scaler

    :param numpy.ndarray data: data to apply scaler to, should be samples x features (dimensions - 2D)
    :param str scaler: either 'standard' or 'minmax', type of scaler, for 'minmax' scaler range is set to [-1,1]
    :returns: data_scale (numpy.ndarray, 2D) - data scaler-transformed
    """

    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    # if data is one dimensional vector (1 feature), add a dimension
    if len(data.shape) == 1:
        reshape_flag = 1
        data = data.reshape((-1, 1))
    else:
        reshape_flag = 0

    if scaler == 'standard':
        scaler = StandardScaler()
        data_scale = scaler.fit_transform(data)
        if reshape_flag:
            data_scale = data_scale.reshape((-1))
    elif scaler == 'minmax':
        scaler = MinMaxScaler(feature_range=(-1, 1))
        data_scale = scaler.fit_transform(data)
        if reshape_flag:
            data_scale = data_scale.reshape((-1))
    else:
        raise ValueError('Scaler can be \'standard\' or \'minmax\'')

    return data_scale


def scale_to_zero_one(data):
    """
    Scales data in [0,1] range

    :param numpy.ndarray data: data to apply scaler to, should be samples x 1 (dimensions - 1D)
    :returns: data_scale (numpy.ndarray, 1D) - data transformed
    """
    data_scale = (data - np.min(data)) / (np.max(data) - np.min(data))
    return data_scale


def lrslope_permtest(x, y, iternum=1000):
    """
    Computes the slope of regression between two vectors and determines its significance with permutation test

    :param numpy.ndarray x: variable on x-axis
    :param numpy.ndarray y: variable on y-axis
    :param int iternum: number of iteration in permutation test
    :returns: list - intercept, slope, p-value
    """

    from scipy.stats import ttest_1samp

    M_l = np.vstack((np.ones((len(x),)), x)).T  # from 1 because 0 is inf
    M_r = y
    c, _, _, _ = np.linalg.lstsq(M_l, M_r, rcond=None)
    c_rnd = []
    for iter in range(iternum):
        idx_rnd = np.random.permutation(len(x))
        diff_pk_rnd = np.array(x)[idx_rnd]
        M_l = np.vstack((np.ones((len(diff_pk_rnd),)), diff_pk_rnd)).T  # from 1 because 0 is inf
        M_r = y
        c_tmp, _, _, _ = np.linalg.lstsq(M_l, M_r, rcond=None)
        c_rnd.append(c_tmp[1])

    pval = ttest_1samp(c_rnd, c[1])[1]

    return c[0], c[1], pval


def graph_builder(data, mask, adjacency_array):
    # data and mask should be column vector
    G = {}
    for ch,ch_data in enumerate(data):
        if mask[ch]:
            ch_neighbours_idx = np.where(adjacency_array[ch, :] != 0)[0]
            if ch in ch_neighbours_idx:
                ch_neighbours_idx = np.delete(ch_neighbours_idx, np.where(ch_neighbours_idx == ch)[0][0])
            for neigh_ch in ch_neighbours_idx:
                if mask[neigh_ch]:
                    if ch not in G:
                        G.update({ch:[neigh_ch]})
                    else:
                        G[ch].append(neigh_ch)
    return G

def connected_components(graph, start_v, color, rang):
    from collections import deque

    queue = deque([start_v])
    while queue:
        cur_v = queue.popleft()
        for neigh_v in graph[cur_v]:
            if color[neigh_v] == -1:
                queue.append(neigh_v)
                color[neigh_v] = rang

def find_clusters_in_space(stat_test, stat_th, adjacency_array, cl_stat_def = -np.inf):
    graph = graph_builder(stat_test, stat_th, adjacency_array)

    rang = 1
    n = len(stat_test)
    color = [-1 for i in range(n)]
    for i in range(n):
        if i not in graph:
            color[i] = rang
            rang += 1
        elif color[i] == -1:
            connected_components(graph, i, color, rang)
            rang += 1
    if len(graph)>0:
        clusters = {}
        for i, ic in enumerate(color):
            if i in np.unique(np.hstack(list(graph.values()))):
                if ic in clusters:
                    clusters[ic].append(i)
                else:
                    clusters.update({ic: [i]})

        cluster_statistics = []
        for cluster in clusters.values():
            cluster_statistics.append(np.sum(stat_test[cluster]))
    else:
        clusters = {}
        cluster_statistics = cl_stat_def
    return [clusters, cluster_statistics]

def lm_nopvalue_one(a,b):
    import pandas as pd
    import statsmodels.formula.api as smf
    data_totest = pd.DataFrame()
    data_totest['a'] = pd.Series(a)
    data_totest['b'] = pd.Series(b)
    formula = 'a ~ b'
    lm = smf.ols(formula, data_totest).fit()
    return lm.tvalues[1]
def lrm_nopvalue_one(a,b):
    import pandas as pd
    import statsmodels.api as sm
    data = pd.DataFrame()
    data['a'] = pd.Series(a)
    data['b'] = pd.Series(b)
    lrm = sm.RLM(data.a, data.b, M=sm.robust.norms.LeastSquares()).fit()
    return lrm.tvalues[0]
def lm_nopvalue(a,b):
    import multiprocessing as mp
    pool = mp.Pool(mp.cpu_count())
    tvalues = pool.starmap(lm_nopvalue_one, [(a[:,vox],b[:,vox]) for vox in range(a.shape[1])])
    pool.close()
    return tvalues
def lrm_nopvalue(a,b):
    import multiprocessing as mp
    pool = mp.Pool(mp.cpu_count())
    tvalues = pool.starmap(lrm_nopvalue_one, [(a[:,vox],b[:,vox]) for vox in range(a.shape[1])])
    pool.close()
    return tvalues

def lm_nopvalue_flat(a,b):
    import pandas as pd
    import statsmodels.formula.api as smf
    tvalues = np.zeros((a.shape[1],))
    for ivox in range(a.shape[1]):
        data_totest = pd.DataFrame()
        data_totest['a'] = pd.Series(a[:,ivox])
        data_totest['b'] = pd.Series(b[:,ivox])
        formula = 'a ~ b'
        lm = smf.ols(formula, data_totest).fit()
        tvalues[ivox] = lm.tvalues[1]
    return tvalues
def lrm_nopvalue_flat(a,b):
    import pandas as pd
    import statsmodels.api as sm
    tvalues = np.zeros((a.shape[1],))
    for ivox in range(a.shape[1]):
        data = pd.DataFrame()
        data['a'] = pd.Series(a[:,ivox])
        data['b'] = pd.Series(b[:,ivox])
        lrm = sm.RLM(data.a, data.b, M=sm.robust.norms.HuberT()).fit()
        tvalues[ivox] = lrm.tvalues[0]
    return tvalues

def pearsonr_array(a,b):
    from scipy.stats import pearsonr
    rvalues = np.zeros((a.shape[1],))
    for ivox in range(a.shape[1]):
        rvalues[ivox] = pearsonr(a[:,ivox],b[:,ivox])[0]
    return rvalues

def spearmanr_array(a,b):
    from scipy.stats import spearmanr
    rvalues = np.zeros((a.shape[1],))
    for ivox in range(a.shape[1]):
        rvalues[ivox] = spearmanr(a[:,ivox],b[:,ivox])[0]
    return rvalues


def get_best_distribution(data):
    from scipy import stats
    dist_names = [ 'lognorm', 'norm']
    dist_results = []
    params = {}
    for dist_name in dist_names:
        dist = getattr(stats, dist_name)
        param = dist.fit(data)

        params[dist_name] = param
        # Applying the Kolmogorov-Smirnov test
        D, p = stats.kstest(data, dist_name, args=param)
        print("p value for "+dist_name+" = "+str(p))
        dist_results.append((dist_name, p))

    # select the best fitted distribution
    best_dist, best_p = (max(dist_results, key=lambda item: item[1]))
    # store the name of the best fit and its p value

    print("Best fitting distribution: "+str(best_dist))
    print("Best p value: "+ str(best_p))
    print("Parameters for the best fit: "+ str(params[best_dist]))

    return best_dist, best_p, params[best_dist]


def get_cluster_perm_stat(clusters_perm, cluster_type='pos'):
    """
    Computes summed statistics over clusters
    :param list clusters_perm: statistics for each run of permutations
    :param str cluster_type: the direction of correlation, may be 'pos' or 'neg', default = 'pos'
    :return:
    numpy.ndarray maximum (minimum) of summed stats for each run
    """
    cluster_perm_stat = []
    if cluster_type == 'pos':
        for cluster_tmp in clusters_perm:
            cluster_stat = cluster_tmp[1]
            if ~np.isinf(cluster_stat).any():
                cluster_perm_stat.append(np.max(np.hstack((cluster_stat))))
            else:
                cluster_perm_stat.append(-np.inf)
    elif cluster_type == 'neg':
        for cluster_tmp in clusters_perm:
            cluster_stat = cluster_tmp[1]
            if ~np.isinf(cluster_stat).any():
                cluster_perm_stat.append(np.min(np.hstack((cluster_stat))))
            else:
                cluster_perm_stat.append(np.inf)

    return np.hstack((cluster_perm_stat))


def get_cluster_pvalue(clusters, cluster_perm_stat, n_perms, cluster_type='pos'):
    """
    Return p-value for each cluster based on permutation distribution
    :param list clusters: clusters with original statistics
    :param numpy.ndarray cluster_perm_stat: clusters with surrogate statistics
    :param int n_perms: number of permutations
    :param cluster_type: the direction of correlation, may be 'pos' or 'neg', default = 'pos'
    :return:
    (list) - p-values for each cluster
    """
    if cluster_type == 'pos':
        return np.array([np.sum(cluster_perm_stat > clusters[1][i]) / n_perms
                         for i in range(len(clusters[1]))])
    elif cluster_type == 'neg':
        return np.array([np.sum(cluster_perm_stat < clusters[1][i]) / n_perms
                         for i in range(len(clusters[1]))])
    else:
        raise ValueError('The direction of correlation could be "pos" or "neg"')


def loc_labels(data, src, subjects_dir, subject='fsaverage',atlas='DK'):
    """
    To localise the activity within parcels
    :param numpy.ndarray data: data to localise, should be the length of voxels in src,
                                                    should contain ones and zeros only
    :param mne.SourceSpaces src: source space with preferred spacing
    :param str subjects_dir: directory with fsaverage subject
    :param str subject: name of the subject in the subjects_dir, default='fsaverage'
    :param str atlas: atlas to take labels from,
                        either 'DK','Schaefer', 'Yeo', or 'Brodmann', defaul='DK
    :return:
    list lables_return: localized labels
    """
    import mne
    from tools_external import label_idx_whole_brain

    if atlas == 'DK':
        parcellation = dict(name='aparc', abb='DK')
        labels = mne.read_labels_from_annot(subject,
                                            subjects_dir=subjects_dir, parc=parcellation['name'])
        labels = labels[:-1]
    elif atlas == 'Schaefer':
        parcellation = dict(name='Schaefer2018_400Parcels_7Networks_order', abb='Schaefer400')
        labels = mne.read_labels_from_annot(subject,
                                            subjects_dir=subjects_dir, parc=parcellation['name'])
        labels = labels[:-2]
    elif atlas == 'jba':
        try:
            parcellation = dict(name='JulichBrain_3.1', abb='jba')
            labels = mne.read_labels_from_annot(subject,
                                                subjects_dir=subjects_dir, parc=parcellation['name'])
        except:
            parcellation = dict(name='JBA_native', abb='jba')
            labels = mne.read_labels_from_annot(subject,
                                                subjects_dir=subjects_dir, parc=parcellation['name'])
    elif atlas == 'Yeo':
        names = {1: 'Visual', 2: 'Somatomotor', 3: 'Dorsal Attention',
                 4: 'Salience / Ventral Attention',
                 5: 'Limbic', 6: 'Control', 7: 'Default'}
        parcellation = dict(name='Yeo2011_7Networks_N1000', abb='yeo7')
        labels = mne.read_labels_from_annot(subject,
                                            subjects_dir=subjects_dir, parc=parcellation['name'])
        labels = labels[:-2]
    elif atlas == 'Brodmann':
        parcellation = dict(name='PALS_B12_Brodmann', abb='brodmann')
        labels = mne.read_labels_from_annot(subject,
                                            subjects_dir=subjects_dir, parc=parcellation['name'])
        labels = labels[5:87]
    labels_return = []
    for label in labels:
        idx_tmp = label_idx_whole_brain(src, label)[0]
        if np.sum(data[idx_tmp]) > 0:
            if atlas != 'Yeo':
                labels_return.append(label.name)
            else:
                label_name = label.name.split('_')[1].replace(str(label.name.split('_')[1][0]),
                                                        names[int(label.name.split('_')[1][0])])
                labels_return.append(label_name)
    return labels_return


def residualize(dep_var, covariates):
    import statsmodels.api as sm
    import pandas as pd
    # Create DataFrame from dependent variable and covariates
    df = pd.DataFrame({"dep_var": np.asarray(dep_var, dtype=float)})
    # Add covariates dynamically
    for i, cov in enumerate(covariates):
        df[f"covariate_{i}"] = np.asarray(cov, dtype=float)
    # Define dependent and independent variables
    y = df["dep_var"]
    X = df.drop(columns=["dep_var"])
    # Add intercept
    X = sm.add_constant(X)
    # Fit regression model
    model = sm.OLS(y, X).fit()
    return (model.resid).to_numpy()