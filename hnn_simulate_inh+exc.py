"""
One-parameter-at-a-time sensitivity analysis of the HNN-Core Jones 2009 model,
excitatory pulse to inhibitory neurons and proximal drive halt.

Each parameter is varied independently across a population of
synthetic subjects, while all other parameters remain at their baseline values.

Parameter sweeps:
    - Burst timing variability (proximal, distal, and proximal basket-cell drives).
    - AMPA synaptic weights and delays for proximal and distal drives.
    - AMPA weights targeting basket cells and pyramidal cells.
    - Connectivity strengths from L5 basket cells to L5 pyramidal cells and
      from L2 basket cells to L5 pyramidal cells.

Most parameters are varied linearly between -50% and +50% of their baseline
values. The proximal AMPA weight parameter, whose baseline values are zero,
is instead varied over an absolute range of 5e-6 to 50e-6.

Output:
    Each parameter has its own output directory containing:
        - subj_<N>.npy: Processed dipole signals for each subject, with
          dimensions (n_trials, n_samples), assuming equal trial lengths.
        - params_list.npy: Parameter configurations used for the sweep.

Dependencies:
    - hnn_core
"""
import os
import hnn_core
import numpy as np
from hnn_core import simulate_dipole, jones_2009_model
from hnn_core.viz import plot_dipole, plot_psd
import multiprocessing as mp

from tools_general import load_json


# --------------------------------------------------------------------------
# base parameters
# --------------------------------------------------------------------------

def base_params():
    return {
        'burst_std_prox1': 20,
        'burst_std_dist1': 20,
        'burst_std_prox3': 6,
        'burst_std_prox4': 20,

        'weights_ampa_p': {'L2_pyramidal': 5.4e-5, 'L5_pyramidal': 5.4e-5, 'L2_basket': 0., 'L5_basket': 0.},
        'syn_delays_p': {'L2_pyramidal': 0.1, 'L5_pyramidal': 1., 'L2_basket': 0.1, 'L5_basket': 1.},
        'weights_ampa_p_ex': {'L2_pyramidal': 0., 'L5_pyramidal': 0., 'L2_basket': 0., 'L5_basket': 0.},
        'weights_ampa_p_inh': {'L2_pyramidal': 0., 'L5_pyramidal': 0., 'L2_basket': 1e-3, 'L5_basket': 1e-3},
        'weights_ampa_d': {'L2_pyramidal': 5.4e-5, 'L5_pyramidal': 5.4e-5},
        'syn_delays_d': {'L2_pyramidal': 5., 'L5_pyramidal': 5.},

        # connectivity multipliers, varied independently (1.0 = unchanged)
        'conn_L5basket_L5pyramidal': 1.0,
        'conn_L2basket_L5pyramidal': 1.0,
    }


TUNABLE_PARAMS = [
    'burst_std_prox1', 'burst_std_dist1', 'burst_std_prox3', 'burst_std_prox4',
    'weights_ampa_p', 'syn_delays_p', 'weights_ampa_p_ex', 'weights_ampa_p_inh',
    'weights_ampa_d', 'syn_delays_d',
    'conn_L5basket_L5pyramidal', 'conn_L2basket_L5pyramidal',
]


def scale_value(value, fraction):
    """Scale a scalar or a dict of scalars by (1 + fraction)."""
    if isinstance(value, dict):
        return {k: v * (1 + fraction) for k, v in value.items()}
    return value * (1 + fraction)


def build_subject_params_list(param_name, n_subjects, fraction_range=(-0.5, 0.5)):
    """One params dict per subject: `param_name` varies linearly across
    `fraction_range` (default -50%..+50%), everything else stays at
    baseline.

    `weights_ampa_p_ex` is a special case: since its baseline is all zeros,
    a percentage change would always stay zero. It's swept with absolute
    values instead (np.linspace(5, 50, n_subjects) * 1e-6, ignoring `fraction_range`.
    """
    if param_name == 'weights_ampa_p_ex':
        return _build_weights_ampa_p_ex_sweep(n_subjects)

    fractions = np.linspace(fraction_range[0], fraction_range[1], n_subjects)
    params_list = []
    for fraction in fractions:
        params = base_params()
        params[param_name] = scale_value(params[param_name], fraction)
        params_list.append(params)
    return params_list


def _build_weights_ampa_p_ex_sweep(n_subjects):
    weights_subj = np.linspace(5, 50, n_subjects) * 1e-6
    params_list = []
    for w in weights_subj:
        params = base_params()
        params['weights_ampa_p_ex'] = {
            'L2_pyramidal': w, 'L5_pyramidal': w, 'L2_basket': 0., 'L5_basket': 0.,
        }
        params_list.append(params)
    return params_list


# --------------------------------------------------------------------------
# connectivity: the two types varied separately
# --------------------------------------------------------------------------

def apply_connectivity(net, params):
    connectivity = net.connectivity
    net.clear_connectivity()
    for conn in connectivity:
        weight = conn['nc_dict']['A_weight']
        if conn['src_type'] == 'L5_basket' and conn['target_type'] == 'L5_pyramidal':
            weight = weight * params['conn_L5basket_L5pyramidal']
        elif conn['src_type'] == 'L2_basket' and conn['target_type'] == 'L5_pyramidal':
            weight = weight * params['conn_L2basket_L5pyramidal']
        net.add_connection(conn['src_type'], conn['target_type'], conn['loc'], conn['receptor'],
                           weight, conn['nc_dict']['A_delay'], conn['nc_dict']['lamtha'])


# --------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------

def save_subj(i_subj, event_seed, offset, params, output_dir,
              n_trials=50, tstop=1210., scale_factor=3000, smooth_window=20,
              trim_samples=400, downsample_factor=10):
    net = jones_2009_model()
    apply_connectivity(net, params)

    net.add_bursty_drive(
        'alpha_prox1', tstart=50., tstop=500., burst_rate=10, burst_std=params['burst_std_prox1'],
        numspikes=2, spike_isi=10, n_drive_cells=10, location='proximal',
        weights_ampa=params['weights_ampa_p'], synaptic_delays=params['syn_delays_p'],
        event_seed=event_seed, probability=1.)

    net.add_bursty_drive(
        'alpha_dist1', tstart=100., burst_rate=10, burst_std=params['burst_std_dist1'],
        numspikes=2, spike_isi=10, n_drive_cells=10, location='distal',
        weights_ampa=params['weights_ampa_d'], synaptic_delays=params['syn_delays_d'],
        event_seed=event_seed, probability=1.)

    net.add_bursty_drive(
        'alpha_prox2', tstart=550., tstop=560., burst_rate=500, burst_std=6,
        numspikes=2, spike_isi=2, n_drive_cells=10, location='proximal',
        weights_ampa=params['weights_ampa_p_ex'], synaptic_delays=params['syn_delays_p'],
        event_seed=event_seed, probability=1.)

    net.add_bursty_drive(
        'alpha_prox3', tstart=550., tstop=700., burst_rate=40, burst_std=params['burst_std_prox3'],
        numspikes=2, spike_isi=10, n_drive_cells=10, location='proximal',
        weights_ampa=params['weights_ampa_p_inh'], synaptic_delays=params['syn_delays_p'],
        event_seed=event_seed, probability=1.)

    net.add_bursty_drive(
        'alpha_prox4', tstart=730. + offset, burst_rate=10, burst_std=params['burst_std_prox4'],
        numspikes=2, spike_isi=10, n_drive_cells=10, location='proximal',
        weights_ampa=params['weights_ampa_p'], synaptic_delays=params['syn_delays_p'],
        event_seed=event_seed, probability=1.)

    dpl = simulate_dipole(net, tstop=tstop, n_trials=n_trials)

    signal = []
    for trial_idx in range(n_trials):
        # emulate a larger patch of cortex with a scaling factor
        dpl[trial_idx].scale(scale_factor)
        dpl_smooth = dpl[trial_idx].copy().smooth(smooth_window)
        data = dpl_smooth.data['agg']
        if trim_samples:
            data = data[trim_samples:-trim_samples]
        signal.append(data[::downsample_factor])

    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, f'subj_{i_subj + 1}.npy'), np.array(signal))
    print(i_subj)


# --------------------------------------------------------------------------
# run every tunable parameter, one at a time
# --------------------------------------------------------------------------

if __name__ == '__main__':
    DIRS = load_json('dirs_files.json', os.getcwd())
    hnn_dir = DIRS['hnn_dir']
    n_subjects = 40
    output_root = hnn_dir+'sensitivity_inh+exc/'

    event_seeds = np.random.randint(1, 5000, n_subjects)
    offsets = np.random.randint(-120, 0, n_subjects).astype(float) * 0  # disabled

    for param_name in TUNABLE_PARAMS:
        params_list = build_subject_params_list(param_name, n_subjects)
        out_dir = os.path.join(output_root, param_name)


        with mp.Pool(40) as pool:
            pool.starmap(
                save_subj,
                [(i, event_seeds[i], offsets[i], params_list[i], out_dir) for i in range(n_subjects)],
            )

        np.save(os.path.join(out_dir, 'params_list.npy'), params_list, allow_pickle=True)