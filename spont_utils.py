import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as patheffects
from tqdm.auto import tqdm
from scipy.signal import find_peaks
from scipy.signal import welch
from scipy.integrate import trapezoid
import pandas as pd
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MultipleLocator
import pickle
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.stats import wilcoxon, friedmanchisquare
from modules.general_utils import load_dict
from modules.response_utils import get_recording_spikes


# -------------------------------------------------------------
#     DIRECTORY HANDLING
# -------------------------------------------------------------


def make_dir(new_dir):
    """Create a directory if it does not exist"""
    if not os.path.isdir(new_dir):
        os.mkdir(new_dir)
        print("\tDirectory created: ", new_dir)
    else:
        print("\tDirectory already exists: ", new_dir)

# 

def select_spont_recordings(experiment, substring="SpontActivity"):
    n_recs = len(experiment.recording_names)
    all_rec_names = experiment.get_recording_names(range(n_recs))
    spont_indices = [i for i, name in enumerate(all_rec_names) if substring in name]
    if not spont_indices:
        raise ValueError(f"No '{substring}' recordings found in: {all_rec_names}")
    return experiment.get_recording_names(spont_indices)


def select_non_spont_recordings(experiment, substring="SpontActivity"):
    n_recs = len(experiment.recording_names)
    all_rec_names = experiment.get_recording_names(range(n_recs))
    non_spont_indices = [i for i, name in enumerate(all_rec_names) if substring not in name]
    if not non_spont_indices:
        raise ValueError(f"No non-'{substring}' recordings found in: {all_rec_names}")
    return experiment.get_recording_names(non_spont_indices)


# Saving pickles

def save_pkl(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

# ------------------------------------
# RECORDING TIME WINDOWS & EPOCH LABELS
# ------------------------------------

_SPONT_DURATION_S_BY_SUBSTRING = {
    "8min": 480.0,
    "5min": 300.0,
    "2min": 120.0,
}

def get_recording_time_window(experiment, rec_name, use_hardcoded_spont_durations=True):
    """
    Generic (t_start_s, t_end_s) for any recording (spont or stim).

    Recordings where name has "8min"/"5min"/"2min" keep existing hardcoded nominal durations (480.0/300.0/120.0 s) when use_hardcoded_spont_durations=True (the default).  

    For any other rec_name, falls back to the trigger file to get duration.
    """
    if use_hardcoded_spont_durations:
        for substr, t_end_s in _SPONT_DURATION_S_BY_SUBSTRING.items():
            if substr in rec_name:
                return 0.0, t_end_s

    triggers_fp = os.path.join(experiment.trigger_folder, f"{rec_name}_triggers.pkl")
    triggers_data = load_dict(triggers_fp)
    t_end_s = triggers_data["duration"] / experiment.trigger_frequency
    return 0.0, t_end_s


def make_spont_epoch_labels(recordings):
    """'prestim' for first recording, 'dark_{i}' (i starting at 1, incremented only over non-prestim recs) for every subsequent one."""
    epoch_labels = {}
    i = 1
    for rec_name in recordings:
        if "8min" in rec_name or "5min" in rec_name:
            epoch_labels[rec_name] = "prestim"
        else:
            epoch_labels[rec_name] = f"dark_{i}"
            i += 1
    return epoch_labels


def make_generic_epoch_labels(recordings):
    """Generic label = second '_'-joined token of rec_name (the stimulus type, dropping the leading recording-number prefix), e.g. 'Stimulus1'. When the same stimulus type recurs across the given ordered `recordings` list (e.g. multiple Stimulus1 recordings), appends ' 1', ' 2', ... in order so labels stay unique without hardcoding per-experiment titles. Used for the 'stimulation regime' column so labels don't hardcode any stim type name."""
    base_labels = {rec_name: rec_name.split("_")[1] for rec_name in recordings}
    counts = {}
    for base in base_labels.values():
        counts[base] = counts.get(base, 0) + 1

    seen = {}
    labels = {}
    for rec_name in recordings:
        base = base_labels[rec_name]
        if counts[base] > 1:
            seen[base] = seen.get(base, 0) + 1
            labels[rec_name] = f"{base} {seen[base]}"
        else:
            labels[rec_name] = base
    return labels

# ------------------------------------
# FIRING RATE
# ------------------------------------

# firing rate over time for one cell
def _compute_fr_trace(
        spike_times,        # one cells spike times (s)
        t_start_s,          # time window to analyze
        t_end_s,
        bin_size_s=0.5,     # width of bins (s)
        smooth_window_s = 5.0, # how wide the smoothing is
):
    # Clean and restrict spike times
    spike_times = np.asarray(spike_times, dtype =float) # converts spike times to array of floats
    spike_times = spike_times[(spike_times >= t_start_s) & (spike_times <= t_end_s)] # keeps spike times only within the window i want
    duration = t_end_s - t_start_s
    if duration <= 0:   # checks
        raise ValueError("t_end_s must be greater than t_start_s.")
    if bin_size_s <= 0:
        raise ValueError("bin_size_s must be > 0.")
    
    # Bin spikes into counts 
    bin_edges = np.arange(t_start_s, t_end_s + bin_size_s, bin_size_s)  # boundaries of the time bins
    spike_counts, _ = np.histogram(spike_times, bins=bin_edges)         # how many spikes fall into each bin
    fr = spike_counts / bin_size_s    # spike counts div bin width (firing rte Hz (spikes/s) for each bin )
    t = bin_edges[:-1]  # time axis (one time per bin)
    # So, t[i] is bin start time, and fr[i] is fr in that bin

    if smooth_window_s is not None and smooth_window_s >0:
        smooth_bins = max(1, int(round(smooth_window_s / bin_size_s)))
    else:
        smooth_bins = None
    
    if smooth_bins is not None and smooth_bins > 1:
        kernel = np.ones(smooth_bins) / smooth_bins
        # Pad w trace's own mean so moving average doesn't dip at recording edges.
        pad_left = (smooth_bins - 1) // 2
        pad_right = smooth_bins // 2
        fr_padded = np.pad(fr, (pad_left, pad_right), mode='constant', constant_values=fr.mean())
        fr_plot = np.convolve(fr_padded, kernel, mode='valid')
    else:
        fr_plot = fr

        kernel = np.ones(int(round(smooth_window_s / bin_size_s))) / int(round(smooth_window_s / bin_size_s))

    fr_mean_hz = spike_times.size / duration
    fr_std_hz = fr.std(ddof=1) if fr.size > 1 else np.nan

    return {
        "spike_times": spike_times,
        "t": t,
        "fr": fr,
        "fr_plot": fr_plot,
        "fr_mean_Hz": fr_mean_hz,
        "fr_std_Hz": fr_std_hz,
        "bin_size_s": bin_size_s,
        "smooth_window_s": smooth_window_s,
    }

def compute_fr_all_cells(
        spikes_by_cell,
        selected_cids,
        t_start_s,
        t_end_s,
        bin_size_s=0.5,
        smooth_window_s=5.0,
):
    fr_results = {}

    for cid in selected_cids:
        fr_results[cid] = _compute_fr_trace(
            spikes_by_cell[cid],
            t_start_s=t_start_s,
            t_end_s=t_end_s,
            bin_size_s=bin_size_s,
            smooth_window_s=smooth_window_s
        )
    return fr_results


def _recording_time_offsets(recordings, t_start_s_dict, t_end_s_dict):
    """Cumulative start offset for each recording when concatenated in order, plus total concatenated duration."""
    time_offsets = {}
    cumulative = 0.0
    for rec_name in recordings:
        time_offsets[rec_name] = cumulative
        cumulative += t_end_s_dict[rec_name] - t_start_s_dict[rec_name]
    return time_offsets, cumulative


def _gather_fr_concat_series(fr_results_by_rec, cid, recordings, t_start_s_dict, t_end_s_dict,
                              bin_size_s=0.025, trend_window_s=30.0):
    """Pure data prep for one cid's concatenated FR trace across `recordings`."""
    time_offsets, total_duration = _recording_time_offsets(recordings, t_start_s_dict, t_end_s_dict)

    trend_bins = max(1, int(round(trend_window_s / bin_size_s)))

    t_concat     = []
    fr_concat    = []
    trend_concat = []
    spikes_concat = []

    for rec_name in recordings:
        if cid not in fr_results_by_rec[rec_name]:
            continue
        offset  = time_offsets[rec_name]
        t_start = t_start_s_dict[rec_name]
        fr_plot = fr_results_by_rec[rec_name][cid]["fr_plot"]
        t_concat.append(fr_results_by_rec[rec_name][cid]["t"] - t_start + offset)
        fr_concat.append(fr_plot)
        # smooth per-recording, before concatenation, so the moving-average window never mixes bins across a recording boundary (which produced a fictitious drift in the trend right at the border between recordings).
        # Pad w trace's own mean (not mode='same''s implicit zero-padding) so the trend doesn't dip toward 0 at each recording's own edges.
        kernel = np.ones(trend_bins) / trend_bins
        pad_left = (trend_bins - 1) // 2
        pad_right = trend_bins // 2
        fr_padded = np.pad(fr_plot, (pad_left, pad_right), mode='constant', constant_values=fr_plot.mean())
        trend_concat.append(np.convolve(fr_padded, kernel, mode='valid'))
        spk = fr_results_by_rec[rec_name][cid]["spike_times"]
        if len(spk) > 0:
            spikes_concat.append(spk - t_start + offset)

    if not t_concat:
        return None

    t_all      = np.concatenate(t_concat)
    fr_all     = np.concatenate(fr_concat)
    fr_trend   = np.concatenate(trend_concat)
    spikes_all = np.concatenate(spikes_concat) if spikes_concat else np.array([])

    y_max      = max(fr_all.max() * 1.1, 1.0)

    return {
        "t_all": t_all, "fr_all": fr_all, "spikes_all": spikes_all, "fr_trend": fr_trend,
        "y_max": y_max, "time_offsets": time_offsets, "total_duration": total_duration,
    }


def plot_fr_concat_ax(ax_raster, ax_fr, series, recordings, t_start_s_dict, t_end_s_dict,
                       epoch_labels, trend_window_s=30.0, title=None, label_rotation=30,
                       title_pad=None):
    """Draw a concatenated raster+FR-trace panel into the given axes."""
    if series is None:
        ax_fr.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax_fr.transAxes)
        ax_raster.set_yticks([])
        ax_fr.set_yticks([])
        if title:
            ax_raster.set_title(title, fontsize=14, pad=title_pad)
        return False

    t_all, fr_all, spikes_all = series["t_all"], series["fr_all"], series["spikes_all"]
    fr_trend, y_max = series["fr_trend"], series["y_max"]
    time_offsets, total_duration = series["time_offsets"], series["total_duration"]

    ax_raster.vlines(spikes_all, 0, 0.8, color='k', linewidth=0.4)
    ax_raster.set_ylim(0, 1)
    ax_raster.set_yticks([])
    ax_raster.tick_params(axis='x', labelbottom=False)
    ax_raster.set_xlim(0, total_duration)
    ax_raster.spines[["top", "right", "left"]].set_visible(False)
    if title:
        ax_raster.set_title(title, fontsize=14, pad=title_pad, weight="bold")

    ax_fr.plot(t_all, fr_all, color='k', lw=0.8, alpha=0.5, label='FR')
    ax_fr.plot(t_all, fr_trend, color='crimson', lw=1.8, alpha=0.85,
               label=f'{trend_window_s:.0f}s trend')
    ax_fr.legend(fontsize=11, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0))
    ax_fr.set_xlim(0, total_duration)
    ax_fr.set_ylim(0, y_max)
    ax_fr.set_xlabel("Time (s)", fontsize=12)
    ax_fr.set_ylabel("FR (Hz)", fontsize=12)
    ax_fr.spines[["top", "right"]].set_visible(False)

    for rec_name in recordings:
        offset   = time_offsets[rec_name]
        duration = t_end_s_dict[rec_name] - t_start_s_dict[rec_name]
        label    = epoch_labels[rec_name]
        for ax in (ax_raster, ax_fr):
            ax.axvline(offset, color='steelblue', lw=1.0, alpha=0.7, zorder=2)
        ax_raster.text(offset + duration / 2, 0.85, label,
                       ha='center', va='bottom', fontsize=12, color='steelblue', rotation=label_rotation)
    for ax in (ax_raster, ax_fr):
        ax.axvline(total_duration, color='steelblue', lw=1.0, alpha=0.7, zorder=2)

    return True


def plot_fr_concat(
        fr_results_by_rec,      # dict: rec_name -> {cid: {"t", "fr_plot", "spike_times"}}
        cids_by_rec,            # dict: rec_name -> list of cids present in that recording
        recordings,             # ordered list of recording names
        t_start_s_dict,         # dict: rec_name -> t_start_s
        t_end_s_dict,           # dict: rec_name -> t_end_s
        epoch_labels,           # dict: rec_name -> label string
        fr_concat_folder,       # output directory
        exp_id="",              # experiment id for figure title
        bin_size_s=0.025,       # FR bin size (must match how fr_results were computed)
        trend_window_s=30.0,    # moving-average window for trend overlay
        verbose=True):

    all_cids = sorted(set(cid for rec in recordings for cid in cids_by_rec[rec]))

    for cid in tqdm(all_cids, desc="Plotting concatenated FR/raster plots"):
        series = _gather_fr_concat_series(fr_results_by_rec, cid, recordings, t_start_s_dict,
                                           t_end_s_dict, bin_size_s=bin_size_s,
                                           trend_window_s=trend_window_s)
        if series is None:
            continue

        fig = plt.figure(figsize=(16, 7), constrained_layout=True)
        gs  = gridspec.GridSpec(2, 1, height_ratios=[0.15, 1], hspace=0.05, figure=fig)
        ax_raster = fig.add_subplot(gs[0])
        ax_fr     = fig.add_subplot(gs[1], sharex=ax_raster)

        plot_fr_concat_ax(ax_raster, ax_fr, series, recordings, t_start_s_dict, t_end_s_dict,
                           epoch_labels, trend_window_s=trend_window_s,
                           title=f"Firing rate — {exp_id} — Cell {cid}")

        fig.savefig(os.path.join(fr_concat_folder, f"Cell_{cid}.jpg"),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)

    if verbose:
        print(f"Saved {len(all_cids)} FR concat figures to {fr_concat_folder}.")


def generate_raster_fr_analysis(
        spikes_by_rec, cids_by_rec, recordings, t_start_s_dict, t_end_s_dict, epoch_labels,
        out_base, exp_id="",
        bin_size_s=0.025, smooth_window_s=2.0, trend_window_s=30.0,
        global_raster_sort_method='fr'):
    """Per-cell raster + FR trace, concatenated across all `recordings` on a shared time axis (one figure per cell), plus the population-level global raster plots (per-recording and all-epochs-concatenated)."""
    fr_results_by_rec = {}
    for rec_name in tqdm(recordings, desc="Computing FR for raster/FR"):
        fr_results_by_rec[rec_name] = compute_fr_all_cells(
            spikes_by_rec[rec_name], cids_by_rec[rec_name],
            t_start_s=t_start_s_dict[rec_name], t_end_s=t_end_s_dict[rec_name],
            bin_size_s=bin_size_s, smooth_window_s=smooth_window_s,
        )

    raster_fr_folder = make_subfolder(out_base, "firing_rate")
    plot_fr_concat(
        fr_results_by_rec=fr_results_by_rec, cids_by_rec=cids_by_rec, recordings=recordings,
        t_start_s_dict=t_start_s_dict, t_end_s_dict=t_end_s_dict, epoch_labels=epoch_labels,
        fr_concat_folder=raster_fr_folder, exp_id=exp_id, bin_size_s=bin_size_s,
        trend_window_s=trend_window_s,
    )

    globalraster_fig_folder = make_subfolder(out_base, "global_rasters")
    plot_global_raster(
        spikes_by_rec=spikes_by_rec, cids_by_rec=cids_by_rec, recordings=recordings,
        t_start_s_dict=t_start_s_dict, t_end_s_dict=t_end_s_dict, epoch_labels=epoch_labels,
        globalraster_fig_folder=globalraster_fig_folder, exp_id=exp_id,
        sort_method=global_raster_sort_method,
    )
    all_cids = sorted(set(cid for rec in recordings for cid in cids_by_rec[rec]))
    plot_global_raster_concat(
        spikes_by_rec=spikes_by_rec, all_cids=all_cids, recordings=recordings,
        t_start_s_dict=t_start_s_dict, t_end_s_dict=t_end_s_dict, epoch_labels=epoch_labels,
        globalraster_fig_folder=globalraster_fig_folder, exp_id=exp_id,
        sort_method=global_raster_sort_method,
    )
    return fr_results_by_rec


def plot_global_raster(
        spikes_by_rec,          # dict: rec_name -> {cid: spike_times array}
        cids_by_rec,            # dict: rec_name -> list of cids
        recordings,             # ordered list of recording names
        t_start_s_dict,         # dict: rec_name -> t_start_s
        t_end_s_dict,           # dict: rec_name -> t_end_s
        epoch_labels,           # dict: rec_name -> label string
        globalraster_fig_folder,# output directory
        exp_id="",
        sort_method='fr'):      # 'fr', 'corr', 'fr_then_corr', or 'none'

    for rec_name in tqdm(recordings, desc="Plotting global rasters per recording"):
        rec_duration = t_end_s_dict[rec_name] - t_start_s_dict[rec_name]
        epoch        = epoch_labels[rec_name]
        cids_raster  = cids_by_rec[rec_name]

        if sort_method == 'fr_then_corr':
            sorted_cids = sort_cells_fr_then_corr(spikes_by_rec[rec_name], cids_raster,
                                                   t_start_s_dict[rec_name], t_end_s_dict[rec_name],
                                                   bin_size_s=0.1, n_fr_bins=5)
        elif sort_method == 'fr':
            sorted_cids = sort_cells_fr(spikes_by_rec[rec_name], cids_raster,
                                         t_start_s_dict[rec_name], t_end_s_dict[rec_name])
        elif sort_method == 'corr':
            sorted_cids = sort_cells_corr(spikes_by_rec[rec_name], cids_raster,
                                           t_start_s_dict[rec_name], t_end_s_dict[rec_name],
                                           bin_size_s=0.1)
        else:
            sorted_cids = cids_raster

        cid_to_row     = {cid: i for i, cid in enumerate(sorted_cids)}
        n_cells_raster = len(sorted_cids)

        fig, ax = plt.subplots(figsize=(20, max(6, n_cells_raster * 0.12)))

        for cid, spike_times in spikes_by_rec[rec_name].items():
            if len(spike_times) == 0:
                continue
            row = cid_to_row[cid]
            ax.vlines(spike_times, row - 0.5, row + 0.5, lw=0.3, color='k', rasterized=True)

        ax.set_yticks([])
        ax.set_xlabel("Time (s)", fontsize=9)
        ax.set_ylabel("Cells", fontsize=9)
        ax.set_xlim(0, rec_duration)
        ax.set_ylim(-0.5, n_cells_raster - 0.5)
        ax.margins(x=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        fig.suptitle(f"Raster plot - {exp_id} \n{epoch}", fontsize=12, y=1.005)
        plt.tight_layout()

        fig.savefig(os.path.join(globalraster_fig_folder, f"global_raster_{epoch}.jpg"),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)

def plot_global_raster_concat(
        spikes_by_rec,          # dict: rec_name -> {cid: spike_times array}
        all_cids,               # sorted list of all cell IDs across recordings
        recordings,             # ordered list of recording names
        t_start_s_dict,         # dict: rec_name -> t_start_s
        t_end_s_dict,           # dict: rec_name -> t_end_s
        epoch_labels,           # dict: rec_name -> label string
        globalraster_fig_folder,# output directory
        exp_id="",
        sort_method='fr',       # 'fr', 'corr', 'fr_then_corr', or 'none'
        prestim_label='prestim'):# epoch label used as reference for 'fr' sort

    time_offsets = {}
    cumulative   = 0.0
    for rec_name in recordings:
        time_offsets[rec_name] = cumulative
        cumulative += t_end_s_dict[rec_name] - t_start_s_dict[rec_name]
    total_duration = cumulative

    # pool spikes with time offsets applied
    pooled_spikes = {}
    for rec_name in recordings:
        offset = time_offsets[rec_name]
        for cid, spk in spikes_by_rec[rec_name].items():
            pooled_spikes.setdefault(cid, [])
            if len(spk) > 0:
                pooled_spikes[cid].append(spk + offset)
    pooled_spikes = {cid: (np.concatenate(pooled_spikes[cid]) if cid in pooled_spikes and pooled_spikes[cid]
                           else np.array([])) for cid in all_cids}

    if sort_method == 'corr':
        sorted_cids = sort_cells_corr(pooled_spikes, all_cids,
                                      t_start_s=0.0, t_end_s=total_duration, bin_size_s=0.1)
    elif sort_method == 'fr':
        prestim_rec = next(r for r, lbl in epoch_labels.items() if lbl == prestim_label)
        sorted_cids = sort_cells_fr(spikes_by_rec[prestim_rec], all_cids,
                                    t_start_s=t_start_s_dict[prestim_rec],
                                    t_end_s=t_end_s_dict[prestim_rec])
    elif sort_method == 'fr_then_corr':
        sorted_cids = sort_cells_fr_then_corr(pooled_spikes, all_cids,
                                               t_start_s=0.0, t_end_s=total_duration,
                                               bin_size_s=0.1, n_fr_bins=5)
    else:
        sorted_cids = all_cids

    cid_to_row_sorted = {cid: i for i, cid in enumerate(sorted_cids)}
    n_cells_sorted    = len(sorted_cids)

    fig, ax = plt.subplots(figsize=(40, max(6, n_cells_sorted * 0.15)))

    for rec_name in recordings:
        offset = time_offsets[rec_name]
        for cid, spike_times in spikes_by_rec[rec_name].items():
            if len(spike_times) == 0:
                continue
            row = cid_to_row_sorted[cid]
            ax.vlines(spike_times + offset, row - 0.5, row + 0.5, lw=0.3, color='k', rasterized=True)

    for rec_name in recordings:
        offset   = time_offsets[rec_name]
        duration = t_end_s_dict[rec_name] - t_start_s_dict[rec_name]
        label    = epoch_labels[rec_name]
        ax.axvline(offset, color='red', lw=1.2, alpha=0.7, zorder=2)
        ax.text(offset + duration / 2, n_cells_sorted + 0.8, label,
                ha='center', va='bottom', fontsize=8, rotation=30)
    ax.axvline(total_duration, color='red', lw=1.2, alpha=0.7, zorder=2)

    ax.set_yticks([])
    ax.set_xlabel("Time (s)", fontsize=11)
    ax.set_ylabel("Cells", fontsize=11)
    ax.set_xlim(0, total_duration)
    ax.set_ylim(-0.5, n_cells_sorted - 0.5)
    ax.margins(x=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle(f"Raster plot - {exp_id}", fontsize=14, y=1.005)
    plt.tight_layout()

    fig.savefig(os.path.join(globalraster_fig_folder, "global_raster.jpg"),
                dpi=150, bbox_inches='tight')
    plt.close(fig)


def sort_cells_corr(spikes_by_cell, 
                    selected_cids, 
                    t_start_s, 
                    t_end_s, 
                    bin_size_s=0.1):

    bins= np.arange(t_start_s, t_end_s + bin_size_s, bin_size_s)
    # build matrix
    fr_matrix = np.zeros((len(selected_cids),len(bins)-1))
    for i, cid in enumerate(selected_cids):
        spk = spikes_by_cell.get(cid, np.array([]))
        if len(spk) > 0:
            fr_matrix[i], _ = np.histogram(spk, bins=bins)

    # pearson correlation matrix
    # cells w 0 variance get NaN
    with np.errstate(invalid='ignore'):
        corr_matrix = np.corrcoef(fr_matrix)
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
    
    # convert to distance matrix, cluster and get leaf order 
    dist_matrix = 1.0 - corr_matrix
    np.fill_diagonal(dist_matrix, 0.0)
    condensed = squareform(dist_matrix, checks=False)
    linkage_matrix = linkage(condensed, method='average')
    order = leaves_list(linkage_matrix)
    
    return [selected_cids[i] for i in order]

def sort_cells_fr(spikes_by_cell, 
                    selected_cids, 
                    t_start_s, 
                    t_end_s):
    
    durations = t_end_s - t_start_s
    mean_fr = {cid: len(spikes_by_cell.get(cid,[])) / durations for cid in selected_cids}
    return sorted(selected_cids, key=lambda cid: mean_fr[cid], reverse=True)

def sort_cells_fr_then_corr(spikes_by_cell, selected_cids, t_start_s, t_end_s, 
                             bin_size_s=0.1, n_fr_bins=5):
    duration = t_end_s - t_start_s
    mean_fr = {cid: len(spikes_by_cell.get(cid, np.array([]))) / duration 
               for cid in selected_cids}
    
    # Split into FR quantile groups
    sorted_by_fr = sorted(selected_cids, key=lambda c: mean_fr[c], reverse=True)
    group_size = max(1, len(sorted_by_fr) // n_fr_bins)
    groups = [sorted_by_fr[i:i+group_size] for i in range(0, len(sorted_by_fr), group_size)]
    
    # Within each group, sort by correlation
    final_order = []
    for group in groups:
        if len(group) < 3:
            final_order.extend(group)
        else:
            final_order.extend(sort_cells_corr(spikes_by_cell, group, t_start_s, t_end_s, bin_size_s))
    
    return final_order

# ------------------------------------
# POWER SPECTRAL DENSITY
# ------------------------------------

def compute_psd(spike_times,
                t_start_s,
                t_end_s,
                psd_bin_size_ms=5.0, # incr for finer binning/better frequency resolution
                nperseg=2048):
    spike_times = np.asarray(spike_times)

    recording_duration_s = t_end_s - t_start_s
    if recording_duration_s <= 0:
        return np.array([]), np.array([])

    psd_bin_size_s = psd_bin_size_ms / 1000.0
    if psd_bin_size_s <= 0:
        raise ValueError("psd_bin_size_ms must be > 0.")

    psd_n_bins = int(np.floor(recording_duration_s / psd_bin_size_s))
    if psd_n_bins < 2:
        return np.array([]), np.array([])

    psd_bin_edges = np.linspace(t_start_s, 
        t_start_s + psd_n_bins * psd_bin_size_s, 
        psd_n_bins + 1, 
        endpoint=True
        )
    fs_psd = 1.0 / psd_bin_size_s

    mask = (spike_times >= t_start_s) & (spike_times <= t_end_s)
    counts, _ = np.histogram(spike_times[mask], bins=psd_bin_edges)

    if counts.size < 2:
        return np.array([]), np.array([])
    
    seg = min(nperseg, counts.size)
    noverlap = seg//2

    f, Pxx = welch(counts,
        fs=fs_psd,                  # sampling frequency (hz)
        nperseg = seg,              # segment length
        noverlap = noverlap,        # 50% overlap
        detrend='constant',         # remove mean from each segment
        scaling = 'density'         # units
        )
    return f, Pxx


def _smooth_psd_curve(y, n_bins):
    """Light moving-average along PSD's freq axis, edge-padded so boundaries don't dip. Purely post-hoc visual smoothing on finished curve ,, doesn't touch Welch nperseg."""
    y = np.asarray(y)
    if n_bins is None or n_bins <= 1 or y.size < 2:
        return y
    kernel = np.ones(n_bins) / n_bins
    pad_left = (n_bins - 1) // 2
    pad_right = n_bins // 2
    y_padded = np.pad(y, (pad_left, pad_right), mode='edge')
    return np.convolve(y_padded, kernel, mode='valid')


def compute_psd_all_cells(spikes_by_cell,
                          selected_cids,
                          t_start_s,
                          t_end_s,
                          psd_bin_size_ms=5.0,
                          nperseg=2048
                          ):
    psd_results = {}

    for cid in selected_cids:
        f, Pxx = compute_psd(spikes_by_cell[cid],
                             t_start_s = t_start_s,
                             t_end_s = t_end_s,
                             psd_bin_size_ms = psd_bin_size_ms,
                             nperseg = nperseg)
        psd_results[cid] = {"freqs_Hz": f,
                            "Pxx": Pxx}
    return psd_results


def compute_psd_concat_all_cells(spikes_by_rec, recordings, t_start_s_dict, t_end_s_dict, selected_cids,
                                  psd_bin_size_ms=5.0, nperseg=2048):
    """Concatenates each cell's spikes across multiple recordings onto one virtual timeline, then computes one Welch PSD per cell on pooled series.

    Returns {cid: {"freqs_Hz", "Pxx"}}, Pxx unnormalized (raw Welch output, same as compute_psd_all_cells).
    """
    time_offsets = {}
    cursor = 0.0
    for rec_name in recordings:
        time_offsets[rec_name] = cursor
        cursor += t_end_s_dict[rec_name] - t_start_s_dict[rec_name]
    total_duration = cursor

    psd_results = {}
    for cid in selected_cids:
        spikes_concat = []
        for rec_name in recordings:
            spk = np.asarray(spikes_by_rec[rec_name].get(cid, []), dtype=float)
            if spk.size:
                spikes_concat.append(spk - t_start_s_dict[rec_name] + time_offsets[rec_name])
        spikes_all = np.concatenate(spikes_concat) if spikes_concat else np.array([])
        f, Pxx = compute_psd(spikes_all, 0.0, total_duration,
                              psd_bin_size_ms=psd_bin_size_ms, nperseg=nperseg)
        psd_results[cid] = {"freqs_Hz": f, "Pxx": Pxx}
    return psd_results


def plot_psd(psd_results,
             selected_cids,
             rec_name,
             psd_fig_folder,
             max_freq_to_show=50.0,
             y_max=None,
             verbose = True):
    n_cells = len(selected_cids)
    if n_cells == 0:
        if verbose:
            print("No cells to plot.")
        return
    
    if y_max is None:
        for cid in selected_cids:
            f=psd_results[cid]["freqs_Hz"]
            Pxx = psd_results[cid]["Pxx"]
            if f.size == 0 or Pxx.size == 0:
                continue
            mask_plot = f <= max_freq_to_show
            cell_max = Pxx[mask_plot].max()
            if y_max is None or cell_max > y_max:
                y_max = cell_max
        y_max = y_max * 1.05    # small room so peak isnt clipped


    for cid in selected_cids:
        f = psd_results[cid]["freqs_Hz"]
        Pxx = psd_results[cid]["Pxx"]

        fig, ax = plt.subplots(figsize=(5, 3))

        if f.size == 0 or Pxx.size == 0:
            ax.text(0.5, 
                    0.5, 
                    "Insufficient data for PSD", 
                    ha='center', 
                    va='center', 
                    transform=ax.transAxes
                    )
        else:
            mask_plot = f <= max_freq_to_show
            ax.plot(f[mask_plot], Pxx[mask_plot], color='k', linewidth=0.8)

            # if y_max is not None: 
            ax.set_ylim(0, y_max)
            ax.set_xlim(0, max_freq_to_show)
            ax.set_xticks(np.arange(0, max_freq_to_show + 1, 5))
            
            ax.set_ylabel(r"PSD / mean FR (Hz$^{-1}$)", fontsize=8)
            ax.set_xlabel("Frequency (Hz)", fontsize=8)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.axvspan(8,12,color='#FFA500', alpha=0.25, label='8-12Hz')
            ax.axvspan(3.5,4.5,color="#add7b1", alpha=0.3, label='3.5-4.5Hz')
            ax.legend(fontsize=7, frameon=False)


        ax.set_title(f"Cell {cid} - {rec_name}", fontsize=8, fontweight='bold')

        plt.tight_layout()
        fig.savefig(os.path.join(psd_fig_folder, f"Cell_{cid}.jpg"), dpi=150, bbox_inches='tight')
        plt.close(fig)


def extract_fundamentalfreq(freqs_Hz, 
                            Pxx,
                            fmin = None,
                            fmax = None,
                            k_se = None):
    # freqs_Hz = np.asarray(freqs_Hz)
    # Pxx = np.asarray(Pxx)

    #restricting to analysis band
    mask = (freqs_Hz >= fmin) & (freqs_Hz <=fmax)
    if not np.any(mask):
        return np.nan, np.nan, False #if nothing, then no freq, Pxx or boolean
    
    f_band = freqs_Hz[mask]
    P_band = Pxx[mask]

    # baseline mean & stderr in band
    mean_band = P_band.mean()
    if P_band.size > 1:
        std_band = P_band.std(ddof=1) if P_band.size >1 else 0.0
        se_band = std_band / np.sqrt(P_band.size)
    else: se_band = 0.0

    # peak in band 
    idx_peak = np.argmax(P_band)
    f_peak = f_band[idx_peak]
    P_peak = P_band[idx_peak]

    #significance test (using the definition from Winkelman et al. (2019), pg 13)
    if se_band >0:
        threshold = mean_band + k_se * se_band
    else: 
        return np.nan, np.nan, False

    is_osc = bool(P_peak >= threshold)

    if not is_osc:
        return np.nan, np.nan, False
    
    return float(f_peak), float(P_peak), True

    
# Oscillation index from psd 
def compute_psd_oi(psd_results,
                   selected_cids,
                   freq_min = 8.0,
                   freq_max = 12.0,
                   fmin_ref = 0.0,
                   fmax_ref = 50.0,
                   verbose=False):
    oi_psd_per_cell = {}

    for cid in selected_cids:
        f_cell = psd_results[cid]["freqs_Hz"]
        Pxx_cell = psd_results[cid]["Pxx"]

        if f_cell.size == 0 or Pxx_cell.size == 0:
            oi_psd_per_cell[cid] = np.nan
            continue

        mask_band = (f_cell >= freq_min)  & (f_cell <= freq_max)
        mask_ref  = (f_cell >= fmin_ref) & (f_cell <= fmax_ref)

        if mask_band.sum() < 2 or mask_ref.sum() <2:
            oi_psd_per_cell[cid] = np.nan
            continue

        power_band = trapezoid(Pxx_cell[mask_band], f_cell[mask_band])
        power_ref  = trapezoid(Pxx_cell[mask_ref],  f_cell[mask_ref])

        oi_psd_per_cell[cid] = power_band / power_ref if power_ref > 0 else np.nan #standardized

        if verbose:
            print(f"Computed OI values for {len(selected_cids)} cells.")

    return oi_psd_per_cell


def plot_population_psd(psd_results, selected_cids, epoch, psd_pop_folder,
                         max_freq_hz=20.0, y_max=0.0012,
                         band1=(0.5, 20.0), band2=(3.0, 5.5),
                         show_cell_lines=False, cell_alpha=0.15, dpi=150):
    """Population PSD for one recording: all cells as thin translucent lines (optional), mean as thick black.
    Saves to psd_pop_folder/psd_pop_{epoch}.jpg."""
    ref_cid = selected_cids[0]
    freqs = psd_results[ref_cid]["freqs_Hz"]
    mask = freqs <= max_freq_hz
    freqs_pl = freqs[mask]

    psds = np.array([psd_results[cid]["Pxx"][mask] for cid in selected_cids
                     if cid in psd_results])          # (n_cells, n_freqs)
    if psds.shape[0] == 0:
        print(f"No PSD data for {epoch}, skipping population plot.")
        return

    mean_psd = psds.mean(axis=0)
    n_cells = psds.shape[0]

    fig, ax = plt.subplots(figsize=(5, 3.5))

    if show_cell_lines:
        for psd in psds:
            ax.plot(freqs_pl, psd, lw=0.6, alpha=cell_alpha, color="steelblue")

    ax.plot(freqs_pl, mean_psd, lw=1.2, color="k", zorder=5, label=f"mean  (n={n_cells})")

    ax.axvspan(*band1, color="#FFA500", alpha=0.12, zorder=0, label=f"{band1[0]:.0f}-{band1[1]:.0f} Hz")
    ax.axvspan(*band2, color="#add7b1", alpha=0.3, zorder=0, label=f"{band2[0]:.0f}-{band2[1]:.1f} Hz")

    ax.set_xlim(0, max_freq_hz)
    ax.set_ylim(0, y_max)
    ax.set_xlabel("Frequency (Hz)", fontsize=9)
    ax.set_ylabel("PSD", fontsize=9)
    ax.set_title(f"Population PSD - {epoch}", fontsize=9, pad=4, fontweight='bold')
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    for i, lbl in enumerate(ax.get_yticklabels()):
        if i % 2:
            lbl.set_visible(False)

    fig.tight_layout()
    out_fp = os.path.join(psd_pop_folder, f"psd_pop_{epoch}.jpg")
    fig.savefig(out_fp, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_population_psd_heatmap(psd_results_by_rec, cids_by_rec, recordings, epoch_labels,
                                 out_path, max_freq_hz=20.0, cmap="magma", dpi=600):
    """Heatmap of pop (across-cell mean, mean-FR-normalized) PSD, one row per rec.
    x = frequency (Hz), y = recordings (in `recordings` order), color = PSD, linear scale (shared across rows) so rel't changes in PSD amplitude across recordings = visible.
    Saves to out_path & returns fig."""
    freqs_ref = None
    for rec_name in recordings:
        for cid in cids_by_rec.get(rec_name, []):
            f_cand = psd_results_by_rec.get(rec_name, {}).get(cid, {}).get("freqs_Hz", np.array([]))
            if f_cand.size > 0:
                freqs_ref = f_cand
                break
        if freqs_ref is not None:
            break
    if freqs_ref is None:
        print("No PSD data available for heatmap.")
        return None

    keep = freqs_ref <= max_freq_hz
    freqs_plot = freqs_ref[keep]

    rows, row_labels = [], []
    for rec_name in recordings:
        psd_results = psd_results_by_rec.get(rec_name, {})
        psds = [psd_results[cid]["Pxx"][keep] for cid in cids_by_rec.get(rec_name, [])
                if cid in psd_results and psd_results[cid]["Pxx"].size == freqs_ref.size]
        rows.append(np.mean(psds, axis=0) if psds else np.full(freqs_plot.size, np.nan))
        row_labels.append(epoch_labels.get(rec_name, rec_name).replace("_", " "))

    heat = np.array(rows)  # (n_recordings, n_freqs)

    # Factor out common power of ten so colourbar itself stays in plain decimal
    finite_vals = heat[np.isfinite(heat)]
    max_abs = np.nanmax(np.abs(finite_vals)) if finite_vals.size else 0.0
    exponent = int(np.floor(np.log10(max_abs))) if max_abs > 0 else 0
    heat_scaled = heat / (10.0 ** exponent)

    fig, ax = plt.subplots(figsize=(6, max(2.8, 0.35 * len(recordings))))
    extent = [freqs_plot[0], freqs_plot[-1], len(recordings) - 0.5, -0.5]
    im = ax.imshow(heat_scaled, aspect="auto", origin="upper", extent=extent, cmap=cmap, interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(rf"PSD / mean FR (Hz$^{{-1}}$, $\times10^{{{exponent}}}$)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    ax.set_yticks(np.arange(len(recordings)))
    ax.set_yticklabels(row_labels, fontsize=8)
    ax.set_xticks(np.arange(0, max_freq_hz + 1, 5))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.set_xlabel("Frequency (Hz)", fontsize=9)
    ax.set_ylabel("Recording", fontsize=9)
    ax.set_title("Population PSD across spontaneous recordings", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    return fig


# ------------------------------------
# TIME RESOLVED PSD
# ------------------------------------

def compute_timeresolved_psd(spike_times,
    t_start_s,
    t_end_s,
    psd_bin_size_ms = 5.0,
    window_s = 20.0,
    step_s = 5.0,
    nperseg = 1024,
    max_freq_hz = None,
    min_spikes= 20
    ):
    
    # Compute a spectrogram-like time-resolved PSD from spike times.
    spike_times = np.asarray(spike_times, dtype=float)

    duration_s = t_end_s - t_start_s
    if duration_s <=0:
        return {
            "freqs_Hz": np.array([]),
            "times_s": np.array([]),
            "Sxx": np.empty((0, 0)),
            "bin_edges_s": np.array([]),
            "count_trace": np.array([]),
            "count_fs_Hz": np.nan,
            "window_s": window_s,
            "step_s": step_s,
            "psd_bin_size_ms": psd_bin_size_ms,
            "n_spikes": n_spikes,
            "status": "invalid_time_window",
        }
    
    psd_bin_size_s = psd_bin_size_ms / 1000.0
    if psd_bin_size_s <= 0:
        raise ValueError("psd_bin_size_ms must be > 0.")

    mask = (spike_times >= t_start_s) & (spike_times <= t_end_s)
    spike_times_win = spike_times[mask]
    n_spikes = spike_times_win.size

    if n_spikes < min_spikes:
        return {
            "freqs_Hz": np.array([]),
            "times_s": np.array([]),
            "Sxx": np.empty((0, 0)),
            "bin_edges_s": np.array([]),
            "count_trace": np.array([]),
            "count_fs_Hz": np.nan,
            "window_s": window_s,
            "step_s": step_s,
            "psd_bin_size_ms": psd_bin_size_ms,
            "n_spikes": n_spikes,
            "status": "too_few_spikes",
        }

    n_bins = int(np.floor(duration_s / psd_bin_size_s))
    if n_bins < 2:
        return {
            "freqs_Hz": np.array([]),
            "times_s": np.array([]),
            "Sxx": np.empty((0, 0)),
            "bin_edges_s": np.array([]),
            "count_trace": np.array([]),
            "count_fs_Hz": np.nan,
            "window_s": window_s,
            "step_s": step_s,
            "psd_bin_size_ms": psd_bin_size_ms,
            "n_spikes": n_spikes,
            "status": "too_few_bins",
        }
    bin_edges_s = np.linspace(
            t_start_s,
            t_start_s + n_bins * psd_bin_size_s,
            n_bins + 1,
            endpoint=True
        )
    fs_counts = 1.0/psd_bin_size_s
    mask = (spike_times >= t_start_s) & (spike_times <= t_end_s)
    count_trace, _ = np.histogram(spike_times[mask], bins=bin_edges_s)

    window_bins = int(round(window_s / psd_bin_size_s))
    step_bins = int(round(step_s / psd_bin_size_s))

    if window_bins < 2 or step_bins <1 or count_trace.size < window_bins:
        return{
            "freqs_Hz": np.array([]),
            "times_s": np.array([]),
            "Sxx": np.empty((0, 0)),
            "bin_edges_s": bin_edges_s,
            "count_trace": count_trace,
            "count_fs_Hz": fs_counts,
            "window_s": window_s,
            "step_s": step_s,
            "psd_bin_size_ms": psd_bin_size_ms,
            "n_spikes" : n_spikes,
            "status": "window_too_large_for_data",
        }
    
    spectra = []
    times_s = []
    freqs_ref = None

    start_idxs = np.arange(0, count_trace.size - window_bins + 1, step_bins)

    for start_idx in start_idxs:
        stop_idx = start_idx + window_bins
        segment = count_trace[start_idx:stop_idx]

        seg_nperseg = min(nperseg, segment.size)
        if seg_nperseg <2:
            continue

        noverlap = seg_nperseg // 2
        f, Pxx = welch(
            segment,
            fs=fs_counts,
            nperseg=seg_nperseg,
            noverlap=noverlap,
            detrend="constant",
            scaling="density",
        )

        if max_freq_hz is not None:
            keep = f <= max_freq_hz
            f = f[keep]
            Pxx = Pxx[keep]

        if freqs_ref is None:
            freqs_ref = f
        else:
            if len(f) != len(freqs_ref) or not np.allclose(f, freqs_ref):
                continue

        spectra.append(Pxx)

        center_bin = start_idx + window_bins / 2.0
        center_time_s = t_start_s + center_bin * psd_bin_size_s
        times_s.append(center_time_s)

    if len(spectra) == 0:
        return {
            "freqs_Hz": np.array([]),
            "times_s": np.array([]),
            "Sxx": np.empty((0, 0)),
            "bin_edges_s": bin_edges_s,
            "count_trace": count_trace,
            "count_fs_Hz": fs_counts,
            "window_s": window_s,
            "step_s": step_s,
            "psd_bin_size_ms": psd_bin_size_ms,
            "n_spikes": n_spikes,
            "status": "no_valid_windows",
        }

    Sxx = np.stack(spectra, axis=1)

    return {
        "freqs_Hz": freqs_ref,
        "times_s": np.asarray(times_s),
        "Sxx": Sxx,
        "bin_edges_s": bin_edges_s,
        "count_trace": count_trace,
        "count_fs_Hz": fs_counts,
        "window_s": window_s,
        "step_s": step_s,
        "psd_bin_size_ms": psd_bin_size_ms,
        "n_spikes": n_spikes,
        "status": "ok",
    }

def compute_timeresolved_psd_all_cells(spikes_by_cell,
                                       selected_cids,
                                       t_start_s,
                                       t_end_s,
                                       psd_bin_size_ms = 5.0,
                                       window_s = 20.0,
                                       step_s = 5.0,
                                       nperseg = 1024,
                                       max_freq_hz = None,
                                       min_spikes=20
                                       ):
    tr_psd_results = {}

    for cid in selected_cids:
        tr_psd_results[cid] = compute_timeresolved_psd(
            # spikes_by_cell = spikes_by_cell[cid] if False else spikes_by_cell[cid], 
            spike_times=spikes_by_cell[cid],
            t_start_s = t_start_s,
            t_end_s = t_end_s,
            psd_bin_size_ms = psd_bin_size_ms,
            window_s = window_s,
            step_s = step_s,
            nperseg=nperseg,
            max_freq_hz = max_freq_hz,
            min_spikes=min_spikes,
            )
    return tr_psd_results


def normalize_tr_psd_by_mean_fr(tr_psd_results, spikes_by_cell, selected_cids, t_start_s, t_end_s):
    """Divide each cell's Sxx by its mean firing rate over [t_start_s, t_end_s], in place."""
    duration = t_end_s - t_start_s
    for cid in selected_cids:
        if cid not in tr_psd_results:
            continue
        n_spikes = len(spikes_by_cell[cid])
        mean_fr = n_spikes / duration
        Sxx = tr_psd_results[cid].get("Sxx")
        if mean_fr > 0 and Sxx is not None and Sxx.size > 0:
            tr_psd_results[cid]["Sxx"] = Sxx / mean_fr
    return tr_psd_results


def _get_tr_psd_freqs_ref(tr_psd_results_by_rec, cids_by_rec, recordings):
    """Ref freq axis from first non-empty TR-PSD result across the group. Computed once per group"""
    for rec_name in recordings:
        for cid in cids_by_rec[rec_name]:
            f_cand = tr_psd_results_by_rec[rec_name].get(cid, {}).get("freqs_Hz", np.array([]))
            if f_cand.size > 0:
                return f_cand
    return None


def _gather_tr_psd_concat_data(tr_psd_results_by_rec, recordings, t_start_s_dict, t_end_s_dict,
                                cid, freqs_ref, window_s=20.0, step_s=5.0):
    """Pure data prep for one cid's concatenated TR-PSD spectrogram across `recordings`. Missing/empty per-recording data is filled with NaN so timeline gaps still render. Returns {t_all, Sxx_all, time_offsets, total_duration}."""
    time_offsets, total_duration = _recording_time_offsets(recordings, t_start_s_dict, t_end_s_dict)

    t_segs   = []
    Sxx_segs = []

    for rec_name in recordings:
        offset    = time_offsets[rec_name]
        rec_dur   = t_end_s_dict[rec_name] - t_start_s_dict[rec_name]
        cell_data = tr_psd_results_by_rec[rec_name].get(cid, {})
        Sxx_rec   = cell_data.get("Sxx", np.empty((0, 0)))

        if Sxx_rec.size == 0:
            n_win_est = max(1, int((rec_dur - window_s) / step_s) + 1)
            t_fill    = offset + np.arange(n_win_est) * step_s + window_s / 2.0
            Sxx_fill  = np.full((len(freqs_ref), n_win_est), np.nan)
            t_segs.append(t_fill)
            Sxx_segs.append(Sxx_fill)
        else:
            t_abs = cell_data["times_s"] + offset
            f_rec = cell_data["freqs_Hz"]
            Sxx   = Sxx_rec
            if len(f_rec) != len(freqs_ref) or not np.allclose(f_rec, freqs_ref):
                Sxx = np.array([
                    np.interp(freqs_ref, f_rec, Sxx[:, i])
                    for i in range(Sxx.shape[1])
                ]).T
            t_segs.append(t_abs)
            Sxx_segs.append(Sxx)

    t_all   = np.concatenate(t_segs)
    Sxx_all = np.concatenate(Sxx_segs, axis=1)

    return {"t_all": t_all, "Sxx_all": Sxx_all, "time_offsets": time_offsets,
            "total_duration": total_duration}


def plot_tr_psd_concat_ax(ax, 
    data, freqs_ref, recordings, t_start_s_dict, t_end_s_dict, epoch_labels, max_freq_hz=30.0, log_power=True, cmap="magma",
    title=None):
    """Draw concatenated TR-PSD spectrogram panel into given axis."""
    if data is None or freqs_ref is None:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        if title:
            ax.set_title(title, fontsize=9, weight="bold")
        return False

    t_all, Sxx_all = data["t_all"], data["Sxx_all"]
    total_duration = data["total_duration"]
    time_offsets = data["time_offsets"]

    keep     = freqs_ref <= max_freq_hz
    f_plot   = freqs_ref[keep]
    Sxx_plot = Sxx_all[keep, :]

    if log_power:
        Sxx_plot = np.log10(np.where(np.isnan(Sxx_plot), np.nan, Sxx_plot + 1e-12))

    im = ax.pcolormesh(t_all, f_plot, Sxx_plot, cmap=cmap, shading="auto")
    cbar = ax.figure.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("log10(PSD)" if log_power else "PSD", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    for rec_name in recordings:
        offset = time_offsets[rec_name]
        dur    = t_end_s_dict[rec_name] - t_start_s_dict[rec_name]
        label  = epoch_labels[rec_name]
        ax.axvline(offset, color="white", lw=0.8, alpha=0.8, zorder=3)
        ax.text(offset + dur / 2, max_freq_hz * 0.97, label,
                ha="center", va="top", fontsize=6.5, color="white",
                fontweight="bold", zorder=4, rotation=30)
    ax.axvline(total_duration, color="white", lw=0.8, alpha=0.8, zorder=3)

    ax.set_xlim(0, total_duration)
    ax.set_ylim(f_plot[0], f_plot[-1])
    ax.set_yticks(np.arange(0, max_freq_hz + 1, 5))
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("Frequency (Hz)", fontsize=9)
    if title:
        ax.set_title(title, fontsize=9, weight="bold")
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    return True


def plot_timeresolved_psd_concat(
        tr_psd_results_by_rec,  # dict: rec_name -> {cid: {"times_s", "freqs_Hz", "Sxx"}}
        cids_by_rec,            # dict: rec_name -> list of cids
        recordings,             # ordered list of recording names
        t_start_s_dict,         # dict: rec_name -> t_start_s
        t_end_s_dict,           # dict: rec_name -> t_end_s
        epoch_labels,           # dict: rec_name -> label string
        tr_concat_folder,       # output directory
        exp_id="",
        window_s=20.0,          # TR-PSD window length (must match how results were computed)
        step_s=5.0,             # TR-PSD step (must match how results were computed)
        max_freq_hz=30.0,
        log_power=True,
        cmap="magma",
        verbose=True):

    freqs_ref = _get_tr_psd_freqs_ref(tr_psd_results_by_rec, cids_by_rec, recordings)
    if freqs_ref is None:
        print("No valid TR-PSD data found. Run TR-PSD cell first.")
        return

    all_cids = sorted(set(cid for rec in recordings for cid in cids_by_rec[rec]))

    for cid in all_cids:
        data = _gather_tr_psd_concat_data(tr_psd_results_by_rec, recordings, t_start_s_dict, t_end_s_dict, cid, freqs_ref, window_s=window_s, step_s=step_s)

        fig, ax = plt.subplots(figsize=(7, 3))
        plot_tr_psd_concat_ax(ax, data, freqs_ref, recordings, t_start_s_dict, t_end_s_dict, epoch_labels, max_freq_hz=max_freq_hz, log_power=log_power, cmap=cmap,
                              title=f"Time-resolved PSD — Cell {cid}")

        plt.tight_layout()
        fig.savefig(os.path.join(tr_concat_folder, f"Cell_{cid}.jpg"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    if verbose:
        print(f"Saved {len(all_cids)} TR-PSD concat figures to {tr_concat_folder}.")

#optional


def generate_trpsd_concat_analysis(
        spikes_by_rec, cids_by_rec, recordings, t_start_s_dict, t_end_s_dict, epoch_labels,
        psd_base, exp_id="",
        bin_size_ms=5.0, window_s=20.0, step_s=5.0,
        nperseg=2048, max_freq_hz=30.0, min_firing_rate_hz=0.17):
    """Time-resolved PSD per recording (normalized by mean FR), then one concatenated (all epochs, shared time axis) TR-PSD spectrogram per cell."""
    min_spikes = int(np.ceil(min_firing_rate_hz * window_s))

    tr_psd_results_by_rec = {}
    for rec_name in tqdm(recordings, desc="Computing TR-PSD"):
        t_start_s, t_end_s = t_start_s_dict[rec_name], t_end_s_dict[rec_name]
        spikes_by_cell = spikes_by_rec[rec_name]
        selected_cids = cids_by_rec[rec_name]

        tr_psd_results = compute_timeresolved_psd_all_cells(
            spikes_by_cell, selected_cids, t_start_s=t_start_s, t_end_s=t_end_s,
            psd_bin_size_ms=bin_size_ms, window_s=window_s, step_s=step_s,
            nperseg=nperseg, max_freq_hz=max_freq_hz, min_spikes=min_spikes,
        )
        normalize_tr_psd_by_mean_fr(tr_psd_results, spikes_by_cell, selected_cids, t_start_s, t_end_s)
        tr_psd_results_by_rec[rec_name] = tr_psd_results

    tr_psd_folder = make_subfolder(psd_base, "time_resolved_psd")
    save_pkl(tr_psd_results_by_rec, os.path.join(tr_psd_folder, "tr_psd_results_by_rec.pkl"))

    tr_concat_folder = make_subfolder(psd_base, "time_resolved_psd")
    plot_timeresolved_psd_concat(
        tr_psd_results_by_rec=tr_psd_results_by_rec, cids_by_rec=cids_by_rec, recordings=recordings,
        t_start_s_dict=t_start_s_dict, t_end_s_dict=t_end_s_dict, epoch_labels=epoch_labels,
        tr_concat_folder=tr_concat_folder, exp_id=exp_id, window_s=window_s, step_s=step_s,
        max_freq_hz=max_freq_hz,
    )
    return tr_psd_results_by_rec


# ------------------------------------
# AUTOCORRELATION
# ------------------------------------

def ac_edges(max_lag_ms, ac_bin_size_ms):
    edges = np.arange(-max_lag_ms, max_lag_ms + ac_bin_size_ms, ac_bin_size_ms)
    centers = (edges[:-1] + edges[1:]) / 2.0
    return edges, centers

def autocorr(aligned_spike_times, ac_bin_size_ms = 2.0, max_lag_ms=500.0):
    spike_times_ms = np.sort(np.asarray(aligned_spike_times)*1000.0)
    n_spikes = len(spike_times_ms)

    #bin into histogram
    edges, centers = ac_edges(max_lag_ms, ac_bin_size_ms)
    hist = np.zeros(len(edges) - 1, dtype=np.int64)

    for i in range(n_spikes):
        t = spike_times_ms[i]
        j_min = np.searchsorted(spike_times_ms, t - max_lag_ms, side = 'left')
        j_max = np.searchsorted(spike_times_ms, t + max_lag_ms, side='right')
        diffs = spike_times_ms[j_min:j_max] - t
        diffs = diffs[diffs != 0.0]
        h,_=np.histogram(diffs, bins=edges)
        hist += h

    #normalize
    ac = hist / n_spikes

    return centers, ac

def shuffled_autocorr(aligned_spike_times, chunk_size_ms=1000.0,
                    n_shuffles = 8, # Margolis does several hundred, but that takes a long time to process
                    ac_bin_size_ms = 2.0, max_lag_ms = 500.0,
                    return_all=False):

    spike_times_ms = np.sort(np.asarray(aligned_spike_times)*1000.0)
    T_start, T_end = spike_times_ms[0], spike_times_ms[-1]
    
    edges, centers = ac_edges(max_lag_ms, ac_bin_size_ms)
    n_bins = len(edges) - 1
    shuffled_hists = np.zeros((n_shuffles, n_bins))

    for s in range(n_shuffles):
        chunk_starts = np.arange(T_start, T_end, chunk_size_ms)
        shuffled_offsets = np.random.permutation(chunk_starts)

        shuffled_ms = []
        for orig, shuf in zip(chunk_starts, shuffled_offsets):
            chunk_spikes = spike_times_ms[
                (spike_times_ms >= orig) & 
                (spike_times_ms < orig + chunk_size_ms)]
            shuffled_ms.append(chunk_spikes - orig + shuf)

        if not shuffled_ms:
            continue
        shuffled_ms = np.sort(np.concatenate(shuffled_ms))

        # Cross correlations
        hist = np.zeros(n_bins, dtype=np.int64)
        for t in spike_times_ms:
            j_min = np.searchsorted(shuffled_ms, t-max_lag_ms, side='left')
            j_max = np.searchsorted(shuffled_ms, t + max_lag_ms, side='right')
            diffs=shuffled_ms[j_min:j_max] -t
            diffs = diffs[diffs != 0.0]
            h, _ = np.histogram(diffs, bins=edges)
            hist += h

        shuffled_hists[s] = hist / len(spike_times_ms)

    if return_all:
        return centers, shuffled_hists

    return centers, np.mean(shuffled_hists, axis=0)

def plot_autocorr(all_spikes, 
                  selected_cids, 
                  rec_name, 
                  ac_fig_folder, 
                  ac_bin_size_ms=2.0,
                  max_lag_ms=500.0,
                  y_max=0.20,
                  inset_max_lag_ms=50.0,
                  inset_y_max=0.05, 
                  show_shuffle=True):
    _ = rec_name 
    
    n_cells = len(selected_cids)
    if n_cells == 0:
        print("No cell to plot.")
        return

    for cid in selected_cids:
        fig, ax = plt.subplots(figsize=(5, 3))
        spike_times = np.asarray(all_spikes[cid])

        if spike_times.size < 2:
            ax.text(0.5, 0.5, "Too few spikes", ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f"Cell {cid}", fontsize=8)

        else:
            centers, ac = autocorr(spike_times, ac_bin_size_ms, max_lag_ms)

            ax.plot(centers, ac, color='k', linewidth = 0.8)

            ac_shuf = None

            if show_shuffle:
                _, ac_shuf = shuffled_autocorr(spike_times, ac_bin_size_ms=ac_bin_size_ms, max_lag_ms=max_lag_ms)
                ax.plot(centers, ac_shuf, color='r', linewidth=0.8)

            ax.set_title(f"Cell {cid}", fontsize=9)
            ax.set_xlim(-max_lag_ms, max_lag_ms)
            ax.set_ylim(0, y_max)
            ax.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20])
            ax.set_yticklabels(["0.00", "", "0.10", "", "0.20"])
            ax.set_xlabel("Interval (ms)") #lag
            ax.set_ylabel("Auto-correlation strength")
            ax.tick_params(axis='both', direction='in', length=2)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

            # INSET --> to show refractory period
            ax_inset = ax.inset_axes ((0.77, 0.56, 0.22, 0.30))
                # Position: [left, bottom, width, height] in axes coordinates
            ax_inset.plot(centers, ac, color='k', linewidth=0.8)
            if show_shuffle and ac_shuf is not None:
                ax_inset.plot(centers, ac_shuf, color='r', linewidth=0.8)

            ax_inset.set_xlim(-inset_max_lag_ms, inset_max_lag_ms)
            ax_inset.set_ylim(0, inset_y_max)
            ax_inset.tick_params(labelsize=6, direction='in', length=2)
            ax_inset.set_xticks([-40, -20, 0, 20, 40])
            ax_inset.set_yticks([0,0.1])
            ax_inset.spines['top'].set_visible(False)
            ax_inset.spines['right'].set_visible(False)

        plt.tight_layout()
        save_path = os.path.join(ac_fig_folder, f"Cell_{cid}.png")
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)


def generate_autocorrelation_analysis(
        spikes_by_rec, cids_by_rec, recordings, epoch_labels, out_base,
        ac_bin_size_ms=2.0, max_lag_ms=750.0, y_max=0.20,
        inset_max_lag_ms=50.0, inset_y_max=0.05, show_shuffle=True):
    """Per-recording autocorrelograms, one figure per cell."""
    ac_base = make_subfolder(out_base, "autocorrelograms")
    for rec_name in tqdm(recordings, desc="Generating autocorrelograms"):
        epoch = epoch_labels[rec_name]
        ac_fig_folder = make_subfolder(ac_base, epoch)
        plot_autocorr(
            spikes_by_rec[rec_name], cids_by_rec[rec_name], rec_name=epoch,
            ac_fig_folder=ac_fig_folder, ac_bin_size_ms=ac_bin_size_ms, max_lag_ms=max_lag_ms,
            y_max=y_max, inset_max_lag_ms=inset_max_lag_ms, inset_y_max=inset_y_max,
            show_shuffle=show_shuffle,
        )
    return ac_base

    
# Setup figure output folders
def make_subfolder(base, *parts):
    folder = os.path.join(base, *parts)

    os.makedirs(folder, exist_ok=True)

    return folder


def compute_oscillation_metrics(spike_times,
    ac_bin_size_ms=2.0,
    max_lag_ms=500.0,
    side_peak_min_ms=80.0,
    side_peak_max_ms=400.0,
    prominence=0.005,
    sig_threshold_sd=2.0,
    n_shuffles=8):
    """
    Return:
      - cf_hz           :  characteristic frequency (Hz)
      - ac_strength     :  peak-to-trough amplitude of main peak
      - sig             :  bool, True if the main side peak exceeds the shuffled-autocorrelogram null (mean + sig_threshold_sd * std,
    """
    if len(spike_times) < 20: # skip sparse cells
        return np.nan, np.nan, np.nan

    centers, ac = autocorr(spike_times,
                           ac_bin_size_ms=ac_bin_size_ms,
                           max_lag_ms=max_lag_ms)

    _, ac_shuf_all = shuffled_autocorr(spike_times,
                                       n_shuffles=n_shuffles,
                                       ac_bin_size_ms=ac_bin_size_ms,
                                       max_lag_ms=max_lag_ms,
                                       return_all=True)

    mask_side = (centers >= side_peak_min_ms) & (centers <= side_peak_max_ms)
    centers_pos = centers[mask_side]
    ac_pos = ac[mask_side]
    if ac_pos.size == 0:
        return np.nan, np.nan, np.nan

    peaks_idx, _ = find_peaks(ac_pos, prominence=prominence)
    if peaks_idx.size == 0:
        return np.nan, np.nan, np.nan

    # Highest side peak
    p_idx = peaks_idx[np.argmax(ac_pos[peaks_idx])]
    p_val = ac_pos[p_idx]
    p_lag_ms = centers_pos[p_idx]

    # Characteristic frequency: derived directly from lag of tallest side peak (p_lag_ms, found above)
    cf_hz = 1000.0 / p_lag_ms

    # Correlation strength = peak - trough
    w_mask = (centers_pos >= (p_lag_ms - 2 * ac_bin_size_ms)) & (centers_pos <= (p_lag_ms + 2 * ac_bin_size_ms))
    trough = np.min(ac_pos[w_mask]) if np.any(w_mask) else np.min(ac_pos)
    ac_strength = p_val - trough

    # Shuffle-based significance: is main side peak above chance baseline? 
    shuf_max_vals = ac_shuf_all[:, mask_side].max(axis=1)
    shuf_mean = np.mean(shuf_max_vals)
    shuf_std = np.std(shuf_max_vals)
    sig = bool((p_val - shuf_mean) > sig_threshold_sd * shuf_std)

    return cf_hz, ac_strength, sig

def compute_ac_metrics(all_spikes_epoch,
                              ac_bin_size_ms=2.0,
                              max_lag_ms=500.0,
                              side_peak_min_ms=80.0,
                              side_peak_max_ms=400.0,
                              prominence=0.005,
                              sig_threshold_sd=2.0,
                              n_shuffles=8):
    """
    all_spikes_epoch: dict {cid: spike_times_seconds} restricted to one epoch.
    Returns a dict of per-cell metrics.
    """
    results = {}
    for cid, spikes in all_spikes_epoch.items():
        cf_hz, ac_strength, sig = compute_oscillation_metrics(
            spikes,
            ac_bin_size_ms=ac_bin_size_ms,
            max_lag_ms=max_lag_ms,
            side_peak_min_ms=side_peak_min_ms,
            side_peak_max_ms=side_peak_max_ms,
            prominence=prominence,
            sig_threshold_sd=sig_threshold_sd,
            n_shuffles=n_shuffles,
        )
        results[cid] = {
            "cf_hz": cf_hz,
            "ac_strength": ac_strength,
            "significant": sig,
            # "n_spikes": len(spikes)
        }
    return results


def compute_ac_metrics_all_recordings(spikes_by_rec,
    cids_by_rec,
    epoch_labels,
    ac_bin_size_ms=2.0,
    max_lag_ms=500.0,
    side_peak_min_ms=80.0,
    side_peak_max_ms=400.0,
    prominence=0.005,
    sig_threshold_sd=2.0,
    n_shuffles=8):
    """
    Loops compute_ac_metrics over every recording in epoch_labels.

    spikes_by_rec: dict {rec_name: {cid: spike_times_seconds}}
    cids_by_rec:   dict {rec_name: [cid, ...]}
    epoch_labels:  dict {rec_name: epoch_label_str}

    Returns a long-format DataFrame with columns:
      cell_id, rec_name, epoch_label, cf_hz, ac_strength, significant
    """
    rows = []
    for rec_name, epoch in tqdm(epoch_labels.items(), desc="Building AC metrics table"):
        selected_cids = cids_by_rec[rec_name]
        spikes_by_cell = spikes_by_rec[rec_name]
        epoch_spikes = {cid: spikes_by_cell[cid] for cid in selected_cids}

        ac_results = compute_ac_metrics(
            epoch_spikes,
            ac_bin_size_ms=ac_bin_size_ms,
            max_lag_ms=max_lag_ms,
            side_peak_min_ms=side_peak_min_ms,
            side_peak_max_ms=side_peak_max_ms,
            prominence=prominence,
            sig_threshold_sd=sig_threshold_sd,
            n_shuffles=n_shuffles,
        )

        for cid in selected_cids:
            rows.append({
                "cell_id": cid,
                "rec_name": rec_name,
                "epoch_label": epoch,
                "cf_hz": ac_results[cid]["cf_hz"],
                "ac_strength": ac_results[cid]["ac_strength"],
                "significant": ac_results[cid]["significant"],
            })

    return pd.DataFrame(rows)


def build_doi_psd_df(pre_by_rec, post_by_rec, prestim_rec, poststim_recs, epoch_labels):
    """Long-form ΔOI DataFrame (cell_id, rec_name, epoch_label, OI_pre, OI_post, delta_OI) for every cell in pre_by_rec[prestim_rec], comparing poststim_recs to the prestim_rec. Pass same dict for both when pre and post come from the same source (e.g. dark-recording deltas); pass different dicts when they don't (e.g. oi_psd_by_rec vs oi_psd_by_rec_stim for superimposed-noise deltas)."""
    rows = []
    for cid in pre_by_rec[prestim_rec]:
        oi_pre = pre_by_rec[prestim_rec].get(cid, np.nan)
        rows.append({
            "cell_id": cid, "rec_name": prestim_rec, "epoch_label": "prestim",
            "OI_pre": oi_pre, "OI_post": oi_pre, "delta_OI": 0.0,
        })
        for rec in poststim_recs:
            oi_post = post_by_rec[rec].get(cid, np.nan)
            rows.append({
                "cell_id": cid, "rec_name": rec, "epoch_label": epoch_labels[rec],
                "OI_pre": oi_pre, "OI_post": oi_post, "delta_OI": oi_post - oi_pre,
            })
    return pd.DataFrame(rows)


def plot_paired_metric_across_epochs(df,
    value_col,
    epoch_order,
    cell_col="cell_id",
    baseline_epoch="prestim",
    ylabel=None,
    title_prefix=None,
    save_path=None,
    show_baseline_epoch=True,
    ax=None,
    require_all_epochs=True,
    style="mean_sem", #or "box"
    show_stats=True,
    verbose=True,
    figsize=(5.5,4),
    cell_type_groups=None,
    ylim=None,
    line_color="k",
    show_friedman_text=True,
    show_legend=True):
    """PIVots to (cell x epoch), drops any cell with a NaN in >=1 epoch_order, then plots per-cell paired trajectories across epoch_order with a boxplot/stripplot per epoch. Runs Friedman test across epoch_order, & per-epoch one-sample Wilcoxon test with Holm-Bonferroni correction, & annotates significance stars.

    show_baseline_epoch: baseline_epoch is always used for the Friedman test and the per-epoch Wilcoxon comparisons.

    require_all_epochs: True (default): Cell must have non-NaN values in every epoch in epoch_order to appear anywhere in this plot.
        Set False: let epoch's box/scatter use whichever cells have a non-NaN value in that epoch specifically, and each non-baseline epoch's Wilcoxon test pairs against baseline_epoch using only cells non-NaN in both of those two columns.
        The Friedman test still needs a matched design across every epoch, so it always runs on the complete-case subset

    style: "box" (default) + jittered per-cell scatter per epoch. "mean_sem" draws a single mean +/- SEM errorbar line across epochs.

    show_stats: when False, suppresses the significance stars and Friedman/Wilcoxon annotation text on the plot.

    verbose: when False, suppresses the "NaN cells dropped per epoch" console summary (Friedman/Wilcoxon prints are unaffected).

    figsize: (width, height) for the standalone figure, only used when ax=None.

    cell_type_groups: optional {group_name: {"cell_ids": [...], "color": "#hex"}} (see Setup).

    ylim: optional (bottom, top) to fix the y-axis range, overriding the auto-scaled/sig-star-extended range.

    line_color: color of the mean +/- SEM line (style="mean_sem" only).

    show_friedman_text: when False, omits the Friedman/Wilcoxon subtitle text (significance stars from show_stats are unaffected).

    show_legend: when False, omits the mean +/- SEM / cell-type-group legend.
    """
    pivot_full = df.pivot(index=cell_col, columns="epoch_label", values=value_col)
    n_total = pivot_full.shape[0]

    if verbose:
        print(f"[{value_col}] NaN cells dropped per epoch (of {n_total} total):")
        for ep in epoch_order:
            n_nan_ep = int(pivot_full[ep].isna().sum()) if ep in pivot_full.columns else n_total
            print(f"    {ep}: {n_nan_ep}")

    pivot = pivot_full.reindex(columns=epoch_order).dropna()
    n_dropped = n_total - len(pivot)
    if verbose:
        print(f"  -> {len(pivot)}/{n_total} cells retained (dropped {n_dropped} with NaN in >=1 epoch)\n")

    non_baseline = [ep for ep in epoch_order if ep != baseline_epoch]

    if require_all_epochs and len(pivot) == 0:
        print(f"No cells with complete data across all epochs for {value_col} — skipping stats/plot.")
        return pivot, pd.DataFrame(columns=["epoch", "n", "W", "p_raw", "p_holm"])

    if not require_all_epochs and all(
        (ep not in pivot_full.columns or pivot_full[ep].dropna().empty) for ep in epoch_order
    ):
        print(f"No epoch has any non-NaN data for {value_col} — skipping stats/plot.")
        return pivot, pd.DataFrame(columns=["epoch", "n", "W", "p_raw", "p_holm"])

    if len(epoch_order) >= 3 and len(pivot) > 0:
        friedman_stat, friedman_p = friedmanchisquare(*[pivot[ep].values for ep in epoch_order])
    elif len(epoch_order) < 3:
        friedman_stat, friedman_p = np.nan, np.nan
        print(f"Only {len(epoch_order)} epoch(s) present — skipping Friedman test (needs >=3).\n")
    else:
        friedman_stat, friedman_p = np.nan, np.nan
        print("No cells with complete data across all epochs — skipping Friedman test.\n")

    # Per-epoch data used for the boxplot/scatter/Wilcoxon: the complete-case columns when require_all_epochs, else each epoch's own non-NaN cells.
    if require_all_epochs:
        per_epoch_data = {ep: pivot[ep] for ep in epoch_order}
    else:
        per_epoch_data = {ep: (pivot_full[ep].dropna() if ep in pivot_full.columns else pd.Series(dtype=float))
                           for ep in epoch_order}

    raw_ps, w_stats, ns = [], [], []
    for ep in non_baseline:
        if require_all_epochs:
            diff = pivot[ep].values - pivot[baseline_epoch].values
        else:
            cols = [c for c in (baseline_epoch, ep) if c in pivot_full.columns]
            paired = pivot_full[cols].dropna() if len(cols) == 2 else pd.DataFrame()
            diff = (paired[ep] - paired[baseline_epoch]).values if len(paired) else np.array([])
        if len(diff) >= 1:
            stat, p = wilcoxon(diff, alternative="two-sided")
        else:
            stat, p = np.nan, np.nan
        raw_ps.append(p)
        w_stats.append(stat)
        ns.append(len(diff))
    adj_ps = holm_bonferroni(raw_ps) if raw_ps else np.array([])

    stats_rows = [{"epoch": baseline_epoch, "n": len(pivot), "W": np.nan, "p_raw": np.nan, "p_holm": np.nan}]
    for ep, n, W, p_raw, p_adj in zip(non_baseline, ns, w_stats, raw_ps, adj_ps):
        stats_rows.append({"epoch": ep, "n": n, "W": W, "p_raw": p_raw, "p_holm": p_adj})
    stats_df = pd.DataFrame(stats_rows)

    print(f"Friedman χ²({max(len(epoch_order) - 1, 0)}) = {friedman_stat:.3f}, p = {friedman_p:.4e}")
    print(f"Per-epoch vs {baseline_epoch} (one-sample Wilcoxon on paired diff, Holm-corrected):")
    print(stats_df.round(4).to_string(index=False))

    sig_lookup = {ep: p for ep, p in zip(non_baseline, adj_ps)}

    plot_epoch_order = epoch_order if show_baseline_epoch else non_baseline

    x = np.arange(len(plot_epoch_order))
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=figsize)

    cell_color = {}
    if cell_type_groups:
        for grp in cell_type_groups.values():
            for cid in grp["cell_ids"]:
                cell_color[cid] = grp["color"]

    traj_pivot = pivot if require_all_epochs else pivot_full.reindex(columns=plot_epoch_order).dropna()
    for cid, row in traj_pivot.iterrows():
        color = cell_color.get(cid, "grey")
        grouped = color != "grey"
        ax.plot(x, row[plot_epoch_order].values, color=color,
                 lw=0.8 if grouped else 0.4, alpha=0.12 if grouped else 0.15,
                 zorder=2 if grouped else 1)

    n_legend = f"n={len(pivot)} cells" if require_all_epochs else "n varies by epoch"

    valid_groups = [(name, grp) for name, grp in (cell_type_groups or {}).items()
                     if any(cid in traj_pivot.index for cid in grp["cell_ids"])]

    if style == "mean_sem":
        means = pd.Series({ep: per_epoch_data[ep].mean() for ep in plot_epoch_order})
        sems = pd.Series({ep: per_epoch_data[ep].sem() for ep in plot_epoch_order})
        ax.errorbar(x, means, yerr=sems, fmt="o-", color=line_color, lw=1.5, ms=5, capsize=3,
                    zorder=3, label=f"mean ± SEM")

        if valid_groups:
            dodge = 0.03
            n_grps = len(valid_groups)
            for grp_idx, (grp_name, grp) in enumerate(valid_groups):
                grp_cids = [cid for cid in grp["cell_ids"] if cid in traj_pivot.index]
                grp_means = pd.Series({ep: per_epoch_data[ep].reindex(grp_cids).dropna().mean() for ep in plot_epoch_order})
                grp_sems = pd.Series({ep: per_epoch_data[ep].reindex(grp_cids).dropna().sem() for ep in plot_epoch_order})
                x_grp = x + (grp_idx - n_grps / 2) * dodge
                ax.errorbar(x_grp, grp_means, yerr=grp_sems, fmt="o-", color=grp["color"], lw=1.2, ms=4,
                            capsize=2, zorder=4, label=f"{grp_name} (n={len(grp_cids)})")

        if show_legend:
            ax.legend(fontsize=9, frameon=False)
    else:
        box_data = [per_epoch_data[ep].values for ep in plot_epoch_order]
        bp = ax.boxplot(box_data, positions=x, widths=0.4, showfliers=False,
                         patch_artist=True, zorder=2)
        for patch in bp["boxes"]:
            patch.set_facecolor("white")
            patch.set_edgecolor("k")
            patch.set_alpha(0.7)

        rng = np.random.default_rng(0)
        for i, ep in enumerate(plot_epoch_order):
            vals = per_epoch_data[ep]
            jitter = rng.uniform(-0.08, 0.08, size=len(vals))
            colors = [cell_color.get(cid, "k") for cid in vals.index] if cell_type_groups else "k"
            ax.scatter(x[i] + jitter, vals.values, color=colors, s=10, alpha=0.15, zorder=3)

        ax.plot([], [], " ", label=n_legend)
        for grp_name, grp in valid_groups:
            ax.scatter([], [], color=grp["color"], s=10, label=grp_name)
        if show_legend:
            ax.legend(fontsize=9, frameon=False)

    if show_stats:
        y_all = np.concatenate([per_epoch_data[ep].values for ep in plot_epoch_order]) if plot_epoch_order else np.array([])
        y_offset = float(np.nanmax(y_all) - np.nanmin(y_all)) * 0.06 if y_all.size else 0.1
        y_marker_top = None
        for i, ep in enumerate(plot_epoch_order):
            p_adj = sig_lookup.get(ep, None)
            if p_adj is None or per_epoch_data[ep].empty:
                continue
            elif p_adj < 0.001:
                marker = "***"
            elif p_adj < 0.01:
                marker = "**"
            elif p_adj < 0.05:
                marker = "*"
            else:
                continue
            y_top = np.nanmax(per_epoch_data[ep].values)
            y_marker_top = max(y_marker_top, y_top + y_offset) if y_marker_top is not None else y_top + y_offset
            ax.text(i, y_top + y_offset, marker, ha="center", va="bottom", fontsize=9, color="k")

        if y_marker_top is not None:
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin, max(ymax, y_marker_top + y_offset))

    ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([ep.replace("_", " ") for ep in plot_epoch_order], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel(ylabel or value_col, fontsize=12) # rec names (nice labels)
    ax.set_title(title_prefix or value_col, fontsize=9, fontweight="bold", pad=15)
    if show_stats and show_friedman_text:
        ax.text(0.5, 1.0,
            f"Friedman χ²({max(len(epoch_order) - 1, 0)}) = {friedman_stat:.2f}, p = {friedman_p:.4f}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=10,
        )
    ax.spines[["top", "right"]].set_visible(False)
    if ylim is not None:
        ax.set_ylim(*ylim)

    if standalone:
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=400, bbox_inches="tight")
        plt.show()

    return pivot, stats_df


def plot_ac_metrics_across_epochs(ac_metrics_df,
                                   epoch_order,
                                   baseline_epoch="prestim",
                                   save_folder=None,
                                   experiment_label=""):
    """
    ac_metrics_df: long-format DataFrame, w columns cell_id, rec_name, epoch_label, cf_hz, ac_strength.

    Plots per-cell paired trajectories (baseline_epoch -> ... -> epoch_order[-1]) w boxplot/stripplot overlay for cf_hz and ac_strength, each with its own stats.
    """
    metric_specs = {
        "cf_hz": "Characteristic frequency (Hz)",
        "ac_strength": "AC strength (peak - trough)",
    }

    out = {}
    for metric, ylabel in metric_specs.items():
        save_path = None
        if save_folder is not None:
            save_path = os.path.join(save_folder, f"{metric}_across_epochs.jpg")

        title_prefix = f"{ylabel} — {experiment_label}" if experiment_label else ylabel

        pivot, stats_df = plot_paired_metric_across_epochs(
            ac_metrics_df,
            value_col=metric,
            epoch_order=epoch_order,
            baseline_epoch=baseline_epoch,
            ylabel=ylabel,
            title_prefix=title_prefix,
            save_path=save_path,
        )
        out[metric] = {"pivot": pivot, "stats": stats_df}

    return out


def generate_autocorrelation_f0_metrics_analysis(
        spikes_by_rec, cids_by_rec, epoch_labels, epoch_order, out_base,
        exp_id="", baseline_epoch="prestim",
        ac_bin_size_ms=2.0, max_lag_ms=750.0,
        side_peak_min_ms=80.0, side_peak_max_ms=400.0, prominence=0.005):
    """Per-cell, per-recording autocorrelation-derived f0 (cf_hz) + AC strength (peak - trough);
    saves the long-format table and plots each metric's per-cell trajectory + group stats across epochs."""
    ac_base = make_subfolder(out_base, "autocorrelograms")

    ac_metrics_df = compute_ac_metrics_all_recordings(
        spikes_by_rec, cids_by_rec, epoch_labels,
        ac_bin_size_ms=ac_bin_size_ms, max_lag_ms=max_lag_ms,
        side_peak_min_ms=side_peak_min_ms, side_peak_max_ms=side_peak_max_ms, prominence=prominence,
    )
    ac_metrics_df.to_csv(os.path.join(ac_base, "ac_metrics_df.csv"), index=False)

    ac_metrics_results = plot_ac_metrics_across_epochs(
        ac_metrics_df, epoch_order=epoch_order, baseline_epoch=baseline_epoch,
        save_folder=ac_base, experiment_label=exp_id,
    )
    return ac_metrics_df, ac_metrics_results


# -----------------------
# STATISTICS
# -----------------------

def holm_bonferroni(pvals):
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked_p = pvals[order]*np.arange(n,0,-1)

    ps_adj = np.maximum.accumulate(ranked_p)
    ps_adj = np.clip(ps_adj, 0, 1)
    result = np.empty(n)
    result[order] = ps_adj
    return result

# ------------------------------------
# SNR BOXPLOTS
# ------------------------------------

def plot_snr_boxplot(pivot,
                      rec_order,
                      display_names,
                      ylabel,
                      title,
                      sig_lookup=None,
                      figsize=(5, 3.5),
                      label_rotation=30,
                      label_fontsize=12,
                      show=True,
                      dpi=600,
                      save_path=None):
    """
    Per-cell trajectories + boxplot, one box per entry (no per-cell scatter points).

    Each recording's box use whatever non-NaN cells that column has. Columns are NOT forced to a common complete-case set here. Do that separately (e.g. `pivot.dropna()`) before feeding a Friedman/Wilcoxon test.

    sig_lookup: optional {rec_name: p_holm} from a one-sample Wilcoxon (SNR vs. 0) per recording -- draws significance star above box (see generate_snr_analysis). The Friedman/Wilcoxon numbers themselves are printed in workbook but not on plot.

    Returns (fig, ax).
    """
    x = np.arange(len(rec_order))
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    # per-cell trajectories across recordings
    for _, row in pivot.iterrows():
        ax.plot(x, row.values, color="grey", lw=0.4, alpha=0.15, zorder=1)

    # boxplot per recording
    box_data = [pivot[rec].dropna().values for rec in rec_order]
    bp = ax.boxplot(box_data, positions=x, widths=0.4, showfliers=False,
                     patch_artist=True, zorder=2)
    for patch in bp["boxes"]:
        patch.set_facecolor("white")
        patch.set_edgecolor("k")
        patch.set_alpha(0.7)
    for median in bp["medians"]:
        median.set_color("blue")

    ax.set_xticks(x)
    ax.set_xticklabels(display_names, rotation=label_rotation, ha="right", fontsize=label_fontsize)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=14, weight="bold", pad=15 if sig_lookup else None)
    ax.set_ylim(bottom=0)

    if sig_lookup:
        y_marker_top = None
        for i, rec in enumerate(rec_order):
            vals = pivot[rec].dropna().values
            p_adj = sig_lookup.get(rec)
            if vals.size == 0 or p_adj is None or np.isnan(p_adj):
                continue
            elif p_adj < 0.001:
                marker = "***"
            elif p_adj < 0.01:
                marker = "**"
            elif p_adj < 0.05:
                marker = "*"
            else:
                continue
            y_top = np.nanmax(vals)
            y_offset = y_top * 0.04 + 0.02
            y_marker_top = max(y_marker_top, y_top + y_offset) if y_marker_top is not None else y_top + y_offset
            ax.text(x[i], y_top + y_offset, marker, ha="center", va="bottom", fontsize=9, color="k")
        if y_marker_top is not None:
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin, max(ymax, y_marker_top * 1.05))

    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    if show:
        plt.show()

    return fig, ax


def generate_snr_analysis(
        experiment, stim_recordings, cids_by_rec_stim, epoch_labels_stim, out_base,
        bin_ms=25, exp_id=""):
    """SNR = Var(signal) / Var(noise) per cell per stim recording, where signal = trial-averaged PSTH and noise = per-trial deviation from it (each computed per condition). One box per rec w/ a Friedman test (does SNR rank differently across recordings, within cell?) plus per-recording one-sample Wilcoxon of SNR vs. 0, Holm-corrected (is SNR reliably above 0 for that recording, i.e. does the stimulus evoke a locked response at all?)."""
    from scipy.stats import friedmanchisquare, wilcoxon

    snr_folder = make_subfolder(out_base, "snr")

    rows = []
    for stim_rec in stim_recordings:
        stim_kind = infer_stim_kind(stim_rec)
        counted_spikes_lists = load_stim_counted_spikes(
            experiment, stim_rec, cids_by_rec_stim[stim_rec], stim_kind, bin_ms=bin_ms,
        )
        for cid, condition_counts in counted_spikes_lists.items():
            for condition_idx, counts in enumerate(condition_counts):
                signal = counts.mean(axis=0)
                noise = counts - signal
                v_signal = np.var(signal)
                v_noise = np.var(noise)
                snr = v_signal / v_noise if v_noise > 0 else np.nan
                rows.append({
                    "rec_name": stim_rec, "cid": cid, "condition": condition_idx,
                    "v_signal": v_signal, "v_noise": v_noise, "snr": snr,
                })

    snr_df = pd.DataFrame(rows)
    snr_df.to_pickle(os.path.join(snr_folder, "snr_df.pkl"))

    rec_order = list(stim_recordings)
    rec_display_names = [epoch_labels_stim[r] for r in rec_order]

    mean_snr_df = snr_df.groupby(["rec_name", "cid"])["snr"].mean().reset_index()
    pivot = mean_snr_df.pivot(index="cid", columns="rec_name", values="snr").reindex(columns=rec_order)

    pivot_complete = pivot.dropna()
    print("SNR = Var(signal) / Var(noise)\n")
    print(f"  -> {len(pivot_complete)}/{len(pivot)} cells with a complete common set across {len(rec_order)} recordings\n")
    if len(rec_order) >= 3 and len(pivot_complete) >= 3:
        friedman_stat, friedman_p = friedmanchisquare(*[pivot_complete[rec].values for rec in rec_order])
        print(f"Friedman χ²({len(rec_order) - 1}) = {friedman_stat:.3f}, p = {friedman_p:.4e}")
    else:
        friedman_stat, friedman_p = np.nan, np.nan
        print(f"Only {len(rec_order)} recording(s) / {len(pivot_complete)} complete-case cell(s) — skipping Friedman test (needs >=3 recordings, >=3 cells).\n")

    # Post-hoc: per-recording one-sample Wilcoxon (SNR vs. 0), Holm-corrected across recordings.
    # Uses each recording's own non-NaN cells (not the complete-case subset the Friedman test needs).
    raw_ps, w_stats, ns = [], [], []
    for rec in rec_order:
        vals = pivot[rec].dropna().values
        if len(vals) >= 1 and np.any(vals != 0):
            stat, p = wilcoxon(vals, alternative="two-sided")
        else:
            stat, p = np.nan, np.nan
        raw_ps.append(p)
        w_stats.append(stat)
        ns.append(len(vals))
    adj_ps = holm_bonferroni(raw_ps) if raw_ps else np.array([])

    posthoc_df = pd.DataFrame({
        "recording": rec_display_names, "n": ns, "W": w_stats, "p_raw": raw_ps, "p_holm": adj_ps,
    })
    print("SNR vs. 0 per recording (one-sample Wilcoxon, Holm-corrected):")
    print(posthoc_df.round(4).to_string(index=False))

    sig_lookup = dict(zip(rec_order, adj_ps))

    fig, ax = plot_snr_boxplot(
        pivot, rec_order, rec_display_names,
        ylabel="SNR", title=f"",
        sig_lookup=sig_lookup,
        save_path=os.path.join(snr_folder, "snr_stim_recordings.jpg"),
    )
    return snr_df, pivot, posthoc_df


# ------------------------------------
# INTERSPIKE INTERVALS (ISI)
# ------------------------------------

def compute_isi_percell(spike_times, t_start_s, t_end_s):
    """Compute ISIs (ms) for one cell within a time window"""
    spikes = np.asarray(spike_times, dtype=float)
    spikes = np.sort(spikes[(spikes >= t_start_s) & (spikes <= t_end_s)])
    if spikes.size < 2:
        return np.array([])
    return np.diff(spikes) * 1000.0  # convert s -> ms


def compute_isi_all_cells(spikes_by_cell, selected_cids, t_start_s, t_end_s):
    """Compute ISIs for all selected cells. Returns {cid: isi_ms_array}."""
    return {
        cid: compute_isi_percell(spikes_by_cell[cid], t_start_s, t_end_s)
        for cid in selected_cids
    }


def compute_isi_oi_band(isi_results, selected_cids, freq_min, freq_max, n_bins=500, max_isi_ms=600.0):
    """Compute ISI-based OI for an arbitrary Hz band.

    The Hz band [freq_min, freq_max] is converted to its reciprocal ISI-ms range [1000/freq_max, 1000/freq_min]; the OI is the probability mass (0-1) of ISIs falling in that range.
    """
    lo_ms = 1000.0 / freq_max
    hi_ms = 1000.0 / freq_min

    bin_edges   = np.linspace(0, max_isi_ms, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_width   = bin_edges[1] - bin_edges[0]

    result = {}
    for cid in selected_cids:
        isi = np.asarray(isi_results.get(cid, []), dtype=float)
        isi = isi[(isi >= 0) & (isi <= max_isi_ms)]

        if isi.size < 2:
            result[cid] = np.nan
            continue

        counts, _ = np.histogram(isi, bins=bin_edges)
        total = counts.sum()
        density = counts / (total * bin_width)

        mask = (bin_centers >= lo_ms) & (bin_centers <= hi_ms)
        result[cid] = float(trapezoid(density[mask], bin_centers[mask])) if mask.sum() >= 2 else np.nan

    return result


_OI_BANDS = [
    (0.0,   50.0,  'C0', '0–50 ms (>20 Hz)'),
    (83.0,  125.0, 'C1', '83–125 ms (8–12 Hz)'),
    (150.0, 300.0, 'C2', '150–300 ms (3.3–6.7 Hz)'),
    (400.0, 550.0, 'C3', '400–550 ms (1.8–2.5 Hz)'),
]


def plot_isi_ax(ax, isi,
                max_isi_ms=500.0,
                n_bins=100,
                lin_bins=None,
                spont_isi=None,
                main_label=None,
                spont_label=None,
                extra_isi=None,
                y_scale=1.0,
                ):
    """Draw ISI histo + smoothed overlay.

    spont_isi: optional 2nd ISI array. When given, both histograms are density-normalized (each divided by its own total count) so their comparable regardless of differing recording durations / spike counts, and drawn as solid vs. dashed lines with a legend distinguishing main_label/spont_label.

    extra_isi: optional list of dicts — one per individual stimulation recording, drawn as thin background lines 

    y_scale: multiplier applied to every plotted y-value (counts/densities). Default 1.0 leaves values unscaled.
    """
    if isi.size < 10:
        ax.text(0.5, 0.5, "Insufficient spikes", ha='center', va='center',
                transform=ax.transAxes, fontsize=7)
        return False

    isi_clipped = isi[isi <= max_isi_ms]
    if isi_clipped.size < 2:
        ax.text(0.5, 0.5, "Insufficient spikes", ha='center', va='center',
                transform=ax.transAxes, fontsize=7)
        return False

    if lin_bins is None:
        lin_bins = np.linspace(0, max_isi_ms, n_bins)
    counts, edges = np.histogram(isi_clipped, bins=lin_bins)
    centers = (edges[:-1] + edges[1:]) / 2
    # Prepend x=0 (with y=0) so lines actually touch the y-axis instead of floating at the first bin center (edges[0]=0 but centers[0]=bin_width/2).
    plot_centers = np.concatenate(([0.0], centers))

    line_handles = []
    if spont_isi is not None:
        total = counts.sum()
        main_counts = counts / total if total > 0 else counts.astype(float)
    else:
        main_counts = counts

    # stimulation ISI line — solid
    main_line, = ax.plot(plot_centers, np.concatenate(([0.0], main_counts)) * y_scale, color='k', lw=1.2, alpha=0.85,
                         zorder=2, label=main_label)
    if main_label:
        line_handles.append(main_line)

    #spont ISI
    if spont_isi is not None:
        spont_clipped = np.asarray(spont_isi)
        spont_clipped = spont_clipped[spont_clipped <= max_isi_ms]
        if spont_clipped.size >= 2:
            spont_counts, _ = np.histogram(spont_clipped, bins=edges)
            spont_total = spont_counts.sum()
            spont_counts = (spont_counts / spont_total if spont_total > 0
                             else spont_counts.astype(float))
            overlay_line, = ax.plot(plot_centers, np.concatenate(([0.0], spont_counts)) * y_scale, color='k', lw=1.2, ls='--',
                                    zorder=3, alpha=0.8, label=spont_label)
            if spont_label:
                line_handles.append(overlay_line)

    # individual stimulation recordings, colour-matched to the noise-only PSD panel
    for item in (extra_isi or []):
        item_isi = np.asarray(item["isi"])
        item_isi = item_isi[item_isi <= max_isi_ms]
        if item_isi.size < 2:
            continue
        item_counts, _ = np.histogram(item_isi, bins=edges)
        item_total = item_counts.sum()
        item_density = item_counts / item_total if item_total > 0 else item_counts.astype(float)
        ax.plot(plot_centers, np.concatenate(([0.0], item_density)) * y_scale, color=item["color"], lw=0.9, alpha=0.6, zorder=1)

    grey_shades = ['0.85', '0.65', '0.45', '0.25']
    spans = []
    for (lo, hi, _color, label), grey in zip(_OI_BANDS, grey_shades):
        spans.append(ax.axvspan(lo, hi, color=grey, alpha=0.25, zorder=0, label=label))

    ax.legend(handles=line_handles + spans, fontsize=11, loc='upper right',
              framealpha=0.6, handlelength=1.2)
    ax.set_xlim(0, max_isi_ms)
    ax.set_ylim(bottom=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    return True


def plot_isi_histograms(
    isi_results,
    selected_cids,
    rec_name,
    isi_fig_folder,
    max_isi_ms=500.0,
    verbose=True,
):
    #Plot and save one ISI histogram per cell.
    n_cells = len(selected_cids)
    if n_cells == 0:
        if verbose:
            print("No cells to plot.")
        return

    for cid in selected_cids:
        isi = isi_results[cid]
        fig, ax = plt.subplots(figsize=(6, 3))
        plot_isi_ax(ax, isi, max_isi_ms=max_isi_ms)
        ax.set_xlabel("ISI (ms)", fontsize=9)
        ax.set_ylabel("Count", fontsize=9)
        ax.set_title(f"Cell {cid} — {rec_name}", fontsize=8)
        plt.tight_layout()
        fig.savefig(
            os.path.join(isi_fig_folder, f"Cell_{cid}.jpg"),
            dpi=150, bbox_inches='tight'
        )
        plt.close(fig)


def plot_population_isi(isi_results, selected_cids, epoch, isi_pop_folder,
                         max_isi_ms=500.0, n_bins=100, y_max=None,
                         show_cell_lines=False, cell_alpha=0.15, dpi=150):
    """Population ISI for one recording: all cells as thin translucent lines (optional), mean as thick black.
    Saves to isi_pop_folder/isi_pop_{epoch}.jpg."""
    bin_edges = np.linspace(0, max_isi_ms, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    densities = []
    for cid in selected_cids:
        isi = np.asarray(isi_results.get(cid, []), dtype=float)
        isi = isi[(isi >= 0) & (isi <= max_isi_ms)]
        if isi.size < 2:
            continue
        counts, _ = np.histogram(isi, bins=bin_edges)
        total = counts.sum()
        density = counts / total if total > 0 else counts.astype(float)
        densities.append(density)

    if not densities:
        print(f"No ISI data for {epoch}, skipping population plot.")
        return

    densities = np.array(densities)  # (n_cells, n_bins)
    mean_density = densities.mean(axis=0)
    n_cells = densities.shape[0]

    fig, ax = plt.subplots(figsize=(5, 3.5))

    if show_cell_lines:
        for density in densities:
            ax.plot(bin_centers, density, lw=0.6, alpha=cell_alpha, color="steelblue")

    ax.plot(bin_centers, mean_density, lw=1.2, color="k", zorder=5, label=f"mean  (n={n_cells})")

    for lo, hi, color, label in _OI_BANDS:
        ax.axvspan(lo, hi, color=color, alpha=0.2, zorder=0, label=label)

    ax.set_xlim(0, max_isi_ms)
    ax.set_ylim(bottom=0, top=y_max)
    ax.set_xlabel("ISI (ms)", fontsize=9)
    ax.set_ylabel("Probability", fontsize=9)
    ax.set_title(f"Population ISI - {epoch}", fontsize=9, pad=4, fontweight='bold')
    ax.legend(fontsize=7, frameon=False, loc='upper right')
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)

    fig.tight_layout()
    out_fp = os.path.join(isi_pop_folder, f"isi_pop_{epoch}.jpg")
    fig.savefig(out_fp, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


#Poincaré / return map: scatter of ISI[n] vs ISI[n+1].


def compute_isi_windowed(spike_times, t_start_s, t_end_s, window_s, step_s):
    """
    Slice recording into overlapping/non-overlapping windows and compute ISIs for each. Returns a list of (window_center_s, isi_ms_array) tuples.
    """
    spikes = np.sort(np.asarray(spike_times, dtype=float))
    windows = []
    t = t_start_s
    while t + window_s <= t_end_s + 1e-9:
        w_end = t + window_s
        mask = (spikes >= t) & (spikes < w_end)
        w_spikes = spikes[mask]
        isi_ms = np.diff(w_spikes) * 1000.0 if w_spikes.size >= 2 else np.array([])
        windows.append((t + window_s / 2.0, isi_ms))
        t += step_s
    return windows


def compute_isi_density_windowed(spike_times, t_start_s, t_end_s, window_s, step_s, bin_edges_ms):
    """
    Build the {t_centers_s, density} structure shared by TR-ISI heatmaps.
    density[:, w] is the per-window ISI histogram (binned on bin_edges_ms), normalized to sum to 1 (encodes ISI *shape*, not firing rate).
    """
    windows = compute_isi_windowed(spike_times, t_start_s, t_end_s, window_s=window_s, step_s=step_s)
    n_bins = len(bin_edges_ms) - 1
    if not windows:
        return {"t_centers_s": np.array([]), "density": np.empty((n_bins, 0))}
    t_centers = np.array([wc for wc, _ in windows])
    density = np.zeros((n_bins, len(windows)))
    for wi, (_, isi) in enumerate(windows):
        if isi.size >= 2:
            counts, _ = np.histogram(isi, bins=bin_edges_ms)
            total = counts.sum()
            density[:, wi] = counts / total if total > 0 else 0.0
    return {"t_centers_s": t_centers, "density": density}

# TIME RESOLVED INTERSPIKE INTERVAL HISTOGRAMS ISI
# TRISI


def _gather_tr_isi_concat_data(tr_isi_results_by_rec, recordings, t_start_s_dict, t_end_s_dict,
                                cid, n_bins, window_s=10.0, step_s=5.0):
    """Data prep for one cid's concatenated TR-ISI density heatmap. Missing/empty per-recording data is filled with NaN."""
    time_offsets, total_duration = _recording_time_offsets(recordings, t_start_s_dict, t_end_s_dict)

    t_segs, d_segs = [], []
    for rec_name in recordings:
        offset   = time_offsets[rec_name]
        rec_dur  = t_end_s_dict[rec_name] - t_start_s_dict[rec_name]
        rec_data = tr_isi_results_by_rec[rec_name].get(cid, None)

        if rec_data is None or rec_data["density"].size == 0:
            n_win_est = max(1, int((rec_dur - window_s) / step_s) + 1)
            t_fill = offset + np.arange(n_win_est) * step_s + window_s / 2.0
            t_segs.append(t_fill)
            d_segs.append(np.full((n_bins, n_win_est), np.nan))
        else:
            t_segs.append(rec_data["t_centers_s"] + offset)
            d_segs.append(rec_data["density"])

    t_all = np.concatenate(t_segs)
    d_all = np.concatenate(d_segs, axis=1)

    return {"t_all": t_all, "d_all": d_all, "time_offsets": time_offsets,
            "total_duration": total_duration}


def plot_tr_isi_concat_ax(ax, data, bin_centers_ms, recordings, t_start_s_dict, t_end_s_dict,
                           epoch_labels, max_isi_ms=600.0, isi_range_hz=(50.0, 140.0),
                           window_s=10.0, step_s=5.0, title=None):
    """Draw a concatenated TR-ISI density heatmap panel into the given axis."""
    lo_ms = 1000.0 / isi_range_hz[1]
    hi_ms = 1000.0 / isi_range_hz[0]

    t_all, d_all = data["t_all"], data["d_all"]
    total_duration = data["total_duration"]
    time_offsets = data["time_offsets"]

    nonzero = d_all[~np.isnan(d_all) & (d_all > 0)]
    if nonzero.size == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        if title:
            ax.set_title(title, fontsize=9)
        return False

    vmax = np.percentile(nonzero, 98)

    im = ax.pcolormesh(t_all, bin_centers_ms, d_all,
                       cmap="inferno", shading="auto", vmin=0, vmax=vmax)
    cbar = ax.figure.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Normalized count", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    ax.axhspan(lo_ms, hi_ms, alpha=0.15, color="yellow", zorder=0,
               label=f"{isi_range_hz[0]}-{isi_range_hz[1]} Hz")

    for rec_name in recordings:
        offset = time_offsets[rec_name]
        dur    = t_end_s_dict[rec_name] - t_start_s_dict[rec_name]
        label  = epoch_labels[rec_name]
        ax.axvline(offset, color="white", lw=0.8, alpha=0.8, zorder=3)
        ax.text(offset + dur / 2, max_isi_ms * 0.97, label,
                ha="center", va="top", fontsize=6.5, color="white",
                fontweight="bold", zorder=4, rotation=30)
    ax.axvline(total_duration, color="white", lw=0.8, alpha=0.8, zorder=3)

    ax.set_xlim(0, total_duration)
    ax.set_ylim(0, max_isi_ms)
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("ISI (ms)", fontsize=9)
    if title:
        ax.set_title(title, fontsize=10, weight="bold")
    ax.set_yticks(np.arange(0, max_isi_ms + 1, 50))
    ax.yaxis.grid(True, color="white", lw=0.4, alpha=0.5, zorder=2)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    return True


def plot_isi_time_resolved_concat(
    tr_isi_results_by_rec,
    recordings,
    t_start_s_dict,
    t_end_s_dict,
    cid,
    bin_centers_ms,
    epoch_labels,
    max_isi_ms=600.0,
    isi_range_hz=(50.0, 140.0),
    n_bins=120,
    window_s=10.0,
    step_s=5.0,
    exp_id="",
    fig_path=None,
):
    """
    Single-cell, all-epochs concatenated time-resolved ISI heatmap.
    Recordings placed end-to-end on x-axis; white lines mark epoch boundaries.
    Each window normalized to sum to 1 so colour encodes ISI shape, not firing rate.
    """
    data = _gather_tr_isi_concat_data(tr_isi_results_by_rec, recordings, t_start_s_dict,
                                       t_end_s_dict, cid, n_bins, window_s=window_s, step_s=step_s)

    fig, ax = plt.subplots(figsize=(7, 5))
    plot_tr_isi_concat_ax(ax, data, bin_centers_ms, recordings, t_start_s_dict, t_end_s_dict,
                          epoch_labels, max_isi_ms=max_isi_ms, isi_range_hz=isi_range_hz,
                          window_s=window_s, step_s=step_s,
                          title=(f"Time-resolved ISI  —  Cell {cid}"
                                 f"  (window={window_s:.0f}s, step={step_s:.0f}s)"))

    plt.tight_layout()
    if fig_path:
        fig.savefig(fig_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig


def generate_trisi_concat_analysis(
        spikes_by_rec, cids_by_rec, recordings, t_start_s_dict, t_end_s_dict, epoch_labels,
        isi_base, exp_id="",
        max_isi_ms=600.0, n_bins=120, window_s=25.0, step_s=5.0, isi_range_hz=(50.0, 140.0)):
    """Windowed ISI density per cell per recording, then one concatenated (all epochs, shared time axis) TR-ISI heatmap per cell."""
    bin_edges_ms = np.linspace(0, max_isi_ms, n_bins + 1)
    bin_centers_ms = 0.5 * (bin_edges_ms[:-1] + bin_edges_ms[1:])

    tr_isi_results_by_rec = {}
    for rec_name in tqdm(recordings, desc="Computing TR-ISI"):
        t_start_s, t_end_s = t_start_s_dict[rec_name], t_end_s_dict[rec_name]
        spikes_by_cell = spikes_by_rec[rec_name]
        selected_cids = cids_by_rec[rec_name]
        tr_isi_results_by_rec[rec_name] = {
            cid: compute_isi_density_windowed(
                spikes_by_cell[cid], t_start_s, t_end_s, window_s=window_s, step_s=step_s,
                bin_edges_ms=bin_edges_ms,
            )
            for cid in selected_cids
        }

    tr_isi_concat_folder = make_subfolder(isi_base, "time_resolved")
    all_cids = sorted(set(cid for cids in cids_by_rec.values() for cid in cids))
    for cid in tqdm(all_cids, desc="Concatenated TR-ISI per cell"):
        plot_isi_time_resolved_concat(
            tr_isi_results_by_rec, recordings, t_start_s_dict, t_end_s_dict, cid, bin_centers_ms,
            epoch_labels, max_isi_ms=max_isi_ms, isi_range_hz=isi_range_hz, n_bins=n_bins,
            window_s=window_s, step_s=step_s, exp_id=exp_id,
            fig_path=os.path.join(tr_isi_concat_folder, f"Cell_{cid}.jpg"),
        )
    print(f"Saved {len(all_cids)} TR-ISI concat figures to {tr_isi_concat_folder}")
    return tr_isi_results_by_rec


# ------------------------------------
# CELL CARDS (spont vs. stimulation-regime, 3x2 per-cell figure)
# ------------------------------------

def load_inclusion_list(experiment, inclusion_list_paths):
    """Loads per-cell inclusion CSV for experiment.exp_id, if listed in inclusion_list_paths (a dict of exp_id -> csv path. """
    exp_id = experiment.exp_id
    if exp_id not in inclusion_list_paths:
        return None, None

    include_df = pd.read_csv(inclusion_list_paths[exp_id])
    include_df["include_flag"] = include_df["include"].str.strip().str.lower() == "yes"
    include_set = set(
        include_df.loc[include_df["include_flag"], ["cid", "rec_name"]]
        .itertuples(index=False, name=None)
    )
    return include_df, include_set


def build_recording_metadata(experiment, recordings, epoch_label_fn,
                              use_hardcoded_spont_durations=True):
    """Returns (t_start_s_dict, t_end_s_dict, epoch_labels) for an ordered recordings list."""
    t_start_s_dict, t_end_s_dict = {}, {}
    for rec_name in recordings:
        t_start_s_dict[rec_name], t_end_s_dict[rec_name] = get_recording_time_window(
            experiment, rec_name, use_hardcoded_spont_durations=use_hardcoded_spont_durations)
    epoch_labels = epoch_label_fn(recordings)
    return t_start_s_dict, t_end_s_dict, epoch_labels


def build_spikes_and_cids(recordings, all_recs_spikes, include_set, t_start_s_dict, t_end_s_dict):
    """include_set=None (no inclusion list for this experiment, see load_inclusion_list) -> no filtering, include every cell in every recording."""
    spikes_by_rec, cids_by_rec = {}, {}
    for rec_name in recordings:
        t_start_s, t_end_s = t_start_s_dict[rec_name], t_end_s_dict[rec_name]
        all_spikes = get_recording_spikes(rec_name, all_recs_spikes)
        if include_set is None:
            selected_cids = list(all_spikes.keys())
        else:
            selected_cids = [cid for cid in all_spikes.keys() if (cid, rec_name) in include_set]
        spikes_by_rec[rec_name] = {
            cid: np.asarray(all_spikes[cid])[
                (np.asarray(all_spikes[cid]) >= t_start_s) & (np.asarray(all_spikes[cid]) < t_end_s)]
            for cid in selected_cids
        }
        cids_by_rec[rec_name] = selected_cids
    return spikes_by_rec, cids_by_rec


def prepare_cell_card_group_data(
        experiment, all_recs_spikes, recordings, include_set,
        epoch_label_fn=make_generic_epoch_labels,
        use_hardcoded_spont_durations=True,
        fr_bin_size_s=0.025, fr_smooth_window_s=2.0,
        tr_psd_bin_size_ms=5.0, tr_psd_window_s=20.0, tr_psd_step_s=5.0,
        tr_psd_nperseg=2048, tr_psd_max_freq_hz=30.0, min_firing_rate_hz=0.17,
        tr_isi_window_s=25.0, tr_isi_step_s=5.0, tr_isi_max_isi_ms=600.0, tr_isi_n_bins=120,
        compute_tr_psd=True, compute_tr_isi=True,
        verbose=True):
    """
    Reproduces, generically for any ordered `recordings` list, time windows + epoch labels, filtered spikes/cids, FR/TR-PSD/TR-ISI results.

    compute_tr_psd / compute_tr_isi: set False to skip that (expensive, windowed) computation when  caller doesn't need it

    Returns dict with keys: recordings, t_start_s_dict, t_end_s_dict, epoch_labels, spikes_by_rec, cids_by_rec, fr_results_by_rec, tr_psd_results_by_rec, tr_isi_results_by_rec, freqs_ref, bin_centers_ms.
    """
    t_start_s_dict, t_end_s_dict, epoch_labels = build_recording_metadata(
        experiment, recordings, epoch_label_fn, use_hardcoded_spont_durations)
    spikes_by_rec, cids_by_rec = build_spikes_and_cids(
        recordings, all_recs_spikes, include_set, t_start_s_dict, t_end_s_dict)

    bin_edges_ms = np.linspace(0, tr_isi_max_isi_ms, tr_isi_n_bins + 1)
    bin_centers_ms = 0.5 * (bin_edges_ms[:-1] + bin_edges_ms[1:])

    fr_results_by_rec, tr_psd_results_by_rec, tr_isi_results_by_rec = {}, {}, {}

    for rec_name in tqdm(recordings, desc="Preparing cell-card group data", disable=not verbose):
        t_start_s, t_end_s = t_start_s_dict[rec_name], t_end_s_dict[rec_name]
        spikes_by_cell = spikes_by_rec[rec_name]
        selected_cids = cids_by_rec[rec_name]

        fr_results_by_rec[rec_name] = compute_fr_all_cells(
            spikes_by_cell, selected_cids, t_start_s, t_end_s,
            bin_size_s=fr_bin_size_s, smooth_window_s=fr_smooth_window_s)

        if compute_tr_psd:
            min_spikes = int(np.ceil(min_firing_rate_hz * tr_psd_window_s))
            tr_psd = compute_timeresolved_psd_all_cells(
                spikes_by_cell, selected_cids, t_start_s, t_end_s,
                psd_bin_size_ms=tr_psd_bin_size_ms, window_s=tr_psd_window_s,
                step_s=tr_psd_step_s, nperseg=tr_psd_nperseg,
                max_freq_hz=tr_psd_max_freq_hz, min_spikes=min_spikes)
            normalize_tr_psd_by_mean_fr(tr_psd, spikes_by_cell, selected_cids, t_start_s, t_end_s)
            tr_psd_results_by_rec[rec_name] = tr_psd

        if compute_tr_isi:
            rec_isi = {}
            for cid in selected_cids:
                rec_isi[cid] = compute_isi_density_windowed(
                    spikes_by_cell[cid], t_start_s, t_end_s,
                    window_s=tr_isi_window_s, step_s=tr_isi_step_s, bin_edges_ms=bin_edges_ms)
            tr_isi_results_by_rec[rec_name] = rec_isi

    freqs_ref = _get_tr_psd_freqs_ref(tr_psd_results_by_rec, cids_by_rec, recordings) if compute_tr_psd else None

    return {
        "recordings": recordings, "t_start_s_dict": t_start_s_dict, "t_end_s_dict": t_end_s_dict,
        "epoch_labels": epoch_labels, "spikes_by_rec": spikes_by_rec, "cids_by_rec": cids_by_rec,
        "fr_results_by_rec": fr_results_by_rec, "tr_psd_results_by_rec": tr_psd_results_by_rec,
        "tr_isi_results_by_rec": tr_isi_results_by_rec, "freqs_ref": freqs_ref,
        "bin_centers_ms": bin_centers_ms, "tr_isi_window_s": tr_isi_window_s,
        "tr_isi_step_s": tr_isi_step_s, "tr_isi_max_isi_ms": tr_isi_max_isi_ms,
        "tr_psd_window_s": tr_psd_window_s, "tr_psd_step_s": tr_psd_step_s,
        "tr_psd_max_freq_hz": tr_psd_max_freq_hz,
    }


# ------------------------------------
# DETAILED CELL CARDS
# (spont summary / whole-signal stim ISI+PSD / noise-only PSD)
# ------------------------------------

def _gather_concat_spike_times(data, cid):
    """Concatenate cid's spike times across data['recordings']. Returns (spike_times_all, total_duration)."""
    recordings = data["recordings"]
    t_start_s_dict, t_end_s_dict = data["t_start_s_dict"], data["t_end_s_dict"]
    time_offsets, total_duration = _recording_time_offsets(recordings, t_start_s_dict, t_end_s_dict)

    spikes_concat = []
    for rec_name in recordings:
        spk = data["spikes_by_rec"][rec_name].get(cid, np.array([]))
        if len(spk) > 0:
            spikes_concat.append(spk - t_start_s_dict[rec_name] + time_offsets[rec_name])

    spikes_all = np.concatenate(spikes_concat) if spikes_concat else np.array([])
    return spikes_all, total_duration


def plot_folded_raster_ax(ax, spike_times, t_start_s, t_end_s, segment_duration_s=30.0, title=None,
                          rec_spans=None):
    """Fold a long recording's raster into stacked rows: all sharing x-axis, stacked w the earliest segment on top and the latest on bottom.

    rec_spans: optional ordered list start/end given in same units as t_start_s/t_end_s — marking which contiguous sub-range of the folded timeline belongs to each source recording (for a single-recording raster this is just one span). A red line= drawn at every boundary btwn consecutive spans."""
    spike_times = np.asarray(spike_times, dtype=float)
    duration = t_end_s - t_start_s
    n_rows = int(np.ceil(duration / segment_duration_s)) if duration > 0 else 0

    if n_rows == 0:
        ax.text(0.5, 0.5, "No data", ha='center', va='center', transform=ax.transAxes, fontsize=13)
        ax.set_yticks([])
        if title:
            ax.set_title(title, fontsize=13, weight="bold")
        return

    for row in range(n_rows):
        seg_start = t_start_s + row * segment_duration_s
        seg_end = min(seg_start + segment_duration_s, t_end_s)
        mask = (spike_times >= seg_start) & (spike_times < seg_end)
        seg_spikes = spike_times[mask] - seg_start
        y_row = n_rows - 1 - row  # earliest segment on top
        ax.vlines(seg_spikes, y_row, y_row + 1.0, color='k', linewidth=0.5)

    ax.set_xlim(0, segment_duration_s)
    ax.set_ylim(0, n_rows)
    ax.set_yticks(np.arange(n_rows) + 0.45)
    ax.set_yticklabels([f"{int(t_start_s + (n_rows - 1 - y_row) * segment_duration_s)}s"
                        for y_row in range(n_rows)], fontsize=8)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=14, weight="bold")

    if rec_spans:
        for i, (label, span_start_s, span_end_s) in enumerate(rec_spans):
            r_start = (span_start_s - t_start_s) / segment_duration_s
            r_end = (span_end_s - t_start_s) / segment_duration_s
            y_top, y_bottom = n_rows - r_start, n_rows - r_end
            if i > 0:
                ax.axhline(y_top, color='red', linewidth=0.5, zorder=5)
            ax.text(segment_duration_s * 1.02, (y_top + y_bottom) / 2.0, label,
                    rotation=60, ha='left', va='center', fontsize=9, color='red', clip_on=False)


def plot_psd_overlay_ax(ax, spont_freqs_Hz, spont_Pxx, stim_freqs_Hz, stim_Pxx,
                         noise_freqs_Hz=None, noise_Pxx=None,
                         noise_label="spontaneous (ref, noise)",
                         f0_hz=None, n_harmonics=3, harmonic_band_frac=0.05,
                         max_freq_hz=30.0, title=None,
                         extra_psd=None, y_scale=1.0):
    """Overlay spontaneous PSD, stimulation PSD, and (optionally) the Stimulus1-derived noise-floor PSD on one axes. All three normalized by mean FR, so directly comparable.
    """
    spont_freqs_Hz, spont_Pxx = np.asarray(spont_freqs_Hz), np.asarray(spont_Pxx) * y_scale
    stim_freqs_Hz, stim_Pxx = np.asarray(stim_freqs_Hz), np.asarray(stim_Pxx) * y_scale

    if spont_freqs_Hz.size == 0 and stim_freqs_Hz.size == 0:
        ax.text(0.5, 0.5, "Insufficient data for PSD", ha='center', va='center',
                transform=ax.transAxes, fontsize=12)
        if title:
            ax.set_title(title, fontsize=14, weight="bold")
        return

    if spont_freqs_Hz.size:
        smask = spont_freqs_Hz <= max_freq_hz
        ax.plot(spont_freqs_Hz[smask], spont_Pxx[smask], color='k', lw=0.8, ls='--',
               label='Spontaneous', zorder=4)

    if stim_freqs_Hz.size:
        tmask = stim_freqs_Hz <= max_freq_hz
        ax.plot(stim_freqs_Hz[tmask], stim_Pxx[tmask], color='k', lw=0.8,
               label='Stimulation', zorder=3)

    for item in (extra_psd or []):
        item_freqs = np.asarray(item["freqs_Hz"])
        item_Pxx = np.asarray(item["Pxx"]) * y_scale
        if item_freqs.size == 0:
            continue
        imask = item_freqs <= max_freq_hz
        ax.plot(item_freqs[imask], item_Pxx[imask], color=item["color"], lw=0.8,
               alpha=0.6, zorder=1)

    if noise_freqs_Hz is not None and noise_Pxx is not None:
        noise_freqs_Hz = np.asarray(noise_freqs_Hz)
        noise_Pxx = np.asarray(noise_Pxx) * y_scale
        if noise_freqs_Hz.size:
            nmask = noise_freqs_Hz <= max_freq_hz
            ax.plot(noise_freqs_Hz[nmask], noise_Pxx[nmask], color='grey', lw=1.2,
                   ls='--', alpha=0.8, label=noise_label, zorder=2)

    # grey bands at the manually chosen fundamental and its harmonics —
    if f0_hz:
        for n in range(1, n_harmonics + 1):
            f_h = f0_hz * n
            if f_h > max_freq_hz:
                break
            label = f'f0 = {f0_hz:.1f} Hz' if n == 1 else ('harmonics' if n == 2 else None)
            alpha = 0.3 if n == 1 else 0.15
            ax.axvspan(f_h * (1 - harmonic_band_frac), f_h * (1 + harmonic_band_frac),
                       color='grey', alpha=alpha, zorder=0, label=label)

    ax.set_xlim(0, max_freq_hz)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.tick_params(which="minor", length=2)
    ax.set_xlabel("Frequency (Hz)", fontsize=12)
    ylabel = r"PSD / mean FR (Hz$^{-1}$)"
    if y_scale != 1.0:
        exponent = int(round(np.log10(y_scale)))
        ylabel = rf"PSD / mean FR (Hz$^{{-1}}$, ×10$^{{{exponent}}}$)"
    ax.set_ylabel(ylabel, fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=11, frameon=False)
    if title:
        ax.set_title(title, fontsize=14, weight="bold")


def make_noise_source(substring, folder_name, out_fp_fn, stim_recordings, experiment, nested=True,
                       bin_size_ms=25.0, trial_bins_by_rec=None, concat_trials=False, nperseg=None,
                       stim_titles=None):
    """Builds extra_noise_sources entry --  recordings/paths/kwargs bundle consumed by compute_noise_psd_from_responses (directly, or via load_or_compute_noise_psd): picks stim_recordings containing substring (e.g. "Stimulus4", "Stimulus5") and points at that stimulus type's.

    Pass stim_titles to populate a "labels" dict for this source's recordings.
    """
    recs = [r for r in stim_recordings if substring in r]
    source = {
        "recordings": recs,
        "responses_folder": os.path.join(experiment.get_analysis_folder(), folder_name),
        "get_out_fp": out_fp_fn,
        "bin_size_ms": bin_size_ms,
        "nested": nested,
        "trial_bins_by_rec": trial_bins_by_rec,
        "concat_trials": concat_trials,
        "nperseg": nperseg,
    }
    if stim_titles is not None:
        source["labels"] = {rec: title for rec, title in zip(stim_recordings, stim_titles) if rec in recs}
    return source


# substring (matched against rec_name) -> STIM_RESPONSE_CONFIG key, for every stim kind besides stimulus1
# (stimulus1 is the primary noise-PSD source and gets built separately by the caller).
_DEFAULT_NOISE_SOURCE_KINDS = {
    "Stimulus4": "stimulus4",
    "Stimulus5": "stimulus5",
    "Stimulus6": "stimulus6",
    "Stimulus3": "stimulus3",
    "Stimulus2": "stimulus2",
}


def build_default_extra_noise_sources(stim_recordings, experiment, bin_size_ms=25.0, trial_bins_by_rec=None, labels=None):
    """Builds the standard extra_noise_sources list using STIM_RESPONSE_CONFIG's folder/filename/nested conventions per stim kind.
    Stimulus1 is excluded bc it's the primary noise-PSD source and built separately by the caller. 
    labels: optional {rec_name: title} dict to carry through to each source's line labels; None (default) leaves lines labelled by raw rec_name.
    """
    stim_titles = [labels[rec] for rec in stim_recordings] if labels is not None else None
    sources = [
        make_noise_source(
            substring, f"{STIM_RESPONSE_CONFIG[kind]['prefix']}_responses_{bin_size_ms:.0f}ms_bin",
            (lambda folder, rec, fn=STIM_RESPONSE_CONFIG[kind]["filename"]: os.path.join(folder, fn(rec))),
            stim_recordings, experiment,
            nested=STIM_RESPONSE_CONFIG[kind]["nested"], bin_size_ms=bin_size_ms,
            trial_bins_by_rec=trial_bins_by_rec, stim_titles=stim_titles,
        )
        for substring, kind in _DEFAULT_NOISE_SOURCE_KINDS.items()
    ]
    return [src for src in sources if src["recordings"]]


def compute_noise_psd_from_responses(cids, recordings, responses_folder, get_out_fp, bin_size_ms=25.0, nested=False, nperseg=None, trial_bins_by_rec=None, concat_trials=False):
    """'Noise-only' PSD for a batch of cells, generalized across stimulus type.

    trial_bins_by_rec: optional {rec_name: n_bins} to truncate that recording's per-trial window to its first n_bins before computing anything (mean FR, residual, Welch).

    concat_trials: when False (default), Welch runs once per trial with nperseg capped at that trial's own bin count, and the per-trial periodograms are averaged. When True, every trial's residual is concatenated into one long per-cell series and Welch runs once on it with the given nperseg.
    """
    bin_size_s = bin_size_ms / 1000.0
    fs = 1.0 / bin_size_s
    empty = {"freqs_Hz": np.array([]), "Pxx": np.array([]), "Pxx_raw": np.array([]), "mean_fr_hz": np.nan}

    results = {}
    for rec_name in recordings:
        fp = get_out_fp(responses_folder, rec_name)
        rec_results = {cid: empty for cid in cids}
        if not os.path.exists(fp):
            results[rec_name] = rec_results
            continue

        rec_data = load_dict(fp)
        trim_bins = (trial_bins_by_rec or {}).get(rec_name)

        for cid in cids:
            if cid not in rec_data:
                continue

            cell_data = rec_data[cid]
            if isinstance(nested, str):
                cell_data = cell_data[nested]
            cell_entries = list(cell_data.values()) if nested else [cell_data]

            residuals = []
            total_spikes, total_trial_bins = 0.0, 0
            for entry in cell_entries:
                counted_spikes = np.asarray(entry["counted_spikes"], dtype=float)  # (n_trials, n_bins)
                psth_hz = np.asarray(entry["psth"], dtype=float)                   # (n_bins,)
                if trim_bins is not None:
                    counted_spikes = counted_spikes[:, :trim_bins]
                    psth_hz = psth_hz[:trim_bins]
                psth_counts = psth_hz * bin_size_s
                residuals.append(counted_spikes - psth_counts[None, :])
                total_spikes += counted_spikes.sum()
                total_trial_bins += counted_spikes.shape[0] * counted_spikes.shape[1]

            if not residuals or total_trial_bins == 0:
                continue

            residual = np.concatenate(residuals, axis=0)  # pool trials across conditions
            n_trials, n_bins = residual.shape

            if concat_trials:
                pooled = residual.reshape(-1)
                seg = min(nperseg or pooled.size, pooled.size)
                noverlap = seg // 2
                freqs_ref, Pxx_mean = welch(pooled, fs=fs, nperseg=seg, noverlap=noverlap,
                                             detrend='constant', scaling='density')
            else:
                seg = min(nperseg or n_bins, n_bins)
                noverlap = seg // 2

                freqs_ref = None
                spectra = []
                for i in range(n_trials):
                    f, Pxx = welch(residual[i], fs=fs, nperseg=seg, noverlap=noverlap,
                                  detrend='constant', scaling='density')
                    if freqs_ref is None:
                        freqs_ref = f
                    spectra.append(Pxx)
                Pxx_mean = np.mean(spectra, axis=0)

            mean_fr_hz = total_spikes / (total_trial_bins * bin_size_s)
            Pxx_norm = Pxx_mean / mean_fr_hz if mean_fr_hz > 0 else Pxx_mean

            rec_results[cid] = {"freqs_Hz": freqs_ref, "Pxx": Pxx_norm, "Pxx_raw": Pxx_mean,
                                 "mean_fr_hz": mean_fr_hz}

        results[rec_name] = rec_results

    return results


def compute_pooled_noise_psd(cids, sources, bin_size_ms=25.0, nperseg=None):
    """Pools PSTH-subtracted residuals ACROSS multiple stim sources/recordings, per cell. Welch runs once per trial, with the segment length capped at that trial's own bin count (or `nperseg`, whichever is smaller), and the resulting periodograms are averaged -- across trials within a source, then across sources. This mirrors compute_noise_psd_from_responses's concat_trials=False path.

    Deliberately does NOT concatenate residuals from different trials/sources into one continuous series before windowing: that would splice independent trials end-to-end, introducing artificial discontinuities at every trial boundary that smear/lower any narrowband spectral peak relative to a genuinely continuous recording (e.g. spontaneous activity).

    Each source is normalized by ITS OWN mean firing rate before being averaged with the others (equal weight per source, regardless of how many trials/bins that source contributes) -- same convention as the per-recording noise lines shown alongside this curve. This guarantees the pooled curve sits within the pointwise envelope of the per-source curves. Normalizing the pooled *raw* Pxx by one shared, duration-weighted mean firing rate across all sources (an earlier version of this function) can push the pooled curve below every individual source whenever firing rate varies across stimulus types: the source with the most trials/bins then dominates that shared denominator while still contributing only 1-of-N to the numerator average.

    Only cells with valid response data in EVERY given source recording are included - a cell missing from any one source is dropped

    sources: list of dicts, each {"recordings": [...] "responses_folder":..., "get_out_fp":..., "nested": bool_or_str, "trial_bins_by_rec": optional dict} -- same shape as the stimulus1 source / build_default_extra_noise_sources entries.

    nperseg: optional cap on segment length in bins, applied on top of each entry's own trial length. Pass a value <= the shortest trial length across all sources so every source shares the same frequency grid (no interpolation needed) -- e.g. for spont-vs-noise comparisons, matching the nperseg used for the spontaneous reference curve.

    Returns {cid: {"freqs_Hz", "Pxx", "mean_fr_hz"}}, restricted to cells present in every source. mean_fr_hz is the overall pooled (duration-weighted) firing rate, reported for reference only -- it is NOT used to normalize Pxx.
    """
    bin_size_s = bin_size_ms / 1000.0
    fs = 1.0 / bin_size_s

    loaded = []  # (nested, rec_data, trim_bins) for every (source, rec_name) pair with an existing file
    for source in sources:
        nested = source.get("nested", False)
        trial_bins_by_rec = source.get("trial_bins_by_rec") or {}
        for rec_name in source["recordings"]:
            fp = source["get_out_fp"](source["responses_folder"], rec_name)
            if not os.path.exists(fp):
                continue
            loaded.append((nested, load_dict(fp), trial_bins_by_rec.get(rec_name)))

    results = {}
    for cid in cids:
        entry_freqs, entry_pxx_norm = [], []
        pooled_total_spikes, pooled_total_bins = 0.0, 0
        complete = True

        for nested, rec_data, trim_bins in loaded:
            if cid not in rec_data:
                complete = False
                break

            cell_data = rec_data[cid]
            if isinstance(nested, str):
                cell_data = cell_data[nested]
            entries = list(cell_data.values()) if nested else [cell_data]

            for entry in entries:
                counted_spikes = np.asarray(entry["counted_spikes"], dtype=float)
                psth_hz = np.asarray(entry["psth"], dtype=float)
                if trim_bins is not None:
                    counted_spikes = counted_spikes[:, :trim_bins]
                    psth_hz = psth_hz[:trim_bins]
                psth_counts = psth_hz * bin_size_s
                residual = counted_spikes - psth_counts[None, :]

                entry_spikes = counted_spikes.sum()
                entry_bins = counted_spikes.size
                pooled_total_spikes += entry_spikes
                pooled_total_bins += entry_bins

                n_trials, n_bins = residual.shape
                seg = min(nperseg or n_bins, n_bins)
                if seg < 2:
                    continue
                noverlap = seg // 2

                trial_spectra, freqs_entry = [], None
                for i in range(n_trials):
                    f, Pxx = welch(residual[i], fs=fs, nperseg=seg, noverlap=noverlap,
                                   detrend='constant', scaling='density')
                    if freqs_entry is None:
                        freqs_entry = f
                    trial_spectra.append(Pxx)
                if not trial_spectra:
                    continue

                Pxx_entry_raw = np.mean(trial_spectra, axis=0)
                entry_mean_fr = entry_spikes / (entry_bins * bin_size_s) if entry_bins > 0 else np.nan
                Pxx_entry_norm = Pxx_entry_raw / entry_mean_fr if entry_mean_fr > 0 else Pxx_entry_raw

                entry_freqs.append(freqs_entry)
                entry_pxx_norm.append(Pxx_entry_norm)

        if not complete or not entry_pxx_norm:
            continue

        ref_freqs = entry_freqs[0]
        pxx_stack = [entry_pxx_norm[0]]
        for f_entry, p_entry in zip(entry_freqs[1:], entry_pxx_norm[1:]):
            pxx_stack.append(p_entry if np.array_equal(f_entry, ref_freqs)
                              else np.interp(ref_freqs, f_entry, p_entry))
        Pxx_norm = np.mean(pxx_stack, axis=0)

        mean_fr_hz = pooled_total_spikes / (pooled_total_bins * bin_size_s) if pooled_total_bins > 0 else np.nan

        results[cid] = {"freqs_Hz": ref_freqs, "Pxx": Pxx_norm, "mean_fr_hz": mean_fr_hz}

    return results


def average_pooled_noise_psd(pooled_results):
    """Averages a compute_pooled_noise_psd() result ACROSS CELLS into a single curve. Interpolates each cell's Pxx onto the first valid cell's frequency grid before averaging.

    Returns (freqs_Hz, Pxx_mean), both empty arrays if no cell has data.
    """
    valid = [res for res in pooled_results.values() if res["freqs_Hz"].size > 0]
    if not valid:
        return np.array([]), np.array([])

    ref_freqs = valid[0]["freqs_Hz"]
    Pxx_stack = [valid[0]["Pxx"]]
    for res in valid[1:]:
        Pxx_stack.append(np.interp(ref_freqs, res["freqs_Hz"], res["Pxx"]))

    return ref_freqs, np.mean(Pxx_stack, axis=0)


def compute_noise_psd_from_stimulus1(cids, stimulus1_recordings, stimulus1_responses_folder,
                                  bin_size_ms=25.0, nperseg=None):
    """Stimulus1-specific call into compute_noise_psd_from_responses: pkls are flat (f"{rec_name}_extracted_responses.pkl", one condition per recording), as produced by 01_Stimulus1_analysis.ipynb.
    """
    get_out_fp = lambda folder, rec: os.path.join(folder, f"{rec}_extracted_responses.pkl")
    return compute_noise_psd_from_responses(cids, stimulus1_recordings, stimulus1_responses_folder, get_out_fp,
            bin_size_ms=bin_size_ms, nested=False, nperseg=nperseg)


def _noise_source_pkl_mtime(recordings, responses_folder, get_out_fp):
    mtimes = [os.path.getmtime(fp) for fp in
              (get_out_fp(responses_folder, rec) for rec in recordings) if os.path.exists(fp)]
    return max(mtimes) if mtimes else -1.0


def load_or_compute_noise_psd(cids, stim_recordings, stimulus1_recordings, stimulus1_responses_folder,
                               extra_noise_sources, cache_path,
                               bin_size_ms=25.0, nperseg=None, force_recompute=False):
    """Cached wrapper around compute_noise_psd_from_stimulus1 + compute_noise_psd_from_responses, pooled into {rec_name: {cid: {...}}} across allstim_recordings..

    nperseg: passed through to both internal calls (capped internally at each trial's own bin count if smaller). Left as None, each stimulus type falls back to its own trial length in bins, so Stimulus1/Stimulus2/Stimulus3 etc. end up on different frequency grids (different Δf = fs/nperseg) -- pass a shared value (e.g. matching whatever nperseg the spont-vs-noise comparison uses) to put every source on the same grid.

    The cache is a pkl holding {"cids": [...], "nperseg": ..., "bin_size_ms": ..., "psd_results_noise_by_rec": {...}}. It's reused only if the requested cid set, nperseg, and bin_size_ms all match exactly, and the cache file is newer than every source response pkl (stimulus1 + each extra_noise_sources entry) that feeds it -- so regenerating any upstream _responses_25ms_bin pkl invalidates it automatically.

    force_recompute=True bypasses the cache unconditionally (and overwrites it).
    """
    latest_source_mtime = _noise_source_pkl_mtime(
        stimulus1_recordings, stimulus1_responses_folder,
        lambda folder, rec: os.path.join(folder, f"{rec}_extracted_responses.pkl"))
    for source in extra_noise_sources:
        latest_source_mtime = max(latest_source_mtime,
            _noise_source_pkl_mtime(source["recordings"], source["responses_folder"], source["get_out_fp"]))

    if not force_recompute and os.path.exists(cache_path):
        cache_mtime = os.path.getmtime(cache_path)
        if cache_mtime >= latest_source_mtime:
            cached = load_dict(cache_path)
            if (set(cached.get("cids", [])) == set(cids)
                    and cached.get("nperseg") == nperseg
                    and cached.get("bin_size_ms") == bin_size_ms):
                return cached["psd_results_noise_by_rec"]

    psd_results_noise_by_rec = {rec: {} for rec in stim_recordings}

    stimulus1_noise_psd = compute_noise_psd_from_stimulus1(
        cids, stimulus1_recordings, stimulus1_responses_folder, bin_size_ms=bin_size_ms, nperseg=nperseg)
    for rec_name, cid_results in stimulus1_noise_psd.items():
        for cid, res in cid_results.items():
            psd_results_noise_by_rec[rec_name][cid] = {
                "freqs_Hz": res["freqs_Hz"], "Pxx": res["Pxx"],
                "Pxx_raw": res["Pxx_raw"], "mean_fr_hz": res["mean_fr_hz"],
            }

    for source in tqdm(extra_noise_sources, desc="Computing superimposed-noise PSD per source"):
        source_noise_psd = compute_noise_psd_from_responses(
            cids, source["recordings"], source["responses_folder"], source["get_out_fp"],
            bin_size_ms=source["bin_size_ms"], nested=source["nested"], nperseg=nperseg,
            trial_bins_by_rec=source["trial_bins_by_rec"],
        )
        for rec_name, cid_results in source_noise_psd.items():
            for cid, res in cid_results.items():
                psd_results_noise_by_rec[rec_name][cid] = {
                    "freqs_Hz": res["freqs_Hz"], "Pxx": res["Pxx"],
                    "Pxx_raw": res["Pxx_raw"], "mean_fr_hz": res["mean_fr_hz"],
                }

    save_pkl({"cids": list(cids), "nperseg": nperseg, "bin_size_ms": bin_size_ms,
              "psd_results_noise_by_rec": psd_results_noise_by_rec}, cache_path)
    return psd_results_noise_by_rec


# colours of the lines in noise only PSD for cell cards
# NOISE_PSD_COLORS = ['#009392', # Stimulus1 1
#                     '#39B1B5', # Stimulus1 2
#                     '#9CCB86', # Stimulus1 3
#                     '#E9E29C', # Stimulus4
#                     '#EEB479', # Stimulus5
#                     '#E88471', # Stimulus6
#                     '#CF597E', # Stimulus3
#                     '#A65C85', # Stimulus2 1
#                     '#5C2751'] # Stimulus2 2
# NOISE_PSD_COLORS = ['#3349b8', # 1
#                     '#b83366', # 2
#                     '#47b833', # 3
#                     '#E9E29C', # 4
#                     '#EEB479', # 5
#                     '#E88471', # 6
#                     '#A65C85', # 7
#                     '#39B1B5', # 8
#                     '#5C2751'] # 9
NOISE_PSD_COLORS = ['#b83366', # 1
                    '#b83366', # 2
                    '#b83366', # 3
                    '#b83366', # 4
                    '#b83366', # 5
                    '#b83366', # 6
                    '#b83366', # 7
                    '#b83366', # 8
                    '#b83366'] # 9

def assign_noise_psd_colors(recordings):
    """Positional colour assignment for a list of recordings: draws from NOISE_PSD_COLORS in order."""
    n_recs = max(len(recordings), 1)
    if n_recs <= len(NOISE_PSD_COLORS):
        return list(NOISE_PSD_COLORS[:n_recs])
    return list(plt.cm.viridis(np.linspace(0.15, 0.85, n_recs)))


def plot_noise_psd_ax(ax, noise_psd_by_rec, stimulus_recordings, labels=None, max_freq_hz=20.0, title="Noise-only PSD (PSTH-subtracted)", y_scale=1.0):
    """Overlay per-rec noise-only PSDs on one axes, one line per rec across all stim sources (e.g. per condition, or per stimulus type), labelled w each recording's mean firing rate since this PSD's scale is FR-dependent by construction.

    Colours come from assign_noise_psd_colors, assigned positionally in the order recordings are passed in (i.e. stim-recordings order).

    y_scale: multiplier applied to every plotted Pxx value, so the caller can display e.g. PSD x10^5 by passing y_scale=1e5 and labelling the axis accordingly. Default 1.0 leaves values unscaled.
    """
    labels = labels or {rec: rec for rec in stimulus_recordings}
    colors = assign_noise_psd_colors(stimulus_recordings)

    any_data = False
    for color, rec_name in zip(colors, stimulus_recordings):
        res = noise_psd_by_rec.get(rec_name)
        if res is None or res["freqs_Hz"].size == 0:
            continue
        any_data = True
        mask = res["freqs_Hz"] <= max_freq_hz
        line_label = f'{labels.get(rec_name, rec_name)} (FR={res["mean_fr_hz"]:.1f} Hz)'
        ax.plot(res["freqs_Hz"][mask], res["Pxx"][mask] * y_scale, lw=1.2, color=color, label=line_label)

    if not any_data:
        ax.text(0.5, 0.5, "Insufficient data", ha='center', va='center', transform=ax.transAxes, fontsize=12)

    ax.set_xlim(0, max_freq_hz)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Frequency (Hz)", fontsize=12)
    ylabel = r"PSD"
    if y_scale != 1.0:
        exponent = int(round(np.log10(y_scale)))
        ylabel = rf"Power"
    ax.set_ylabel(ylabel, fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=11, loc='center right', frameon=True, facecolor='white', edgecolor='none', framealpha=0.75)
    ax.set_title(title, fontsize=14, weight="bold")


def _smooth_hz_to_n_bins(freqs, smooth_hz):
    """Converts a smoothing bandwidth (Hz) into a bin count for _smooth_psd_curve, using freqs' own resolution -- needed here because different noise-PSD curves can have different nperseg/frequency resolution."""
    if not smooth_hz or freqs.size < 2:
        return None
    freq_res_hz = freqs[1] - freqs[0]
    if freq_res_hz <= 0:
        return None
    return max(1, int(round(smooth_hz / freq_res_hz)))


def plot_population_noise_psd_ax(ax, noise_psd_by_rec, recordings, labels=None, max_freq_hz=20.0, cell_alpha=0.06, mean_alpha=1.0, show_cell_lines=True, show_stim_mean_lines = True, show_n=True, smooth_hz=0.0, title="Population noise-only PSD (PSTH-subtracted)"):
    """One mean curve per stim rec, averaged across cid's. Optional: thin per-cell traces behind each mean.

    Colors come from assign_noise_psd_colors so rec keeps same color across cell cards & this fig.

    smooth_hz: boxcar moving-average bandwidth (Hz) applied to each finished mean curve (via _smooth_psd_curve) -- purely visual. 0.0 (default)
    = no smoothing."""
    labels = labels or {rec: rec for rec in recordings}
    colors = assign_noise_psd_colors(recordings)

    any_data = False
    for color, rec_name in zip(colors, recordings):
        cid_results = noise_psd_by_rec.get(rec_name, {})
        valid = {cid: res for cid, res in cid_results.items()
                 if res.get("freqs_Hz") is not None and np.asarray(res["freqs_Hz"]).size > 0}
        if not valid:
            continue
        any_data = True

        freqs = next(iter(valid.values()))["freqs_Hz"]
        mask = freqs <= max_freq_hz
        psds = np.array([res["Pxx"][mask] for res in valid.values()])

        if show_cell_lines:
            for psd in psds:
                ax.plot(freqs[mask], psd, lw=0.5, alpha=cell_alpha, color=color, zorder=1)

        mean_psd = psds.mean(axis=0)
        mean_psd = _smooth_psd_curve(mean_psd, _smooth_hz_to_n_bins(freqs[mask], smooth_hz))
        if show_stim_mean_lines:
            line_label = labels.get(rec_name, rec_name)
            if show_n:
                line_label = f"{line_label} (n={len(valid)})"

            ax.plot(
                freqs[mask],
                mean_psd,
                lw=1.6,
                alpha=mean_alpha,
                color=color,
                label=line_label,
                zorder=3,
            )

    if not any_data:
        ax.text(0.5, 0.5, "Insufficient data", ha='center', va='center', transform=ax.transAxes, fontsize=12)

    ax.set_xlim(0, max_freq_hz)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Frequency (Hz)", fontsize=12)
    ax.set_ylabel(r"Power", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=10, frameon=False)
    ax.set_title(title, fontsize=14, weight="bold")


def plot_population_psd_spont_vs_noise(psd_results_spont, psd_results_noise_by_rec, cids, stim_recordings,
    out_path, labels=None, max_freq_hz=20.0, show_cell_lines=False,
    smooth_hz=0.0, stim_line_alpha=1.0, pooled_noise=None, pooled_label=None,
    title="spontaneous vs. superimposed noise", dpi=150,
    show_stim_lines = True):
    """Population-level version of per-cell 'whole-signal PSD' panel in pop mean spont PSD (dashed black) alongside plot_population_noise_psd_ax's per-stim-type mean noise-floor curves (one line per stim recording, same colours as the cell cards via assign_noise_psd_colors), all restricted to `cids`.

    smooth_hz: boxcar moving-average bandwidth (Hz) applied to every mean curve here (spontaneous, per-recording noise, and pooled overlay. 0.0 (default) = no smoothing.
    stim_line_alpha: opacity of per-rec colored noise lines only
    pooled_noise: optional (freqs_Hz, Pxx) tuple -- e.g. from compute_pooled_noise_psd() averaged across cells via average_pooled_noise_psd() -- drawn as a solid black line, distinct from the dashed black spontaneous line.

    Saves the figure to out_path.
    """
    fig, ax = plt.subplots(figsize=(5,3.5)) # orig 6, 4.5

    ref_cid = next((cid for cid in cids if cid in psd_results_spont), None)
    if ref_cid is not None:
        freqs = psd_results_spont[ref_cid]["freqs_Hz"]
        mask = freqs <= max_freq_hz
        spont_psds = np.array([psd_results_spont[cid]["Pxx"][mask] for cid in cids
                               if cid in psd_results_spont and psd_results_spont[cid]["Pxx"].size > 0])
        if spont_psds.shape[0] > 0:
            spont_mean = spont_psds.mean(axis=0)
            spont_mean = _smooth_psd_curve(spont_mean, _smooth_hz_to_n_bins(freqs[mask], smooth_hz))
            ax.plot(freqs[mask], spont_mean, color="k", lw=1.6, ls="--", zorder=4,
                    label="Spontaneous")

    plot_population_noise_psd_ax(ax, psd_results_noise_by_rec, stim_recordings, labels=labels,
        max_freq_hz=max_freq_hz, show_cell_lines=show_cell_lines,
        mean_alpha=stim_line_alpha, smooth_hz=smooth_hz, show_n=False, title=title)

    if pooled_noise is not None:
        pooled_freqs, pooled_Pxx = pooled_noise
        pooled_freqs, pooled_Pxx = np.asarray(pooled_freqs), np.asarray(pooled_Pxx)
        if pooled_freqs.size:
            mask = pooled_freqs <= max_freq_hz
            pooled_plot = _smooth_psd_curve(pooled_Pxx[mask], _smooth_hz_to_n_bins(pooled_freqs[mask], smooth_hz))
            ax.plot(pooled_freqs[mask], pooled_plot, color="k", lw=2.2, ls="-", zorder=6,
                    label=pooled_label or "Superimposed noise (pooled)")
            ax.legend(fontsize=10, frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.show(fig)
    plt.close(fig)


def build_detailed_cell_card(
        cid, spont_data, stim_data,
        stimulus1_recordings, stimulus1_responses_folder,
        out_path, exp_id="",
        raster_segment_duration_s=30.0,
        stimulus1_bin_size_ms=10.0,
        stimulus1_labels=None,
        extra_noise_sources=None,
        noise_psd_window_s=None,
        psd_bin_size_ms=10.0, psd_nperseg=2048, psd_smooth_hz=0.0, psd_max_freq_hz=50.0,
        manual_f0_hz=None, n_harmonics=3, harmonic_band_frac=0.05,
        isi_max_ms=600.0, isi_n_bins=100,
        fr_trend_window_s=30.0,
        figsize=(16, 15)):
    """
    One cell card per cell:
      - Row 0 (spans both cols) — spontaneous raster + FR trace (concatenated spont recs)
      - Rows 1-2 left — full spont raster (all spont recs concatenated onto one timeline), folded into raster_segment_duration_s-long rows
      - Row 1 right — stimulation whole-signal ISI + thin line per indv stim rec, color-matched to that recording's line in row 3
      - Row 2 right — merged whole-signal PSD, plus the same per-recording overlay
      - Row 3 — noise-only PSD (PSTH-subtracted), one curve per stimulation recording

    - spont_data / stim_data: dicts returned by prepare_cell_card_group_data.
    - extra_noise_sources: optional list of dicts to pool additional stimulus types (Stimulus2, Stimulus3, Stimulus4, ...) into the same row-3 noise-PSD panel, one line per recording. 
    - noise_psd_window_s: Welch window length (seconds) for the row-3 noise-only PSD, converted to each source's nperseg via its own bin_size_ms (stimulus1_bin_size_ms for Stimulus1, each source's own "bin_size_ms" for extra_noise_sources) since they can differ. 
    - psd_smooth_hz: post-hoc smoothing bandwidth (Hz) for the row-2 whole-signal PSD (spont/stim main lines and the per-recording overlay lines alike): moving-average applied to the already-computed curve (converted to a bin count via the curve's own frequency resolution, fs_psd/psd_nperseg). 0.0 (default) = no smoothing.
    - isi_n_bins: number of histogram bins spanning [0, isi_max_ms] for the row-1 whole-signal ISI panel. Fewer bins = smoother/less noisy but coarser resolution; more bins = finer resolution but noisier.
    - manual_f0_hz: manually chosen fundamental frequency (Hz) for the row-2 whole-signal PSD panel
    """
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = gridspec.GridSpec(4, 2, height_ratios=[1.1, 1.0, 1.0, 1.0], width_ratios=[0.7, 1.3],
                           hspace=0.12, wspace=0.04, figure=fig)

    # --- Row 0: spontaneous raster + FR trace ---
    spont_recordings = spont_data["recordings"]
    spont_t0, spont_t1 = spont_data["t_start_s_dict"], spont_data["t_end_s_dict"]
    spont_epochs = spont_data["epoch_labels"]

    sub_gs = gs[0, :].subgridspec(2, 1, height_ratios=[0.15, 1], hspace=0.05)
    ax_raster0 = fig.add_subplot(sub_gs[0])
    ax_fr0 = fig.add_subplot(sub_gs[1], sharex=ax_raster0)
    fr_series = _gather_fr_concat_series(spont_data["fr_results_by_rec"], cid, spont_recordings,
                                          spont_t0, spont_t1, trend_window_s=fr_trend_window_s)
    plot_fr_concat_ax(ax_raster0, ax_fr0, fr_series, spont_recordings, spont_t0, spont_t1,
                       spont_epochs, trend_window_s=fr_trend_window_s,
                       title="Spontaneous - raster & firing rate", label_rotation=0,
                       title_pad=18)

    # --- Rows 1-2 left: full spontaneous raster (prestim + every other dark recording
        # concatenated onto one timeline, folded into raster_segment_duration_s-long rows (actogram-style) so the whole combined recording's spiking pattern is visible in a single panel.
    ax_clip = fig.add_subplot(gs[1:3, 0])
    if fr_series is not None:
        spont_spikes_concat, spont_concat_duration = fr_series["spikes_all"], fr_series["total_duration"]
        spont_time_offsets = fr_series["time_offsets"]
        spont_rec_spans = [(spont_epochs[rec_name], spont_time_offsets[rec_name],
                            spont_time_offsets[rec_name] + (spont_t1[rec_name] - spont_t0[rec_name]))
                           for rec_name in spont_recordings]
    else:
        spont_spikes_concat, spont_concat_duration = np.array([]), 0.0
        spont_rec_spans = None

    plot_folded_raster_ax(ax_clip, spont_spikes_concat, 0.0, spont_concat_duration,
                          segment_duration_s=raster_segment_duration_s,
                          title=f"Spontaneous raster (total duration = {spont_concat_duration:.0f}s)",
                          rec_spans=spont_rec_spans)

    # --- Row 1 right: whole-signal ISI, stimulation vs. spontaneous overlay ---
    stim_spikes_all, stim_duration = _gather_concat_spike_times(stim_data, cid)
    stim_isi = compute_isi_percell(stim_spikes_all, 0.0, stim_duration)

    if fr_series is not None:
        spont_spikes_all, spont_duration = fr_series["spikes_all"], fr_series["total_duration"]
    else:
        spont_spikes_all, spont_duration = np.array([]), 0.0
    spont_isi = compute_isi_percell(spont_spikes_all, 0.0, spont_duration)

    # Noise-only PSD source data (needed up front so its per-recording colors can be reused for the individual-recording overlays on the ISI/PSD panels below). noise_psd_window_s (seconds) -> nperseg (samples) is source-specific since each source can have its own bin_size_ms; None propagates through as nperseg=None (whole-trial single segment, the original behavior).
    def _window_s_to_nperseg(bin_size_ms):
        return (None if noise_psd_window_s is None
                else max(2, int(round(noise_psd_window_s * 1000.0 / bin_size_ms))))

    stimulus1_nperseg = _window_s_to_nperseg(stimulus1_bin_size_ms)
    noise_psd_by_rec = {
        rec_name: cid_results[cid]
        for rec_name, cid_results in compute_noise_psd_from_stimulus1(
            [cid], stimulus1_recordings, stimulus1_responses_folder,
            bin_size_ms=stimulus1_bin_size_ms, nperseg=stimulus1_nperseg
        ).items()
    }
    all_noise_recordings = list(stimulus1_recordings)
    all_noise_labels = dict(stimulus1_labels or {})
    min_nyquist_hz = (1000.0 / stimulus1_bin_size_ms) / 2.0

    for source in (extra_noise_sources or []):
        src_bin_size_ms = source.get("bin_size_ms", 25.0)
        src_psd = {
            rec_name: cid_results[cid]
            for rec_name, cid_results in compute_noise_psd_from_responses(
                [cid], source["recordings"], source["responses_folder"], source["get_out_fp"],
                bin_size_ms=src_bin_size_ms, nested=source.get("nested", True),
                nperseg=_window_s_to_nperseg(src_bin_size_ms),
                trial_bins_by_rec=source.get("trial_bins_by_rec")
            ).items()
        }
        noise_psd_by_rec.update(src_psd)
        all_noise_recordings += list(source["recordings"])
        all_noise_labels.update(source.get("labels", {}))
        min_nyquist_hz = min(min_nyquist_hz, (1000.0 / src_bin_size_ms) / 2.0)

    # psd_smooth_hz -> post-hoc moving-average bin count, applied to PSD curves below (frequency resolution = fs_psd/psd_nperseg). This does NOT touch the Welch nperseg itself -- it only smooths visual jitter along the finished curve, so peak height is preserved.
    psd_freq_resolution_hz = (1000.0 / psd_bin_size_ms) / psd_nperseg
    psd_smooth_n_bins = (None if not psd_smooth_hz
                         else max(1, int(round(psd_smooth_hz / psd_freq_resolution_hz))))

    # Individual stimulation recordings, color-matched (via assign_noise_psd_colors) to their line in the row-3 noise-only PSD panel, so the same recording carries the same color in both places.
    rec_colors = dict(zip(all_noise_recordings, assign_noise_psd_colors(all_noise_recordings)))
    extra_isi, extra_psd = [], []
    for rec_name in all_noise_recordings:
        rec_spk = stim_data["spikes_by_rec"].get(rec_name, {}).get(cid, np.array([]))
        rec_t0 = stim_data["t_start_s_dict"].get(rec_name)
        rec_t1 = stim_data["t_end_s_dict"].get(rec_name)
        if rec_t0 is None or rec_t1 is None:
            continue
        color = rec_colors[rec_name]
        extra_isi.append({"isi": compute_isi_percell(rec_spk, rec_t0, rec_t1), "color": color})

        rec_freqs, rec_Pxx = compute_psd(rec_spk, rec_t0, rec_t1,
                                         psd_bin_size_ms=psd_bin_size_ms, nperseg=psd_nperseg)
        rec_duration = rec_t1 - rec_t0
        rec_mean_fr = rec_spk.size / rec_duration if rec_duration > 0 else np.nan
        rec_Pxx_norm = (rec_Pxx / rec_mean_fr
                        if (rec_Pxx.size and rec_mean_fr and rec_mean_fr > 0) else rec_Pxx)
        rec_Pxx_norm = _smooth_psd_curve(rec_Pxx_norm, psd_smooth_n_bins)
        extra_psd.append({"freqs_Hz": rec_freqs, "Pxx": rec_Pxx_norm, "color": color})

    ax_stim_isi = fig.add_subplot(gs[1, 1])
    plot_isi_ax(ax_stim_isi, stim_isi, max_isi_ms=isi_max_ms, n_bins=isi_n_bins,
                spont_isi=spont_isi, main_label="Stimulation", spont_label="Spontaneous",
                extra_isi=extra_isi, y_scale=1e3)
    ax_stim_isi.set_xlabel("ISI (ms)", fontsize=12)
    ax_stim_isi.set_ylabel(r"Density (×10$^3$)", fontsize=12)
    ax_stim_isi.set_title("Whole-signal ISI — spontaneous vs. stimulation", fontsize=14, weight="bold")

    # --- Row 2 right: merged whole-signal PSD (spontaneous vs. stimulation), w the stim derived noise floor (residual after PSTH subtraction) overlaid as a 3rd ref line ---
    spont_freqs, spont_Pxx = compute_psd(spont_spikes_all, 0.0, spont_duration,
                    psd_bin_size_ms=psd_bin_size_ms, nperseg=psd_nperseg)
    spont_mean_fr = spont_spikes_all.size / spont_duration if spont_duration > 0 else np.nan
    spont_Pxx_norm = (spont_Pxx / spont_mean_fr
                      if (spont_Pxx.size and spont_mean_fr and spont_mean_fr > 0) else spont_Pxx)
    spont_Pxx_norm = _smooth_psd_curve(spont_Pxx_norm, psd_smooth_n_bins)

    stim_freqs, stim_Pxx = compute_psd(stim_spikes_all, 0.0, stim_duration,
                                       psd_bin_size_ms=psd_bin_size_ms, nperseg=psd_nperseg)
    stim_mean_fr = stim_spikes_all.size / stim_duration if stim_duration > 0 else np.nan
    stim_Pxx_norm = (stim_Pxx / stim_mean_fr
                     if (stim_Pxx.size and stim_mean_fr and stim_mean_fr > 0) else stim_Pxx)
    stim_Pxx_norm = _smooth_psd_curve(stim_Pxx_norm, psd_smooth_n_bins)

    ax_psd = fig.add_subplot(gs[2, 1])
    plot_psd_overlay_ax(ax_psd, spont_freqs, spont_Pxx_norm, stim_freqs, stim_Pxx_norm,
                        f0_hz=manual_f0_hz, n_harmonics=n_harmonics,
                        harmonic_band_frac=harmonic_band_frac,
                        max_freq_hz=psd_max_freq_hz,
                        title="Whole-signal PSD — spontaneous vs. stimulation",
                        extra_psd=extra_psd, y_scale=1e5)

    # --- Row 3: noise-only PSD (PSTH-subtracted), one line per recording ---
    ax_noise = fig.add_subplot(gs[3, :])
    plot_noise_psd_ax(ax_noise, noise_psd_by_rec, all_noise_recordings, labels=all_noise_labels,
                      max_freq_hz=min(psd_max_freq_hz, min_nyquist_hz), y_scale=1e5)

    # General figure:
    title = f"Cell {cid}"
    fig.suptitle(title, fontsize=16, weight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

# ------------------------------------
# SCATTERPLOT
# ------------------------------------

# Per-stim-kind cached-response file layout, for every stimulus type that has repeated-trial responses already extracted by its own 0X_*_analysis.ipynb notebook into {experiment.get_analysis_folder()}/{subfolder}/.
# nested=False: extracted[cid]["counted_spikes"] directly (one condition).
# nested=True: extracted[cid][condition_id]["counted_spikes"] (multiple conditions).
# nested="single_seq_data": extracted[cid]["single_seq_data"][condition_id]["counted_spikes"].
STIM_RESPONSE_CONFIG = {
    "stimulus1": dict(
        prefix="Stimulus1",
        filename=lambda rec: f"{rec}_extracted_responses.pkl",
        nested=False,
    ),
    "stimulus2": dict(
        prefix="Stimulus2",
        filename=lambda rec: f"{rec}_Stimulus2_rep_extracted_responses.pkl",
        nested=False,
    ),
    "stimulus4": dict(
        prefix="Stimulus4",
        filename=lambda rec: f"{rec}_responses_to_stimulus4_seq.pkl",
        nested=True,
    ),
    "stimulus3": dict(
        prefix="Stimulus3",
        filename=lambda rec: f"{rec}_responses_to_seq.pkl",
        nested=True,
    ),
    "stimulus5": dict(
        prefix="Stimulus5",
        filename=lambda rec: f"{rec}_responses.pkl",
        nested="single_seq_data",
    ),
    "stimulus6": dict(
        prefix="Stimulus6",
        filename=lambda rec: f"{rec}_responses.pkl",
        nested="single_seq_data",
    ),
}


def load_stim_counted_spikes(experiment, stim_rec, cids, stim_kind, bin_ms=10):
    """Loads cached counted-spikes responses for stim_rec and restricts them to cids. Returns counted_spikes_lists, one array per condition (nested stim kinds) or a single-element list (non-nested, e.g. "stimulus1").
    """
    cfg = STIM_RESPONSE_CONFIG[stim_kind]
    responses_folder = os.path.join(experiment.get_analysis_folder(), f"{cfg['prefix']}_responses_{bin_ms}ms_bin")
    responses_fp = os.path.join(responses_folder, cfg["filename"](stim_rec))
    extracted = load_dict(responses_fp)

    nested = cfg["nested"]
    counted_spikes_lists = {}
    for cid in cids:
        if cid not in extracted:
            continue
        cell_data = extracted[cid]
        if isinstance(nested, str):
            cell_data = cell_data[nested]
        entries = list(cell_data.values()) if nested else [cell_data]
        counted_spikes_lists[cid] = [np.asarray(e["counted_spikes"], dtype=float) for e in entries]

    return counted_spikes_lists


def get_stim_repetition_length_s(experiment, stim_rec, stim_kind, bin_size_s):
    """Duration (s) of a single rep/trial of stim_rec, read off the same cached extracted-response file (and bin grid) that load_stim_counted_spikes() uses. For stim kinds w multiple conditions (nested), takes first condition's length.
    -- fine as long as conditions share a common trial duration."""
    cfg = STIM_RESPONSE_CONFIG[stim_kind]
    bin_ms = int(round(bin_size_s * 1000))
    responses_folder = os.path.join(experiment.get_analysis_folder(), f"{cfg['prefix']}_responses_{bin_ms}ms_bin")
    responses_fp = os.path.join(responses_folder, cfg["filename"](stim_rec))
    extracted = load_dict(responses_fp)

    nested = cfg["nested"]
    example_cid = next(iter(extracted))
    cell_data = extracted[example_cid]
    if isinstance(nested, str):
        cell_data = cell_data[nested]
    example_entry = next(iter(cell_data.values())) if nested else cell_data
    n_bins = np.asarray(example_entry["counted_spikes"]).shape[-1]
    return n_bins * bin_size_s


# substring (matched against rec_name) -> STIM_RESPONSE_CONFIG key, for every stim kind
# (extends _DEFAULT_NOISE_SOURCE_KINDS with stimulus1, so any stim recording can be classified).
_STIM_KIND_SUBSTRINGS = {"Stimulus1": "stimulus1", **_DEFAULT_NOISE_SOURCE_KINDS}


def infer_stim_kind(rec_name):
    """Infers a STIM_RESPONSE_CONFIG key (stimulus1 ... stimulus6) from rec_name by substring match (e.g. 'Stimulus2' -> 'stimulus2'), so future exp's don't need manual config -> as long as naming conventions are kept consistent. Raises if no substring matches, or if more than one distinct kind matches (ambiguous)."""
    matches = {kind for substring, kind in _STIM_KIND_SUBSTRINGS.items() if substring in rec_name}
    if not matches:
        raise ValueError(f"Could not infer stim_kind for recording '{rec_name}' -- add its substring "
                          f"to _STIM_KIND_SUBSTRINGS or pass stim_kind explicitly.")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous stim_kind for recording '{rec_name}': matched {matches}")
    return next(iter(matches))


# stim_kind -> nice display name
STIM_KIND_DISPLAY_NAMES = {
    "stimulus1": "Stimulus1",
    "stimulus2": "Stimulus2",
    "stimulus3": "Stimulus3",
    "stimulus4": "Stimulus4",
    "stimulus5": "Stimulus5",
    "stimulus6": "Stimulus6",
}


def make_stim_display_labels(recordings):
    """Nice per-recording labels via infer_stim_kind + STIM_KIND_DISPLAY_NAMES (e.g. 'stimulus3' -> 'Stimulus3'), numbered ' 1', ' 2', ... when a kind repeats within `recordings`."""
    kinds = {rec_name: infer_stim_kind(rec_name) for rec_name in recordings}
    counts = {}
    for k in kinds.values():
        counts[k] = counts.get(k, 0) + 1
    seen = {}
    labels = {}
    for rec_name in recordings:
        k = kinds[rec_name]
        base = STIM_KIND_DISPLAY_NAMES.get(k, rec_name)
        if counts[k] > 1:
            seen[k] = seen.get(k, 0) + 1
            labels[rec_name] = f"{base} {seen[k]}"
        else:
            labels[rec_name] = base
    return labels


def find_paired_spont_recording(stim_rec, all_recording_names, spont_recordings):
    """Finds nearest earlier recording (by position in the experiment's full recording order) in spont_recordings -- i.e. the darkness/spontaneous period immediately preceding stim_rec chronologically. Returns None if no such recording exists."""
    idx = all_recording_names.index(stim_rec)
    spont_set = set(spont_recordings)
    for name in reversed(all_recording_names[:idx]):
        if name in spont_set:
            return name
    return None


# ------------------------------------
# Scatter / Fano-style mean-variance analysis
# ------------------------------------

def compute_mean_var_across_reps(count_matrix):
    return {
        "mean_rep": count_matrix.mean(axis=0),
        "var_rep": count_matrix.var(axis=0, ddof=1),
    }


def compute_chunked_subbin_counts(spike_times, t_start_s, t_end_s, chunk_s, bin_size_s=0.01):
    """Splits [t_start_s, t_end_s) into non-overlapping chunk_s-long chunks (reps), then bins each chunk into bin_size_s sub-bins. Returns a (n_chunks, n_bins_per_chunk) spike-count matrix."""
    spikes = np.asarray(spike_times, dtype=float)
    n_chunks = int((t_end_s - t_start_s) // chunk_s)
    n_bins_per_chunk = int(round(chunk_s / bin_size_s))
    counts = np.zeros((n_chunks, n_bins_per_chunk))
    for c in range(n_chunks):
        chunk_start = t_start_s + c * chunk_s
        bin_edges = chunk_start + np.arange(n_bins_per_chunk + 1) * bin_size_s
        counts[c], _ = np.histogram(spikes, bins=bin_edges)
    return counts


def compute_chunked_mean_var_all_cells(spikes_by_cell, cids, t_start_s, t_end_s, chunk_s_by_cid, bin_size_s=0.01):
    results = {}
    for cid in cids:
        counts = compute_chunked_subbin_counts(
            spikes_by_cell[cid], t_start_s, t_end_s, chunk_s_by_cid[cid], bin_size_s=bin_size_s,
        )
        results[cid] = {**compute_mean_var_across_reps(counts), "n_chunks": counts.shape[0]}
    return results


def compute_mean_var_all_cells_multi(counted_spikes_lists_by_cid):
    """Same as compute_chunked_mean_var_all_cells, but for stim recordings whose trial-by-trial counts are already extracted per condition (see load_stim_counted_spikes) -- one count matrix per condition, concatenated across conditions per cell."""
    results = {}
    for cid, count_matrices in counted_spikes_lists_by_cid.items():
        per_condition = [compute_mean_var_across_reps(m) for m in count_matrices]
        results[cid] = {
            "mean_rep": np.concatenate([r["mean_rep"] for r in per_condition]),
            "var_rep": np.concatenate([r["var_rep"] for r in per_condition]),
        }
    return results


def compute_binned_average(x, y, bin_width, x_max=None, min_count_per_bin=3):
    """Digitize x into bins of width bin_width, then average x and y within each bin. Bins w >  min_count_per_bin points dropped (too noisy).
    Also returns the std of y within each bin, for error bars."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x_max is None:
        x_max = x.max()
    bin_edges = np.arange(0, x_max + bin_width, bin_width)
    bin_idx = np.digitize(x, bin_edges) - 1
    n_bins = len(bin_edges) - 1

    bin_x_avg, bin_y_avg, bin_y_std = [], [], []
    for b in range(n_bins):
        in_bin = bin_idx == b
        if in_bin.sum() >= min_count_per_bin:
            bin_x_avg.append(x[in_bin].mean())
            bin_y_avg.append(y[in_bin].mean())
            bin_y_std.append(y[in_bin].std(ddof=1))
    return np.array(bin_x_avg), np.array(bin_y_avg), np.array(bin_y_std)


def plot_avg_line_with_halo(ax, x, y, yerr, color, halo_width, label, marker="o", markersize=3, linewidth=2, capsize=2, elinewidth=1):
    """Draws connecting with white halo behind, then the markers + error bars on top with no halo, so only line pops"""
    line, = ax.plot(x, y, color=color, linewidth=linewidth, zorder=2)
    line.set_path_effects([patheffects.Stroke(linewidth=linewidth + halo_width, foreground="white"), patheffects.Normal()])
    ax.errorbar(x, y, yerr=yerr, color=color, linestyle="none", marker=marker, markersize=markersize,
                capsize=capsize, elinewidth=elinewidth, zorder=3, label=label)


def plot_mean_var_scatter_grid(pairs_data, bin_size_s, out_fp, avg_bin_width=0.3, min_count_per_bin=3,
    axis_max=None, halo_width=1.5):
    """Same as plot_mean_var_scatter but multiple spont/stim pairs in one fig, so one legend & single set of axis labels. 
    pairs_data: list of dicts with keys spont_mean, spont_var, stim_mean, stim_var, spont_label, stim_label."""
    bin_ms = int(round(bin_size_s * 1000))
    n = len(pairs_data)

    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3.5))
    axes = np.atleast_1d(axes)

    legend_ax = axes[0]
    for ax, p in zip(axes, pairs_data):
        if "dark 2" in p["spont_label"].lower() and "stimulus1" in p["stim_label"].lower():
            legend_ax = ax

    for ax, p in zip(axes, pairs_data):
        spont_mean, spont_var = p["spont_mean"], p["spont_var"]
        stim_mean, stim_var = p["stim_mean"], p["stim_var"]
        spont_mean_disp = np.clip(spont_mean, 0, axis_max)
        stim_mean_disp = np.clip(stim_mean, 0, axis_max)
        x_lim = axis_max if axis_max is not None else max(spont_mean_disp.max(), stim_mean_disp.max())
        poisson_lim = max(x_lim, spont_var.max(), stim_var.max())

        ax.scatter(stim_mean_disp, stim_var, s=8, alpha=0.2, color="blue", label="Stimulation")
        ax.scatter(spont_mean_disp, spont_var, s=8, alpha=0.2, color="red", label="Darkness")

        stim_bin_x, stim_bin_y, stim_bin_std = compute_binned_average(stim_mean, stim_var, avg_bin_width, min_count_per_bin=min_count_per_bin)
        plot_avg_line_with_halo(ax, stim_bin_x, stim_bin_y, stim_bin_std, "#1a236e", halo_width, "Stimulation avg")

        spont_bin_x, spont_bin_y, spont_bin_std = compute_binned_average(spont_mean, spont_var, avg_bin_width, min_count_per_bin=min_count_per_bin)
        plot_avg_line_with_halo(ax, spont_bin_x, spont_bin_y, spont_bin_std, "#80001a", halo_width, "Darkness avg")

        ax.plot([0, poisson_lim], [0, poisson_lim], color="k", linestyle="--", linewidth=1, label="Poisson")

        spont_label_disp = p['spont_label'].replace('_', ' ').capitalize().rstrip('0123456789').strip()
        ax.set_title(f"{spont_label_disp} vs {p['stim_label']}", 
                     #fontweight="bold", 
                     fontsize=12)
        ax.set_xlim(0, x_lim)
        ax.set_ylim(0, poisson_lim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Variance of spike count")
    fig.supxlabel(f"Mean spike count")

    handles, labels = axes[0].get_legend_handles_labels()
    legend_ax.legend(handles, labels, loc="upper left", fontsize=8, frameon=False)

    plt.tight_layout()
    fig.savefig(out_fp, dpi=600, bbox_inches="tight")
    plt.show()
    plt.close(fig)


# ------------------------------------
# Spike-count stationarity (chunk length selection)
# ------------------------------------


