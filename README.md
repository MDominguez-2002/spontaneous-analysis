# Spontaneous activity analysis of retinal cells

Retinal cells keep firing even in complete darkness. This project characterizes that spontaneous, noisy activity, then asks how it compares with the noise that remains while the retina is being stimulated with light.

It works in two steps:

1. **Characterize activity in darkness.** Measure the rhythm, timing and variability of each cell's firing, and how these change across a series of recordings in darkness.
2. **Compare it with noise during light stimulation.** Each stimulus is repeated many times. The average response across repeats (the PSTH, or peri-stimulus time histogram) is an estimate of the signal. Subtracting it from every repeat leaves the trial-to-trial noise, called **superimposed noise** here, which is compared with the activity recorded in darkness.

The analysis starts from data that has **already been spike sorted**: spike times grouped by cell. 

## Files

| File | Contents |
|---|---|
| `00_ExperimentSetup.ipynb` | Imports, experiment/recording selection, data extraction. Run automatically by the notebooks below. |
| `01_PowerSpectralDensity.ipynb` | PSD, oscillation index, fundamental frequency, population heatmap |
| `02_InterspikeIntervals.ipynb` | ISI and ISI oscillation index |
| `03_FanoFactorScatterplots.ipynb` | Mean vs. variance of spike counts, spontaneous vs. stimulation |
| `04_CellCards.ipynb` | Per-cell summary figures |
| `05_SNR.ipynb` | Signal-to-noise ratio for stimulation recordings |
| `08_OptionalAnalyses.ipynb` | Raster/firing rate, time-resolved PSD and ISI, autocorrelation — all off by default |
| `spont_utils.py` | The calculation and plotting functions used by the notebooks |

Stimulus names have been replaced with neutral labels (`Stimulus1` to `Stimulus6`).

## The analyses

Recordings in darkness are labelled `prestim` (the long baseline recording) and `dark_1`, `dark_2`, ... (the shorter recordings that follow). Changes are measured relative to `prestim`.

### Power spectral density (PSD)
Shows which frequencies dominate a cell's firing. A peak means the cell fires rhythmically at that frequency. Spikes are binned, the spectrum is estimated with Welch's method, and power is divided by the cell's mean firing rate so that cells can be compared. Results are plotted per cell, as a population average, and as a heatmap across recordings.

### Oscillation index (OI)
Summarizes how rhythmic a cell is as one number: the share of its spectral power that falls inside a chosen frequency band (3–5.5 Hz by default, relative to 0.5–30 Hz). The change from baseline (ΔOI) is tracked across recordings.

### Fundamental frequency
Finds the frequency of each cell's strongest spectral peak. A cell counts as oscillatory if the peak is at least 3 standard errors above the mean power in the search range (criterion from Winkelman et al., 2019).

### Interspike intervals (ISI)
Looks at the time between consecutive spikes, a second view of rhythm that does not rely on the spectrum. An ISI version of the oscillation index gives the fraction of intervals (up to 600 ms) that match the chosen frequency band.

### Superimposed noise
Subtracts the PSTH from each repeat of a stimulus and computes the PSD of what is left. This is compared with the PSD in darkness to see whether the spontaneous rhythm is still present during light stimulation.

### Mean vs. variance (Fano factor)
Compares the mean and variance of spike counts across repeats. Each stimulus recording is paired with the darkness recording just before it, which is cut into chunks of the same length as a stimulus repeat. Points on the `variance = mean` line match a Poisson process, points above it are more variable, and points below it are more regular.

### Signal-to-noise ratio (SNR)
Divides the variance of the average response (signal) by the variance of the trial-to-trial deviations from it (noise), per cell and stimulus.

### Cell cards
One summary figure per cell, combining its spike raster, firing rate, ISI, PSD and superimposed noise.

### Optional analyses
`08_OptionalAnalyses.ipynb` holds analyses switched on with `RUN_...` flags, off by default:

- **Raster and firing rate** over time
- **Time-resolved PSD and ISI**, showing whether a rhythm drifts or comes and goes
- **Autocorrelation**, a further measure of rhythm strength and frequency (slow to run)

### Statistics
Comparisons across recordings use a Friedman test, followed by Wilcoxon signed-rank tests with Holm–Bonferroni correction.

## Input data

No data is included. This section describes the expected format, so you can adapt your own recordings or generate synthetic ones.

### Recording names
The code uses recording names to decide how to treat each recording:

| Type | Name must contain | Example |
|---|---|---|
| Darkness, baseline | `SpontActivity` and `8min` or `5min` | `01_SpontActivity_8min` |
| Darkness, later recordings | `SpontActivity` and `2min` | `03_SpontActivity_2min` |
| Light stimulation | `Stimulus1` to `Stimulus6` | `02_Stimulus1` |

The number at the start gives the recording order.

### Spike times
For each recording, a dictionary of cell ID to spike times, in **seconds from the start of that recording**:

```python
{
    8:  np.array([0.013, 0.254, 0.497, ...]),
    11: np.array([0.102, 0.388, ...]),
}
```

### Stimulus responses
The noise, mean vs. variance and SNR analyses also need binned responses to repeated stimuli, with 25 ms bins. For each cell:

```python
{
    8: {
        "counted_spikes": np.ndarray,  # spike counts, shape (n_trials, n_bins)
        "psth": np.ndarray,            # mean firing rate in Hz, shape (n_bins,)
    },
}
```

Each recording is one pickle file inside the experiment's analysis folder. The three stimuli used in the notebook are:

| Stimulus | File | Structure |
|---|---|---|
| `Stimulus1` | `Stimulus1_responses_25ms_bin/{recording}_extracted_responses.pkl` | As above |
| `Stimulus2` | `Stimulus2_responses_25ms_bin/{recording}_Stimulus2_rep_extracted_responses.pkl` | As above |
| `Stimulus3` | `Stimulus3_responses_25ms_bin/{recording}_responses_to_seq.pkl` | One extra level: cell ID, then condition ID, then the dictionary above |

The layouts for all six are defined in `STIM_RESPONSE_CONFIG` in `spont_utils.py`.

Each stimulus recording also needs a `{recording}_triggers.pkl` file in the trigger folder. It holds a dictionary with a `"duration"` value in samples, which is divided by the trigger sampling rate to get seconds.

### Inclusion list (optional)
A CSV with the columns `cid`, `rec_name` and `include` (`yes` or `no`) that selects which cells to analyze in each recording. Set it in `INCLUSION_LIST_PATHS`, using your experiment ID as the key. Without a matching entry, all cells are used.

## Requirements

Python 3 with Jupyter and:

```
numpy
pandas
scipy
matplotlib
tqdm
```

### Code not included
The notebooks were written alongside a lab codebase that is not part of this repository. **They will not run until you provide replacements for these pieces:**

| Import | What it needs to do |
|---|---|
| `py_codes.experiments_setups.available_experiments()` | Return a collection of experiment objects, indexed by number |
| `modules.general_utils.load_dict(path)` | Load a pickled dictionary |
| `modules.response_utils.get_recording_spikes(rec_name, all_recs_spikes)` | Return the `{cell ID: spike times}` dictionary for one recording |

The setup cell also imports `py_codes.Experiment` and `stimuli_drive_fp`. The rest of the notebooks do not use `stimuli_drive_fp`.

An experiment object needs:

| Attribute or method | Meaning |
|---|---|
| `exp_id` | Experiment name |
| `recording_names` | All recording names, in order |
| `get_recording_names(indices)` | The recording names at those positions |
| `get_analysis_folder()` | Folder for results and stimulus responses |
| `neurons_file_fp` | Path to the pickled spike times for all recordings |
| `trigger_folder` | Folder containing the trigger files |
| `trigger_frequency` | Trigger sampling rate in Hz |
| `describe_exp()` | Print a summary of the experiment |

## Running the notebooks

1. Provide your data and the code listed above, and update the `sys.path.append(...)` line in `00_ExperimentSetup.ipynb`.
2. In `00_ExperimentSetup.ipynb`, choose the experiment (`exps[...]`) and the stimulus recordings (`STIM_RECORDING_INDICES`).
3. Run `01_PowerSpectralDensity.ipynb` and look for the main peak in the population PSD.
4. Set `OI_FREQ_MIN` and `OI_FREQ_MAX` (in `00_ExperimentSetup.ipynb`) to a band around that peak, then re-run.

Each numbered notebook after `00` starts with `%run ./00_ExperimentSetup.ipynb`, which re-runs setup and data extraction in that notebook's own kernel. They can be run independently and in any order after that, except `03_FanoFactorScatterplots.ipynb`, `04_CellCards.ipynb` and `05_SNR.ipynb`, which need the stimulus response data described below. Figures and result tables are saved in a `SpontActivity_Analysis` folder inside the experiment's analysis folder.

## Reference

Winkelman et al. (2019). Source of the criterion used to classify cells as oscillatory.
