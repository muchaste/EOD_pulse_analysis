"""
EOD Analysis Functions Module
Functions for EOD pulse detection, processing, and analysis.

"""

import numpy as np
import pandas as pd
import gc
import bisect
import datetime as dt
import audioio as aio
import matplotlib.pyplot as plt
import json
import os
from pathlib import Path
from scipy.signal import find_peaks, correlate, windows, find_peaks, butter, filtfilt, sosfiltfilt, iirnotch, hilbert
from scipy.interpolate import interp1d
from scipy import stats
from scipy.optimize import curve_fit
import glob
import mat73
from thunderfish import pulses
from thunderfish import harmonics as tf_harmonics
from thunderlab import powerspectrum as tl_powerspectrum
import matplotlib.cm as cm
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import LeaveOneOut

############################### Recording Loading ######################################

MAT_HEADER_MAGIC = b'MATLAB'


def load_shuttlebox_recording(fname, n_cols, gain, analog_start_col=1, n_analog_chans=4):
    """
    Load a shuttlebox EOD recording, transparently handling both known .bin file formats
    produced by the two Matlab logging scripts in lab/:

    - Raw flat binary (older, session-based DAQ toolbox script,
      background_logging_shuttlebox_4chan.m): a headerless dump of float64 samples,
      sample-interleaved as [time, ai0, ai1, ai2, ai3, digital_in] repeating per sample.
      Loaded via np.fromfile and reshaped to (n_samples, n_cols).
    - Matlab v7.3 / HDF5 container (newer, daq-interface script,
      background_logging_shuttlebox_4chan_Sarah.m): saved via save(..., "-v7.3"), which
      stores a 'data' variable containing the analog + digital channels (no leading
      time column). Loaded via mat73.loadmat.

    The two formats are told apart automatically from the file's header: every .mat file
    (including v7.3/HDF5-based ones) starts with a text descriptor beginning with the
    ASCII bytes b'MATLAB' (e.g. "MATLAB 7.3 MAT-file..."), followed by a 128-byte header
    before the actual HDF5 superblock begins - so the raw HDF5 magic signature is NOT at
    the start of the file and can't be used directly for detection. Checking for the
    leading b'MATLAB' text instead works for both formats.

    Parameters
    ----------
    fname : str
        Path to the .bin recording file (raw binary or HDF5/Matlab v7.3, despite the
        shared .bin extension).
    n_cols : int
        Number of columns (channels) per sample in the RAW BINARY format
        (n_analog_chans + n_digital_chans + 1 for the leading time column).
        Ignored for HDF5/Matlab v7.3 files, where only the 'data' variable is used.
    gain : float
        Amplifier gain; analog channel values are divided by this.
    analog_start_col : int, optional
        Column index of the first analog channel in the RAW BINARY format (default 1,
        i.e. one leading time column at index 0). Ignored for HDF5/Matlab v7.3 files.
    n_analog_chans : int, optional
        Number of analog channels to keep, in both formats (default 4).

    Returns
    -------
    pandas.DataFrame
        Gain-corrected analog channel data only, with `n_analog_chans` columns in a
        consistent column order regardless of source format.
    """
    with open(fname, 'rb') as f:
        header = f.read(128)

    if header[:len(MAT_HEADER_MAGIC)] == MAT_HEADER_MAGIC:
        data_dict = mat73.loadmat(fname)
        data_raw = pd.DataFrame(data_dict['data']).iloc[:, :n_analog_chans]
        del data_dict
    else:
        raw_flat = np.fromfile(fname, dtype=np.float64)
        n_rows = raw_flat.size // n_cols
        leftover = raw_flat.size % n_cols
        if leftover != 0:
            # Recording was likely stopped mid-sample, leaving a trailing partial row.
            # Drop it rather than failing the reshape.
            print(f"Warning: {fname} has {leftover} trailing values that don't form a "
                  f"complete row (out of {n_cols} columns); dropping the incomplete "
                  f"trailing row.")
            raw_flat = raw_flat[:n_rows * n_cols]
        raw = raw_flat.reshape(n_rows, n_cols)
        data_raw = pd.DataFrame(raw[:, analog_start_col:analog_start_col + n_analog_chans])
        del raw, raw_flat

    data_raw = data_raw / gain
    gc.collect()
    return data_raw


############################### Pulse Extraction ######################################

def bandpass_filter(data, rate, lowcut, highcut, order=4):
    """
    Apply a Butterworth bandpass filter to the data.

    Parameters:
    -----------
    data : 1-D array
        The input signal data
    rate : int
        Sampling rate of the data
    lowcut : float
        Low cutoff frequency in Hz
    highcut : float
        High cutoff frequency in Hz
    order : int
        Order of the Butterworth filter

    Returns:
    --------
    filtered_data : 1-D array
        The bandpass filtered signal
    """
    nyquist = 0.5 * rate
    low = lowcut / nyquist
    high = highcut / nyquist

    # second-order sections (not b,a) avoid numerical instability for narrow bands
    # at high sample rates (e.g. a ~25Hz band around 500Hz at 96kHz produces NaN with b,a)
    sos = butter(order, [low, high], btype='band', output='sos')
    filtered_data = sosfiltfilt(sos, data)

    return filtered_data

def unify_across_channels(peaks, troughs, pulse_widths, proximity_threshold=3):
    """
    Unify pulse detections across multiple channels, removing duplicates.

    Parameters:
    -----------
    peaks : list of arrays
        Peak indices for each channel
    troughs : list of arrays
        Trough indices for each channel
    pulse_widths : list of arrays
        Pulse widths for each channel
    proximity_threshold : int
        Pulses whose midpoints are at most this many samples after the last kept pulse
        are treated as duplicates. Within a cluster the earliest midpoint is kept
        (not the strongest: no amplitude is available here); the final landmarks are
        re-detected on the extracted signal in extract_pulse_snippets.
        
    Returns:
    --------
    tuple : (unique_midpoints, unique_peaks, unique_troughs, unique_widths)
        Arrays of unified pulse parameters
    """
    # Collect all pulses from all channels
    all_pulses = []
    for ch_peaks, ch_troughs, ch_widths in zip(peaks, troughs, pulse_widths):
        n_pairs = min(len(ch_peaks), len(ch_troughs))
        for j in range(n_pairs):
            mp = (ch_peaks[j] + ch_troughs[j]) // 2
            all_pulses.append((mp, ch_peaks[j], ch_troughs[j], ch_widths[j]))

    # Sort by midpoint and remove duplicates
    all_pulses.sort(key=lambda x: x[0])
    unique_pulses = []

    if all_pulses:
        last_mp = all_pulses[0][0]
        unique_pulses.append(all_pulses[0])
        for pulse in all_pulses[1:]:
            if pulse[0] - last_mp > proximity_threshold:
                unique_pulses.append(pulse)
                last_mp = pulse[0]

    # Unpack to arrays for further analysis
    if unique_pulses:
        unique_midpoints = np.array([e[0] for e in unique_pulses])
        unique_peaks = np.array([e[1] for e in unique_pulses])
        unique_troughs = np.array([e[2] for e in unique_pulses])
        unique_widths = np.array([e[3] for e in unique_pulses])
    else:
        unique_midpoints = np.array([])
        unique_peaks = np.array([])
        unique_troughs = np.array([])
        unique_widths = np.array([])

    return unique_midpoints, unique_peaks, unique_troughs, unique_widths

# Orthogonal design: pulse_mode (detection + P1/P2 orientation) and extraction_method +
# location_method (how the waveform / location are derived from the selected channel(s))
# vary independently - not every location_method applies to every extraction_method, since
# 'flip_weighted' needs a real differential channel pair and 'pca_spatial' needs the PCA
# spatial-amplitude profile. channel_selection is intentionally NOT a separate axis: it is
# fully determined by extraction_method (differential -> flip-pair, single_channel ->
# largest-amplitude channel, pca -> all channels), and keeping it folded in means eod_chan
# always reflects exactly the channel(s) the waveform/plot markers came from.
_VALID_LOCATION_METHODS = {
    'differential':   {'auto', 'flip_weighted', 'gaussian', 'dipole'},
    'single_channel': {'auto', 'gaussian', 'dipole'},
    'pca':            {'auto', 'pca_spatial', 'gaussian', 'dipole'},
}

# detection_method is a third, separate axis: 'per_channel' (thunderfish / detect_monophasic_pulses
# on each channel or pair) or 'envelope' (detect_pulses_envelope: one pass on the channel-wide
# envelope, P1-only; paired with extract_pulse_snippets_p1, which implements single_channel and
# pca extraction). The envelope route is meant for monophasic pulses - on biphasic pulses each
# phase registers as its own pulse (fast double pulses); adapting it is a separate project.
# TODO: once the envelope route is validated on real data, remove the per_channel monophasic route
# (detect_monophasic_pulses + the monophasic branch of extract_pulse_snippets).
_VALID_EXTRACTION_FOR_DETECTION = {
    'per_channel': {'differential', 'single_channel', 'pca'},
    'envelope':    {'single_channel', 'pca'},
}


def _dispatch_location_estimate(data, peak_idx, trough_idx, channel_idx, n_channels, location_method):
    """
    Compute pulse location via an explicitly selected estimator. All three read directly
    from the raw multi-channel `data`, so this is independent of which extraction_method
    produced the waveform - used whenever location_method is NOT 'auto' (the 'auto'/
    'pca_spatial' defaults replicate the original per-extraction-method behavior and are
    handled inline in extract_pulse_snippets instead, for exact backward compatibility).

    Parameters
    ----------
    data : 2-D array
        Multi-channel recording (samples x channels).
    peak_idx, trough_idx : int
        Peak/trough sample indices in the full recording.
    channel_idx : int or None
        Differential channel-pair index (channel_idx, channel_idx+1). Only used by
        'flip_weighted'; ignored by 'gaussian'/'dipole'.
    n_channels : int
        Number of recording channels.
    location_method : str
        'flip_weighted', 'gaussian', or 'dipole'.

    Returns
    -------
    location : float
        Estimated location in electrode units [0, n_channels-1].
    """
    if location_method == 'flip_weighted':
        return _estimate_differential_pulse_location(data, peak_idx, trough_idx, channel_idx, n_channels)
    elif location_method == 'gaussian':
        loc, _, _ = _estimate_gaussian_pulse_location(data, peak_idx, trough_idx, n_channels)
        return loc
    elif location_method == 'dipole':
        _, ch_amps, _ = _estimate_gaussian_pulse_location(data, peak_idx, trough_idx, n_channels)
        dipole_x0, _, _ = _fit_dipole_location(ch_amps, ignore_zeros=True)
        return dipole_x0
    raise ValueError(f"Invalid location_method for _dispatch_location_estimate: {location_method!r}")


def _main_phase_pair(snippet, idx_first, idx_second, idx_p3):
    """
    Largest phase of a pulse and its larger neighbouring phase, independent of which phases
    the landmark search labelled P1/P2.

    The phases are the labelled pair (idx_first < idx_second) and, if found, the trailing P3.
    Amplitude, width and amplitude ratio are taken from the largest phase and the larger of its
    adjacent phases, so they do not change when a small first phase is found or missed (the
    labelled pair then switches between (small lead, large) and (large, trail)).

    Parameters
    ----------
    snippet : 1-D array
        Waveform snippet (interpolated).
    idx_first, idx_second : int
        Snippet indices of the labelled pair in temporal order.
    idx_p3 : int
        Snippet index of the trailing phase, or -1 if none.

    Returns
    -------
    amplitude : float
        Absolute difference between the largest phase and its larger neighbour.
    separation : int
        Distance in snippet samples between these two phases.
    ratio : float
        |earlier phase| / |later phase| of the two (as the P1/P2 ratio of a biphasic pulse).
    """
    phase_idc = [idx_first, idx_second]
    if 0 <= idx_p3 < len(snippet) and idx_p3 > idx_second:
        phase_idc.append(idx_p3)
    phase_vals = np.array([snippet[i] for i in phase_idc])
    largest = int(np.argmax(np.abs(phase_vals)))
    neighbours = [n for n in (largest - 1, largest + 1) if 0 <= n < len(phase_idc)]
    neighbour = max(neighbours, key=lambda n: abs(phase_vals[n]))
    earlier, later = sorted((largest, neighbour))
    amplitude = abs(phase_vals[largest] - phase_vals[neighbour])
    separation = abs(phase_idc[largest] - phase_idc[neighbour])
    ratio = abs(phase_vals[earlier] / phase_vals[later]) if phase_vals[later] != 0 else np.inf
    return amplitude, separation, ratio


def extract_pulse_snippets(data, peaks, troughs, rate, 
                           source, extraction_method=None, location_method='auto',
                           return_differential=None, use_pca=None, interp_factor=1,
                           pca_component=0, pca_interp_points=100,
                           window_mode="fixed", window_factor=7, window_length = 4000,
                           search_window=10, symmetry_threshold=0.3, pulse_mode='biphasic',
                           triphasic_search=True, pca_common_average=True):
    """
    Extract and analyze EOD snippets with variable widths based on detected pulse widths.
    For 2-D multi-channel data (finds polarity flips and extracts differential signals OR
    uses PCA-based noise reduction with spatial interpolation).
    Optimized to store variable-length waveforms without zero-padding for maximum efficiency.
    
    Parameters
    ----------
    data : 2-D array
        The full recording data with channels in columns
    peaks : 1-D array
        Peak indices of unique pulses
    troughs : 1-D array
        Trough indices of unique pulses
    rate : int
        Sampling rate    
    source : str
        Source of data:
        - '1ch_diff' : single-channel differential data (control recordings)
        - 'multich_linear' : multi-channel data with linear electrode arrangement (field recordings)
        - 'shuttlebox_matlab' : multi-channel data from shuttlebox experiments (MATLAB format)
    extraction_method : str, optional
        How the 1-D waveform (and its source channel(s)) is derived from multi-channel data:
        - 'differential' (default) : select the adjacent channel pair with the largest
          polarity flip (`_select_differential_channel_pointwise`) and extract their
          difference. Only pulses with a reliable flip are kept.
        - 'single_channel' : select the single channel with the largest absolute peak
          (`_select_best_singleended_channel`) and extract it directly, no differencing.
        - 'pca' : project all channels onto their first principal component
          (`_extract_pca_waveform`) and extract the reconstructed signal; uses all channels
          at once rather than pre-selecting one/two.
        Only used for source='multich_linear' (ignored/forced for '1ch_diff', 'shuttlebox_matlab').
    location_method : str, optional
        How the pulse's location along the electrode array is estimated, independent of
        extraction_method:
        - 'auto' (default) : reproduces the original per-extraction_method default -
          'flip_weighted' for differential, the gaussian-primary/dipole-fallback dispatcher
          for single_channel, and the PCA spatial-amplitude dipole/spline fit for pca.
        - 'flip_weighted' : parabolic/weighted-centroid model over the flip pair and its
          neighbours (`_estimate_differential_pulse_location`). Only valid for
          extraction_method='differential' (requires a real channel pair).
        - 'gaussian' : Gaussian fit to the per-channel amplitude profile
          (`_estimate_gaussian_pulse_location`). Valid for any extraction_method.
        - 'dipole' : 1-D dipole zero-crossing fit (`_fit_dipole_location`). Valid for any
          extraction_method.
        - 'pca_spatial' : dipole fit on the PCA spatial-amplitude profile itself (the method
          already embedded in `_extract_pca_waveform`). Only valid for extraction_method='pca'.
        See `_VALID_LOCATION_METHODS` for the full validity table; an invalid combination
        raises ValueError.
    return_differential, use_pca : bool, optional
        Deprecated - use extraction_method instead. Translated automatically if passed
        (use_pca=True -> 'pca'; return_differential=False -> 'single_channel'; otherwise
        'differential'), with a one-line migration notice printed.
    interp_factor : int
        Interpolation factor for waveform extraction (default 1, no interpolation)
    pulse_mode : str, optional
        'biphasic' (default) : P1/P2 and orientation assigned by temporal order (peak vs.
        trough comes first) - original behavior, for weakly electric fish pulses.
        'monophasic' : P1/P2 and orientation assigned by amplitude dominance (the larger-
        magnitude extremum is P1 regardless of time order) - for electric eel pulses, where
        the dominant phase is not necessarily first in time. The snippet is baseline-corrected
        (median, so the window must extend well beyond the pulse), fft_peak_freqs is the upper
        half-power frequency (`calc_halfpower_freq`) and no P3 search is run.
    pca_component : int
        Which principal component to use for signal reconstruction (default 0 = first component).
        Only used when extraction_method='pca'.
    pca_interp_points : int
        Number of interpolation points for 1D spatial interpolation along electrode array.
        Default 100 provides high spatial resolution for locating signal maxima.
        Only used when extraction_method='pca'.
    window_mode : str, optional
        Method for determining snippet length:
        - 'fixed' : Use fixed length specified by 'window_length' parameter (default)
        - 'variable' : Calculate length as peak-to-peak distance × window_factor
    window_factor : int, optional
        Multiplicative factor for variable-length extraction (default 7).
        Snippet length = (peak-to-trough distance) × window_factor.
        Only used when window_mode='variable'.
    window_length : int, optional
        Length (in microseconds) of waveform snippets to extract around each pulse midpoint.
        Only used when window_mode='fixed'.
    triphasic_search : bool, optional
        If True (default), search for a missed first phase (P1) before the detected pair and
        for a trailing phase (P3) after it (Case A/B); a found P1 replaces the detected landmark
        and the detected pair becomes P2/P3. Since 2026-11-03 the search is bounded: candidates
        must reach half the smaller landmark amplitude, but at most 0.2 of the larger one, and lie
        within 1.5 times the detected P1-P2 separation (the unbounded search picked noise bumps and
        neighbouring pulses on field
        data). Triphasic species need the search: a small first or third phase regularly stays
        below the detection threshold, and without it the orientation of a fish's pulses flips
        with amplitude. If False, P1/P2 stay at the re-detected landmarks and P3 is not searched
        (snippet_p3_idc / final_p3_idc are -1). Never run for pulse_mode='monophasic'.
        A triphasic pulse that the detector split into (P1, P2) and (P2, P3) is re-joined
        afterwards by remove_duplicates (merge_shared_landmark_pulses), which sets P3 without
        any search.
    pca_common_average : bool, optional
        Only used when extraction_method='pca'. If True (default), the common-mode signal (mean
        across channels) is subtracted before the PCA. This suppresses common noise but also
        removes the shared part of a pulse that has the same sign on all channels, so it is never
        applied for pulse_mode='monophasic' (as in extract_pulse_snippets_p1).
    
    Returns
    -------
    eod_waveforms : list of 1-D arrays
        Variable-length EOD waveform snippets (no zero-padding).
        If extraction_method='pca': PCA-reconstructed waveforms with spatial interpolation.
        If extraction_method='differential': differential waveforms from adjacent channel pairs.
        If extraction_method='single_channel': raw single-channel waveforms.
    eod_amps : 1-D array
        Amplitude of extracted waveform: absolute difference between the largest phase and its larger
        neighbouring phase (P1/P2 and, if found, P3), i.e. the peak-to-trough amplitude of a biphasic
        pulse and the peak-to-peak amplitude of a triphasic one, independent of P1/P2 labelling
        (biphasic pulse_mode only; monophasic keeps the P1-P2 difference)
    eod_widths : 1-D array
        Width in microseconds between the largest phase and its larger neighbouring phase
        (peak and trough for biphasic pulses)
    eod_chan : 1-D array
        Index of channel/channel-pair used for waveform extraction.
        For PCA extraction: electrode with highest spatial amplitude (0 to N-1).
    is_differential : 1-D array
        Indicator of extraction method:
        - 1 = differential waveform (standard method)
        - 0 = single-ended waveform
        - 2 = PCA-based extraction with spatial interpolation
    snippet_p1_idc : 1-D array
        Indices of first dominant peak in the snippet
    snippet_p2_idc : 1-D array
        Indices of second dominant peak in the snippet
    final_p1_idc : 1-D array
        Indices of first dominant peak in original data (for normalized head-positive orientation)
    final_p2_idc : 1-D array
        Indices of second dominant peak in original data (for normalized head-positive orientation)
    pulse_orientation : 1-D array
        Original pulse orientation before normalization ('HP' or 'HN')
    amplitude_ratios : 1-D array
        Peak-to-trough amplitude ratios for filtering (neutral 1.0 for pulse_mode='monophasic')
    fft_peak_freqs : 1-D array
        Peak FFT frequency for each waveform
    pulse_locations : 1-D array
        Interpolated continuous location of peak amplitude along electrode array.
        Range: 0.0 (first electrode) to N-1 (last electrode) with sub-electrode precision.
        For PCA: Based on cubic spline interpolation of spatial amplitude profile.
        For differential: Based on amplitude-weighted average between channel pairs.
        For single-channel: Always 0.0.
    waveform_lengths : 1-D array
        Actual length (in samples) of each extracted waveform snippet.
    """
    # --- Back-compat shim: translate deprecated return_differential/use_pca into extraction_method ---
    if return_differential is not None or use_pca is not None:
        print("    [deprecated] 'return_differential'/'use_pca' are deprecated - pass "
              "extraction_method='differential'/'single_channel'/'pca' instead.")
        if use_pca:
            extraction_method = 'pca'
        elif return_differential is False:
            extraction_method = 'single_channel'
        else:
            extraction_method = 'differential'
    if extraction_method is None:
        extraction_method = 'differential'

    if extraction_method not in ('differential', 'single_channel', 'pca'):
        raise ValueError(f"Invalid extraction_method: {extraction_method!r}. "
                         "Use 'differential', 'single_channel', or 'pca' (the envelope detection route "
                         "uses detect_pulses_envelope + extract_pulse_snippets_p1 instead).")
    valid_location_methods = _VALID_LOCATION_METHODS[extraction_method]
    if location_method not in valid_location_methods:
        raise ValueError(f"location_method={location_method!r} is not valid for "
                         f"extraction_method={extraction_method!r}. Valid options: {sorted(valid_location_methods)}")

    if source == '1ch_diff':
        extraction_method = 'differential'
        print("    Single-channel differential data source detected...")
        n_channels = 1
        # Single channel case
        n_pulses = len(peaks)
        eod_chans = np.zeros(n_pulses, dtype=int)
        is_differential = np.ones(n_pulses, dtype=int)  # All differentially recorded
    elif source == 'multich_linear':
        n_channels = data.shape[1]
        print("    Multi-channel linear data source detected...")
        
        # PCA extraction requires multi-channel data
        if extraction_method == 'pca' and n_channels < 2:
            print("    Warning: PCA extraction requires multi-channel data. Falling back to standard extraction.")
            extraction_method = 'single_channel'
        # Differential extraction needs at least two channels; without a pair every pulse would be dropped
        if extraction_method == 'differential' and n_channels < 2:
            print("    Warning: differential extraction requires at least 2 channels. Falling back to single_channel extraction.")
            extraction_method = 'single_channel'
        
        if extraction_method == 'pca':
            print(f"    Using PCA-based extraction with spatial interpolation from {n_channels}-channel data...")
            print(f"    PCA settings: component={pca_component}, interpolation points={pca_interp_points}")
            # For PCA, we don't need differential channel selection
            n_pulses = len(peaks)
            eod_chans = np.zeros(n_pulses, dtype=int)  # Will be updated with peak electrode
            is_differential = np.full(n_pulses, 2, dtype=int)  # 2 = PCA method
        elif n_channels > 1:
            if extraction_method == 'differential':
                print(f"    Extracting differential waveforms from {n_channels}-channel data...")
                # Find differential channel with polarity flip
                eod_chans, is_differential, _, cor_coefs = _select_differential_channel_pointwise(
                    data, n_channels, peaks, troughs,
                    symmetry_threshold=symmetry_threshold)
            else:
                print(f"    Extracting single-ended waveforms from {n_channels}-channel data...")
                # Select largest-peak channel per pulse and refresh peak/trough to match it
                eod_chans, is_differential, peaks, troughs = _select_best_singleended_channel(
                    data, n_channels, peaks, troughs, search_window=search_window)
            n_pulses = len(eod_chans)
        else:
            print("    Single-channel data detected, skipping differential channel selection...")
            # Single channel case
            n_pulses = len(peaks)
            eod_chans = np.zeros(n_pulses, dtype=int)
            is_differential = np.zeros(n_pulses, dtype=int)  # All single-ended
    elif source == 'shuttlebox_matlab':
        n_channels = data.shape[1]
        print("    Shuttlebox MATLAB data source detected...")
        # Shuttlebox data is multi-channel and all channels are differential -> only extract the largest-amplitude channel for each pulse
        eod_chans, amps, cor_coefs = _select_best_channel_shuttlebox(
            data, n_channels, peaks, troughs)
        n_pulses = len(eod_chans)
        is_differential = np.ones(n_pulses, dtype=int)  # 1 - all differential


    if extraction_method == 'differential':
        print("    Filtering to keep only differential pulses...")
        # Filter non-differential pulses
        keep_mask = is_differential == 1
    else:
        keep_mask = np.array([True] * len(peaks))

    # The snippet is centred on the P1-P2 midpoint: drop pulses whose peak/trough cannot both fit
    # into it (otherwise snippet[peak_idx - start_idx] wraps via a negative index or raises IndexError).
    if window_mode == "fixed":
        pulse_wf_length = np.full(len(peaks), int(window_length * rate / 1e6))
    else:
        pulse_wf_length = (np.abs(peaks - troughs) * window_factor).astype(int)
    pulse_separation = np.abs(peaks - troughs)
    fits_in_snippet = (pulse_separation == 0) | ((pulse_separation + 1) // 2 < pulse_wf_length // 2)
    if not np.all(fits_in_snippet):
        print(f"    Dropping {int(np.sum(~fits_in_snippet))} pulses whose peak-trough distance exceeds the snippet window")
    keep_mask = keep_mask & fits_in_snippet

    filtered_peak_idc = peaks[keep_mask]
    filtered_trough_idc = troughs[keep_mask]
    filtered_eod_chans = eod_chans[keep_mask]
    filtered_is_differential = is_differential[keep_mask]
    n_pulses_diff = len(filtered_peak_idc)

    if extraction_method == 'differential':
        print(f"    Found {n_pulses_diff} differential pulses out of {n_pulses} total")
    elif extraction_method == 'pca':
        print(f"    Processing {n_pulses_diff} pulses with PCA extraction")
        

    # Extract snippets and process waveforms
    eod_waveforms = []
    snippet_p1_idc = []
    snippet_p2_idc = []
    final_p1_idc = []
    final_p2_idc = []
    eod_amps = []
    pulse_orientations = []
    amplitude_ratios = []
    eod_widths = []
    fft_peak_freqs = []
    pulse_locations = []  # Track interpolated peak locations (for both PCA and differential)
    waveform_lengths = []  # Track actual waveform lengths
    eod_chans_out = []  # Track channel assignments in lockstep with all other output lists
    is_differential_out = []  # Track differential status in lockstep with all other output lists
    snippet_p3_idc = []
    final_p3_idc = []
    # The Case A/B search relies on the temporal order of a peak and a trough; for monophasic
    # pulses the second extremum is only a noise/undershoot companion, so it is never run there.
    run_triphasic_search = triphasic_search and pulse_mode != 'monophasic'
    for i in range(n_pulses_diff):
        skip_pulse = False
        location_appended = False
        snippet_peak_idx = None
        snippet_trough_idx = None
        snippet_p3_idx = -1  # Initialize as -1 to indicate not found
        abs_p3_idx = -1     # P3 position in raw data coordinates; -1 = not found

        # For-loop for iterative re-extraction if peak/trough shift is detected after first attempt
        for attempt in range(2):
            peak_idx = filtered_peak_idc[i].copy()
            trough_idx = filtered_trough_idc[i].copy()
            center_idx = (peak_idx + trough_idx) // 2

            if window_mode == "fixed":
                wf_length = int(window_length * rate / 1e6)
            elif window_mode == "variable":
                wf_length = int(abs(peak_idx - trough_idx) * window_factor)
            else:
                raise ValueError(f"Invalid window_mode: {window_mode}. Use 'fixed' or 'variable'.")

            start_idx = max(0, center_idx - wf_length // 2)
            end_idx = min(data.shape[0], center_idx + wf_length // 2)

            if extraction_method == 'pca' and source == 'multich_linear':
                snippet_multichannel = data[start_idx:end_idx, :]
                try:
                    snippet, _, _, peak_ch, peak_loc = _extract_pca_waveform(
                        snippet_multichannel,
                        pca_component=pca_component,
                        interp_points=pca_interp_points,
                        apply_common_average=pca_common_average and pulse_mode != 'monophasic'
                    )
                    # 'auto'/'pca_spatial' keep the spatial-amplitude-based location already
                    # computed above; 'gaussian'/'dipole' instead re-estimate directly from
                    # the raw per-channel amplitude profile around peak_idx/trough_idx.
                    if location_method in ('gaussian', 'dipole'):
                        peak_loc = _dispatch_location_estimate(
                            data, peak_idx, trough_idx, None, n_channels, location_method)
                    if attempt == 0:
                        pulse_locations.append(peak_loc)
                        location_appended = True
                    else:
                        pulse_locations[-1] = peak_loc
                    filtered_eod_chans[i] = peak_ch
                except Exception as e:
                    print(f"    Warning: PCA extraction failed for pulse {i}: {e}")
                    if location_appended:
                        pulse_locations.pop()
                    skip_pulse = True
                    break
            elif source == '1ch_diff':
                snippet = data[start_idx:end_idx].flatten()
                if attempt == 0:
                    pulse_locations.append(0.0)
                    location_appended = True
            elif source == 'multich_linear':
                # Only true differential pulses (is_differential==1) have a valid channel
                # pair (filtered_eod_chans[i], +1); single-ended pulses (0, from
                # _select_best_singleended_channel) and no-flip "noise" (-1, from
                # _select_differential_channel_pointwise) must use the selected channel
                # directly, otherwise diffing against a nonexistent/unrelated neighbour
                # silently returns an empty snippet (e.g. when the edge channel is selected).
                if filtered_is_differential[i] == 1:
                    snippet = np.diff(data[start_idx:end_idx, filtered_eod_chans[i]:filtered_eod_chans[i]+2]).flatten()
                    if location_method == 'auto':
                        diff_location = _estimate_differential_pulse_location(
                            data, peak_idx, trough_idx, filtered_eod_chans[i], n_channels
                        )
                    else:
                        diff_location = _dispatch_location_estimate(
                            data, peak_idx, trough_idx, filtered_eod_chans[i], n_channels, location_method
                        )
                elif filtered_is_differential[i] == 0:
                    snippet = data[start_idx:end_idx, filtered_eod_chans[i]].flatten()
                    if location_method == 'auto':
                        diff_location = _estimate_location_dipole_or_gaussian(
                            data, peak_idx, trough_idx, n_channels
                        )
                    else:
                        diff_location = _dispatch_location_estimate(
                            data, peak_idx, trough_idx, filtered_eod_chans[i], n_channels, location_method
                        )
                else:
                    snippet = np.array([])
                    diff_location = -1.0
                if attempt == 0:
                    pulse_locations.append(diff_location)
                    location_appended = True
                else:
                    pulse_locations[-1] = diff_location
            elif source == 'shuttlebox_matlab':
                snippet = data[start_idx:end_idx, filtered_eod_chans[i]]
                diff_location = filtered_eod_chans[i] 
                if attempt == 0:
                    pulse_locations.append(diff_location)
                    location_appended = True
                else:
                    pulse_locations[-1] = diff_location

            if snippet.shape[0] == 0:
                if location_appended:
                    pulse_locations.pop()
                skip_pulse = True
                break

            if pulse_mode == 'monophasic':
                # Remove the baseline offset/drift (as in extract_pulse_snippets_p1) so that amplitudes,
                # FWHM and the spectrum describe the pulse itself
                snippet = snippet - np.median(snippet)

            if attempt == 1:
                # after re-extraction use translated indices directly; no further re-detection
                snippet_peak_idx = peak_idx - start_idx
                snippet_trough_idx = trough_idx - start_idx
                break
            
            # Verify that snippet_peak_idx is the actual maximum and snippet_trough_idx the actual
            # minimum. The differential extraction can invert polarity relative to the raw detection,
            # so the translated raw indices may point to the wrong extremum.
            if snippet[peak_idx - start_idx] < snippet[trough_idx - start_idx]:
                peak_idx, trough_idx = trough_idx, peak_idx
                filtered_peak_idc[i], filtered_trough_idc[i] = filtered_trough_idc[i], filtered_peak_idc[i]

            # Re-detect peak/trough within narrow window around expected position
            peak_search_start = max(0, (peak_idx - start_idx) - search_window)
            peak_search_end = min(len(snippet), (peak_idx - start_idx) + search_window)
            peak_search_region = snippet[peak_search_start:peak_search_end]
            peaks_in_region, _ = find_peaks(peak_search_region, height=np.max(peak_search_region) * 0.5)
            if len(peaks_in_region) == 1:
                snippet_peak_idx = peaks_in_region[0] + peak_search_start
            elif len(peaks_in_region) > 1:
                snippet_peak_idx = peaks_in_region[np.argmax(peak_search_region[peaks_in_region])] + peak_search_start
            else:
                snippet_peak_idx = peak_idx - start_idx

            trough_search_start = max(0, (trough_idx - start_idx) - search_window)
            trough_search_end = min(len(snippet), (trough_idx - start_idx) + search_window)
            trough_search_region = snippet[trough_search_start:trough_search_end]
            troughs_in_region, _ = find_peaks(-trough_search_region, height=-np.min(trough_search_region) * 0.5)
            if len(troughs_in_region) == 1:
                snippet_trough_idx = troughs_in_region[0] + trough_search_start
            elif len(troughs_in_region) > 1:
                snippet_trough_idx = troughs_in_region[np.argmin(trough_search_region[troughs_in_region])] + trough_search_start
            else:
                snippet_trough_idx = trough_idx - start_idx

            # Search for missed third phase in triphasic pulses.
            # Bounded (2026-11-03, bug 17; threshold revised 2026-11-12, bug 19): a candidate must reach
            # half the SMALLER landmark but at most 0.2 of the LARGER one, and lie within 1.5 times the
            # detected P1-P2 separation; the unbounded search over the whole snippet picked noise bumps
            # and neighbouring pulses. Half the larger landmark missed the small first phase of
            # triphasic fish (0.2-0.4 of the large phase), so P1/P2 flipped between the real phases from
            # pulse to pulse; half the smaller landmark still sat inside the first-phase amplitude
            # distribution when the trailing phase was large (0.55).
            amp_thr_tri = min(min(abs(snippet[snippet_peak_idx]), abs(snippet[snippet_trough_idx])) * 0.5,
                              max(abs(snippet[snippet_peak_idx]), abs(snippet[snippet_trough_idx])) * 0.2)
            if len(snippet) >= 32:
                # Noise floor: phases below 6 times the detrended noise at the snippet edges are not
                # accepted (the 0.2 x larger limit alone admitted phases at noise level in 100x-gain data)
                edge_samples = np.concatenate([snippet[:8], snippet[-8:]])
                edge_noise = np.std(edge_samples - np.polyval(np.polyfit(np.arange(16), edge_samples, 1), np.arange(16)))
                amp_thr_tri = max(amp_thr_tri, 6 * edge_noise)
            max_phase_sep = int(1.5 * abs(snippet_peak_idx - snippet_trough_idx))
            # A first phase closer than a third of the detected separation is a shoulder ripple of the
            # pulse, not a phase (such pairs left the detected second phase 3-30 separations behind P2)
            min_phase_sep = int(np.ceil(0.33 * abs(snippet_peak_idx - snippet_trough_idx)))
          
            # Case A: Trough detected before peak -- HP triphasic where P3_peak was wrongly
            # returned by detect_pulses instead of P1_peak.
            # A1: search before P2 (trough) for missed P1 (positive peak).
            # A2 (only if A1 misses): search after P3 (peak) for a trailing negative trough.
            if run_triphasic_search and snippet_trough_idx < snippet_peak_idx:
                p1_found = False
                before_start = max(0, snippet_trough_idx - max_phase_sep)
                before_region = snippet[before_start:max(before_start, snippet_trough_idx - min_phase_sep + 2)]
                if len(before_region) > 0:
                    p1_candidates, _ = find_peaks(before_region, height=amp_thr_tri)
                    if len(p1_candidates) > 0:
                        p1_new = before_start + int(p1_candidates[-1])  # rightmost candidate, closest to P2
                        abs_p3_idx = start_idx + snippet_peak_idx  # old peak (P3) in raw coords
                        snippet_peak_idx = p1_new
                        p1_found = True
                if not p1_found:
                    after_region = snippet[snippet_peak_idx:snippet_peak_idx + max_phase_sep + 1]
                    if len(after_region) > 0:
                        p3_candidates, _ = find_peaks(-after_region, height=amp_thr_tri)
                        if len(p3_candidates) > 0:
                            abs_p3_idx = start_idx + snippet_peak_idx + int(p3_candidates[0])

            # Case B: Peak detected before trough -- HN triphasic where P3_trough was wrongly
            # returned by detect_pulses instead of P1_trough.
            # B1: search before P2 (peak) for missed P1 (negative trough).
            # B2 (only if B1 misses): search after P3 (trough) for a trailing positive peak.
            elif run_triphasic_search and snippet_peak_idx < snippet_trough_idx:
                p1_found = False
                before_start = max(0, snippet_peak_idx - max_phase_sep)
                before_region = snippet[before_start:max(before_start, snippet_peak_idx - min_phase_sep + 2)]
                if len(before_region) > 0:
                    p1_candidates, _ = find_peaks(-before_region, height=amp_thr_tri)
                    if len(p1_candidates) > 0:
                        p1_new = before_start + int(p1_candidates[-1])  # rightmost candidate, closest to P2
                        abs_p3_idx = start_idx + snippet_trough_idx  # old trough (P3) in raw coords
                        snippet_trough_idx = p1_new
                        p1_found = True
                if not p1_found:
                    after_region = snippet[snippet_trough_idx:snippet_trough_idx + max_phase_sep + 1]
                    if len(after_region) > 0:
                        p3_candidates, _ = find_peaks(after_region, height=amp_thr_tri)
                        if len(p3_candidates) > 0:
                            abs_p3_idx = start_idx + snippet_trough_idx + int(p3_candidates[0])

            peak_shifted = snippet_peak_idx != (peak_idx - start_idx)
            trough_shifted = snippet_trough_idx != (trough_idx - start_idx)
            if peak_shifted:
                # print("peak shifted")
                filtered_peak_idc[i] += snippet_peak_idx - (peak_idx - start_idx)
            if trough_shifted:
                # print("trough shifted")
                filtered_trough_idc[i] += snippet_trough_idx - (trough_idx - start_idx)
            if not peak_shifted and not trough_shifted:
                break  # no correction needed; use current snippet and indices

        if skip_pulse:
            continue

        # Interpolate waveform if specified
        if interp_factor > 1:
            original_indices = np.arange(len(snippet))
            # exact 1/interp_factor spacing, so that interpolated index j is original sample j / interp_factor
            interp_indices = np.arange((len(snippet) - 1) * interp_factor + 1) / interp_factor
            interp_func = interp1d(original_indices, snippet, kind='cubic')
            snippet = interp_func(interp_indices)

            # Re-detect peak/trough in interpolated snippet to account for any shifts due to interpolation
            search_window_interp = search_window # * interp_factor
            peak_search_start_interp = max(0, (snippet_peak_idx * interp_factor) - search_window_interp)
            peak_search_end_interp = min(len(snippet), (snippet_peak_idx * interp_factor) + search_window_interp)
            peak_search_region_interp = snippet[peak_search_start_interp:peak_search_end_interp]
            peaks_in_region_interp, _ = find_peaks(peak_search_region_interp, height=np.max(peak_search_region_interp) * 0.5)
            if len(peaks_in_region_interp) == 1:
                snippet_peak_idx = peaks_in_region_interp[0] + peak_search_start_interp
            elif len(peaks_in_region_interp) > 1:
                snippet_peak_idx = peaks_in_region_interp[np.argmax(peak_search_region_interp[peaks_in_region_interp])] + peak_search_start_interp
            else:
                snippet_peak_idx = int(snippet_peak_idx * interp_factor)

            trough_search_start_interp = max(0, (snippet_trough_idx * interp_factor) - search_window_interp)
            trough_search_end_interp = min(len(snippet), (snippet_trough_idx * interp_factor) + search_window_interp)
            trough_search_region_interp = snippet[trough_search_start_interp:trough_search_end_interp]
            troughs_in_region_interp, _ = find_peaks(-trough_search_region_interp, height=-np.min(trough_search_region_interp) * 0.5)
            if len(troughs_in_region_interp) == 1:
                snippet_trough_idx = troughs_in_region_interp[0] + trough_search_start_interp
            elif len(troughs_in_region_interp) > 1:
                snippet_trough_idx = troughs_in_region_interp[np.argmin(trough_search_region_interp[troughs_in_region_interp])] + trough_search_start_interp
            else:
                snippet_trough_idx = int(snippet_trough_idx * interp_factor)

        # Calculate width between peak and trough
        eod_width = abs(snippet_peak_idx - snippet_trough_idx) * 1e6 // (rate * interp_factor)

        # Calculate peak-to-trough amplitude
        eod_amp = abs(snippet[snippet_peak_idx] - snippet[snippet_trough_idx])

        if pulse_mode == 'monophasic':
            # Dominant phase (larger magnitude) is P1 regardless of temporal order
            if abs(snippet[snippet_peak_idx]) >= abs(snippet[snippet_trough_idx]):
                pulse_orientation = 'HP'  # Head-positive (dominant phase is the peak)
                snippet_p1_idc.append(snippet_peak_idx)
                snippet_p2_idc.append(snippet_trough_idx)
                final_p1_idc.append(filtered_peak_idc[i])
                final_p2_idc.append(filtered_trough_idc[i])
                amplitude_ratio = 1.0  # neutral: the second extremum of a monophasic pulse is only a noise/undershoot companion
            else:
                pulse_orientation = 'HN'  # Head-negative (dominant phase is the trough)
                snippet_p1_idc.append(snippet_trough_idx)
                snippet_p2_idc.append(snippet_peak_idx)
                final_p1_idc.append(filtered_trough_idc[i])
                final_p2_idc.append(filtered_peak_idc[i])
                amplitude_ratio = 1.0
        else:
            # Determine pulse orientation based on temporal order of peak and trough
            if snippet_trough_idx < snippet_peak_idx:
                pulse_orientation = 'HN'  # Head-negative (trough before peak)
            else:
                pulse_orientation = 'HP'  # Head-positive (peak before trough)

            # Calculate amplitude ratio and determine p1 and p2
            if pulse_orientation == 'HP':
                snippet_p1_idc.append(snippet_peak_idx)
                snippet_p2_idc.append(snippet_trough_idx)
                final_p1_idc.append(filtered_peak_idc[i])
                final_p2_idc.append(filtered_trough_idc[i])
                amplitude_ratio = abs(snippet[snippet_peak_idx] / snippet[snippet_trough_idx]) if snippet[snippet_trough_idx] != 0 else np.inf
            else:
                snippet_p1_idc.append(snippet_trough_idx)
                snippet_p2_idc.append(snippet_peak_idx)
                final_p1_idc.append(filtered_trough_idc[i])
                final_p2_idc.append(filtered_peak_idc[i])
                amplitude_ratio = abs(snippet[snippet_trough_idx] / snippet[snippet_peak_idx]) if snippet[snippet_peak_idx] != 0 else np.inf

            # Amplitude, width and ratio from the largest phase and its larger neighbour (not from the
            # labelled pair, which switches between (small lead, large) and (large, trail) for triphasic
            # pulses); identical to the pair values for biphasic pulses without P3.
            p3_interp_idx = (abs_p3_idx - start_idx) * interp_factor if abs_p3_idx >= 0 else -1
            eod_amp, main_pair_sep, amplitude_ratio = _main_phase_pair(
                snippet, min(snippet_peak_idx, snippet_trough_idx), max(snippet_peak_idx, snippet_trough_idx), p3_interp_idx)
            eod_width = main_pair_sep * 1e6 // (rate * interp_factor)

        # Calculate FFT peak frequency for the processed waveform
        if len(snippet) > 0 and pulse_mode == 'monophasic':
            # The spectral maximum of a monophasic pulse is DC (skipped by calc_fft_peak), so the
            # upper half-power frequency is used, as in extract_pulse_snippets_p1
            fft_peak_snippet = calc_halfpower_freq(snippet, (rate*interp_factor))
        elif len(snippet) > 0:
            try:
                fft_peak_snippet = calc_fft_peak(snippet, (rate*interp_factor), zero_padding_factor=100)
            except Exception:
                # If FFT calculation fails, set to 0
                fft_peak_snippet = 0.0
        else:
            fft_peak_snippet = 0.0

        # Append results
        eod_waveforms.append(snippet)
        eod_amps.append(eod_amp)
        pulse_orientations.append(pulse_orientation)
        amplitude_ratios.append(amplitude_ratio)
        eod_widths.append(eod_width)
        fft_peak_freqs.append(fft_peak_snippet)
        waveform_lengths.append(len(snippet))
        eod_chans_out.append(filtered_eod_chans[i])
        is_differential_out.append(filtered_is_differential[i] if extraction_method != 'pca' else 2)
        # Convert absolute P3 index to final-snippet-relative using the last attempt's start_idx.
        snippet_p3_idx = abs_p3_idx - start_idx if abs_p3_idx >= 0 else -1
        if snippet_p3_idx * interp_factor >= len(snippet):
            snippet_p3_idx = -1   # P3 lies outside the final snippet window
        snippet_p3_idc.append(snippet_p3_idx * interp_factor if interp_factor > 1 and snippet_p3_idx >= 0 else snippet_p3_idx)
        final_p3_idc.append(abs_p3_idx if abs_p3_idx >= 0 else -1)

    # Filter out any empty waveforms
    if len(eod_waveforms) == 0:
        # No valid waveforms found
        if extraction_method == 'pca':
            print("    No valid PCA-extracted waveforms found.")
        else:
            print("    No valid differential waveforms found.")
        return ([], np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]),
                np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]),
                np.array([]), np.array([]))
    else:
        # Convert lists to arrays before returning
        eod_amps = np.array(eod_amps)
        eod_widths = np.array(eod_widths)
        eod_chan = np.array(eod_chans_out)
        is_differential_filtered = np.array(is_differential_out)
        
        snippet_p1_idc = np.array(snippet_p1_idc)
        snippet_p2_idc = np.array(snippet_p2_idc)
        final_p1_idc = np.array(final_p1_idc)
        final_p2_idc = np.array(final_p2_idc)
        pulse_orientations = np.array(pulse_orientations)
        amplitude_ratios = np.array(amplitude_ratios)
        fft_peak_freqs = np.array(fft_peak_freqs)
        
        # Convert peak locations to array (populated for both PCA and differential extraction)
        if pulse_locations:
            peak_locations_array = np.array(pulse_locations)
        else:
            peak_locations_array = np.array([])  # Empty fallback
        
        # Convert waveform_lengths to array
        waveform_lengths_array = np.array(waveform_lengths)

        snippet_p3_idc = np.array(snippet_p3_idc)
        final_p3_idc = np.array(final_p3_idc)

    # Return variable-length waveforms as list (no zero-padding)
    return (eod_waveforms, eod_amps, eod_widths, eod_chan, 
            is_differential_filtered, snippet_p1_idc, snippet_p2_idc,
            final_p1_idc, final_p2_idc, 
            pulse_orientations, amplitude_ratios, fft_peak_freqs, peak_locations_array,
            waveform_lengths_array, snippet_p3_idc, final_p3_idc)


def extract_pulse_snippets_p1(data, p1_idc, channels, rate, window_length=4000,
                              interp_factor=1, location_method='auto',
                              extraction_method='single_channel', pca_component=0,
                              pca_interp_points=300):
    """
    P1-only snippet extraction for monophasic (electric eel) pulses on single-ended channels.

    Each snippet is centred exactly on P1 (the dominant extremum) and baseline-corrected with
    the median of the snippet window (per channel). There is no P2/P3 search. Snippets always
    have the same length (edge-padded at file borders), so they can be stacked.

    Parameters
    ----------
    data : 2-D array (n_samples, n_channels)
    p1_idc : 1-D array of int
        P1 sample index of each pulse (e.g. from `detect_pulses_envelope`).
    channels : 1-D array of int or None
        Channel to extract each pulse from ('single_channel'). Ignored for 'pca' (may be None):
        the channel with the largest PCA loading is reported instead.
    rate : float
        Sampling rate in Hz.
    window_length : float
        Snippet length in microseconds (default 4000). The baseline is the median of the
        snippet, so the window must be well beyond the pulse (about 3x its support, i.e.
        8000 or more for eel pulses with a 1 ms FWHM) or the baseline sits on the pulse flanks.
    interp_factor : int
        Cubic interpolation factor (default 1, none). P1 stays exactly at the centre.
    location_method : str
        'auto' (Gaussian profile fit, dipole only if the profile changes sign), 'gaussian'
        or 'dipole'. The profile is the per-channel P1 amplitude for both extraction methods
        (not the PCA spatial amplitudes, whose dipole fit assumes a bipolar field).
    extraction_method : str
        'single_channel' (the given channel) or 'pca' (projection of all channels onto the
        first principal component, scaled to physical units as in `_extract_pca_waveform`,
        but without common-average removal since eel pulses share one sign across channels).
    pca_component, pca_interp_points : int
        Passed to `_extract_pca_waveform` (only for extraction_method='pca').

    Returns
    -------
    The same 16 outputs as `extract_pulse_snippets`, followed by `p1_amplitudes`, the signed
    baseline-corrected P1 amplitude. Differences from the biphasic outputs: `eod_amps` is
    |P1|, `eod_widths` is the FWHM in microseconds, `amplitude_ratios` is 1.0 (neutral),
    `fft_peak_freqs` is the upper half-power frequency (`calc_halfpower_freq`; the argmax
    frequency of a monophasic pulse is DC and therefore uninformative),
    `is_differential` is 0 (2 for 'pca'), and all P2/P3 indices are -1.
    """
    if extraction_method not in ('single_channel', 'pca'):
        raise ValueError(f"extraction_method={extraction_method!r} is not valid for P1-only extraction. "
                         "Use 'single_channel' or 'pca'.")
    if location_method not in ('auto', 'gaussian', 'dipole'):
        raise ValueError(f"location_method={location_method!r} is not valid for P1-only extraction. "
                         "Use 'auto', 'gaussian' or 'dipole'.")

    data = np.asarray(data)
    if data.ndim == 1:
        data = data[:, np.newaxis]
    n_samples, n_channels = data.shape
    n_pulses = len(p1_idc)
    if extraction_method == 'pca' and n_channels < 2:
        raise ValueError("PCA extraction requires multi-channel data")
    half = int(window_length * rate / 1e6) // 2
    profile_half = 2

    eod_waveforms = []
    out_channels = np.zeros(n_pulses, dtype=int)
    p1_amplitudes = np.zeros(n_pulses)
    locations = np.zeros(n_pulses)
    fft_peak_freqs = np.zeros(n_pulses)
    for i in range(n_pulses):
        start = int(p1_idc[i]) - half
        end = int(p1_idc[i]) + half + 1
        window = data[max(0, start):min(n_samples, end), :]
        window = np.pad(window, ((max(0, -start), max(0, end - n_samples)), (0, 0)), mode='edge')
        window = window - np.median(window, axis=0)

        if extraction_method == 'pca':
            snippet, _, _, out_channels[i], _ = _extract_pca_waveform(
                window, pca_component=pca_component, interp_points=pca_interp_points,
                apply_common_average=False)
        else:
            out_channels[i] = channels[i]
            snippet = window[:, channels[i]]
        p1_amplitudes[i] = snippet[half]

        profile_window = window[half - profile_half:half + profile_half + 1, :]
        ch_amps = profile_window[np.argmax(np.abs(profile_window), axis=0), np.arange(n_channels)]
        if n_channels < 2:
            locations[i] = 0.0
        elif location_method == 'dipole':
            locations[i] = _fit_dipole_location(ch_amps)[0]
        else:
            locations[i], _ = _fit_gaussian_profile(ch_amps)
            if location_method == 'auto' and np.any(np.diff(np.sign(ch_amps)) != 0):
                dipole_loc, _, dipole_success = _fit_dipole_location(ch_amps)
                if dipole_success:
                    locations[i] = dipole_loc

        if interp_factor > 1:
            grid = np.arange((len(snippet) - 1) * interp_factor + 1) / interp_factor
            snippet = interp1d(np.arange(len(snippet)), snippet, kind='cubic')(grid)
        fft_peak_freqs[i] = calc_halfpower_freq(snippet, rate * interp_factor)
        eod_waveforms.append(snippet)

    snippet_p1_idc = np.full(n_pulses, half * interp_factor, dtype=int)
    eod_widths = calc_fwhm_width(eod_waveforms, snippet_p1_idc, rate, interp_factor)
    minus_one = np.full(n_pulses, -1, dtype=int)

    return (eod_waveforms, np.abs(p1_amplitudes), eod_widths, out_channels,
            np.full(n_pulses, 2 if extraction_method == 'pca' else 0, dtype=int), snippet_p1_idc, minus_one.copy(),
            np.asarray(p1_idc, dtype=int), minus_one.copy(),
            np.where(p1_amplitudes >= 0, 'HP', 'HN'), np.ones(n_pulses), fft_peak_freqs, locations,
            np.array([len(s) for s in eod_waveforms], dtype=int), minus_one.copy(), minus_one.copy(),
            p1_amplitudes)


def _select_differential_channel_pointwise(data, n_channels, peaks, troughs, symmetry_threshold=0.3):
    """
    Select the best differential channel from multi-channel data.
    Modified version - this one only uses peak and trough (instead of waveform snippet)
    
    Parameters
    ----------
    data : 2-D array
        Multi-channel data
    n_channels : int
        Number of channels
    peaks : 1-D array
        Peak indices of pulses
    troughs : 1-D array
        Trough indices of pulses
    
    Returns
    -------
    eod_chan : 1-D array
        Selected differential channel-pair index, or -1 if no reliable flip found (noise).
        Has no single-ended fallback - use `_select_best_singleended_channel()` instead
        when `extraction_method='single_channel'`.
    is_differential : 1-D array
        1 if a reliable polarity flip was found, -1 if not (noise)
    amps : 1-D array
        Amplitudes for each channel
    cor_coeffs : 2-D array
        Sign test between neighbouring channels: sign of the product of their signed
        peak-minus-trough differences (-1 = polarity flip, +1 = same polarity, 0 = undefined).
        With two points per channel this is what the correlation coefficient reduces to.
        The requirement of a flip in the differential channels (against shadow artifacts) needs at
        least 3 channels and is skipped for 2 channels.
    """
    n_pulses = len(peaks)
    amps = np.zeros((n_pulses, n_channels))  # Initialize 2D array
    # Sign tests between neighbouring channels (+1 same polarity, -1 flipped, 0 undefined)
    cor_coeffs = np.zeros((n_pulses, max(0, n_channels - 1)))
    cor_coeffs_diff = np.zeros((n_pulses, max(0, n_channels - 2)))
    amps_diff_all = np.zeros((n_pulses, max(0, n_channels - 1)))
    eod_chan = np.zeros(n_pulses, dtype=int)
    is_differential = np.zeros(n_pulses, dtype=int)

    # Only the peak-to-trough differences are needed. With two points per channel the
    # "correlation" of two neighbouring channels is +-1, i.e. exactly the sign of the product of
    # their differences (0 if either difference is 0), so the sign is computed directly.
    valid_pulses = (np.asarray(peaks) >= 0) & (np.asarray(troughs) >= 0)  # invalid indices are skipped
    rows_peak = data[np.asarray(peaks)[valid_pulses], :]
    rows_trough = data[np.asarray(troughs)[valid_pulses], :]
    signed = rows_trough - rows_peak
    amps[valid_pulses] = np.abs(signed)
    if n_channels > 1:
        cor_coeffs[valid_pulses] = np.sign(signed[:, :-1] * signed[:, 1:])
        signed_diff = np.diff(rows_trough, axis=1) - np.diff(rows_peak, axis=1)  # differential channels
        amps_diff_all[valid_pulses] = np.abs(signed_diff)
        if n_channels > 2:
            cor_coeffs_diff[valid_pulses] = np.sign(signed_diff[:, :-1] * signed_diff[:, 1:])
    # With two channels there is a single differential channel, so a differential flip cannot exist
    # and cannot be required
    require_differential_flip = n_channels > 2

    for i in range(n_pulses):
        if peaks[i] < 0 or troughs[i] < 0:
            continue  # Skip invalid indices

        if n_channels > 1:
            amps_diff = amps_diff_all[i]

            # Find polarity flips (negative correlations)
            flips_raw = np.where(cor_coeffs[i,:] < 0)[0]
            # Reject shadow-artifact flips: a true differential flip has comparable amplitudes
            # on both sides; a shadow from a distant fish has one dominant channel (~7x the other)
            flips = np.array([
                j for j in flips_raw
                if max(amps[i, j], amps[i, j+1]) > 0 and
                   min(amps[i, j], amps[i, j+1]) / max(amps[i, j], amps[i, j+1]) >= symmetry_threshold
            ], dtype=int)
            flips_diff = np.where(cor_coeffs_diff[i,:] < 0)[0]

            if len(flips) > 1:
                # Multiple flips: choose the one with largest amplitude in differential data
                eod_chan[i] = flips[np.argmax(amps_diff[flips])]
                is_differential[i] = 1
            elif len(flips) == 0:
                # No flip anywhere: noise. Differential mode has no single-ended fallback -
                # use extraction_method='single_channel' / _select_best_singleended_channel() for that.
                eod_chan[i] = -1
                is_differential[i] = -1
            elif len(flips) == 1:
                # If there is no flip in differential channels, this is a noise pulse
                if require_differential_flip and len(flips_diff) == 0:
                    eod_chan[i] = -1
                    is_differential[i] = -1
                else:
                    # Single flip: use it
                    eod_chan[i] = flips[0]
                    is_differential[i] = 1

        else:
            # Single channel case
            eod_chan[i] = 0
            is_differential[i] = 0
        
    return eod_chan, is_differential, amps, cor_coeffs

def _select_best_channel_shuttlebox(data, n_channels, peaks, troughs):
    """
    Select the best differential channel from multi-channel shuttle-box recordings (all differential channels).
    Best channel = highest amplitude channel for each pulse, with no polarity flip detection.
    
    Parameters
    ----------
    data : 2-D array
        Multi-channel data
    n_channels : int
        Number of channels
    peaks : 1-D array
        Peak indices of pulses
    troughs : 1-D array
        Trough indices of pulses
    
    Returns
    -------
    eod_chan : 1-D array
        Selected channel index
    amps : 1-D array
        Amplitudes for each channel
    cor_coeffs : 2-D array
        Correlation coefficients between adjacent channels
    """
    n_pulses = len(peaks)
    amps = np.zeros((n_pulses, n_channels))  # Initialize 2D array
    cor_coeffs = np.zeros((n_pulses, n_channels - 1))
    eod_chan = np.zeros(n_pulses, dtype=int)

    for i in range(n_pulses):
        if peaks[i] < 0 or troughs[i] < 0:
            continue  # Skip invalid indices
        
        # Extract 2-point snippet = data at peak and trough
        snippet = data[[peaks[i], troughs[i]], :]  # Peak first, trough second

        # Calculate amplitudes for each channel using correct peak/trough rows
        amps[i, :] = abs(np.diff(snippet, axis = 0)[0])  # Store in 2D array

        if snippet.shape[0] > 1:  # Need at least 2 samples for correlation
            for j in range(n_channels - 1):
                if np.var(snippet[:, j]) > 0 and np.var(snippet[:, j+1]) > 0:
                    cor_coeffs[i, j] = np.corrcoef(snippet[:, j], snippet[:, j+1])[0, 1]
    
        # Find highest amplitude channel for each pulse
        eod_chan[i] = np.argmax(amps[i,:])

        
    return eod_chan, amps, cor_coeffs


def _estimate_differential_pulse_location(data, peak_idx, trough_idx, channel_idx, n_channels):
    """
    Estimate interpolated peak location for differential extraction.
    
    Uses amplitude weighting between adjacent channels to provide sub-electrode
    spatial resolution similar to PCA extraction.
    
    Parameters
    ----------
    data : 2-D array
        Multi-channel data
    peak_idx : int
        Index of peak in original data
    trough_idx : int
        Index of trough in original data
    channel_idx : int
        Index of first channel in differential pair
    n_channels : int
        Total number of channels
    
    Returns
    -------
    interpolated_location : float
        Continuous location estimate (channel_idx to channel_idx+1)
    """
    # For differential extraction, we use channel_idx and channel_idx+1
    # Extract the peak and trough values from both channels
    if channel_idx < 0 or channel_idx >= n_channels - 1:
        # Invalid channel or single-ended - use channel center
        return float(max(0, min(channel_idx, n_channels - 1)))
    
    try:
        # Stage 1 (fallback): parabolic model on the two single-ended channels of the flip pair.
        # |A_k| = a*(x0 - k)^2  =>  x0 - channel_idx = sqrt(A_j) / (sqrt(A_j) + sqrt(A_{j+1}))
        ch1_weight = np.sqrt(abs(data[peak_idx, channel_idx] - data[trough_idx, channel_idx]))
        ch2_weight = np.sqrt(abs(data[peak_idx, channel_idx + 1] - data[trough_idx, channel_idx + 1]))
        total_weight = ch1_weight + ch2_weight
        x0_coarse = channel_idx + (ch1_weight / total_weight if total_weight > 0 else 0.5)

        # Stage 2: weighted centroid over the flip pair and up to one neighbouring differential
        # pair on each side.  For each adjacent pair (k, k+1), the absolute differential
        # P1-P2 amplitude is diff_amp[k] = |v_k - v_{k+1}| where v_k is the signed
        # single-ended P1-P2 at channel k.  This quantity is largest at the flip pair and
        # falls off toward neighbours, but the left/right asymmetry encodes which side of
        # [channel_idx, channel_idx+1] x0 lies on.
        j = channel_idx
        k_lo = max(0, j - 1)
        k_hi = min(n_channels - 2, j + 1)  # inclusive upper bound for pair index

        w_sum = 0.0
        wx_sum = 0.0
        for k in range(k_lo, k_hi + 1):
            v_k  = data[peak_idx, k]     - data[trough_idx, k]
            v_k1 = data[peak_idx, k + 1] - data[trough_idx, k + 1]
            diff_amp = abs(v_k - v_k1)
            midpoint = k + 0.5
            w_sum  += diff_amp
            wx_sum += diff_amp * midpoint

        if w_sum > 0:
            return wx_sum / w_sum
        return x0_coarse

    except (IndexError, ValueError):
        return channel_idx + 0.5

def _first_sign_change(amplitudes):
    """
    Locate the first sign change of a per-channel amplitude profile, ignoring exact zeros
    (e.g. zero-filled dead channels, for which np.sign gives 0 and would count as a change).

    Returns
    -------
    (i0, i1) : tuple of int, or None
        Indices of the two neighbouring non-zero channels with opposite signs; None if the
        profile has no sign change.
    """
    nonzero = np.flatnonzero(amplitudes)
    if len(nonzero) < 2:
        return None
    signs = np.sign(amplitudes[nonzero])
    changes = np.flatnonzero(signs[:-1] != signs[1:])
    if len(changes) == 0:
        return None
    return int(nonzero[changes[0]]), int(nonzero[changes[0] + 1])


def _signed_pulse_amplitudes(data, ref_p1_idx, ref_p2_idx, margin=None):
    """
    Signed peak-to-peak amplitude of the pulse on every channel.

    The window spans the whole reference P1-P2 pair plus `margin` samples on each side, so
    that cross-channel timing offsets of the extrema do not matter. The amplitude is
    max - min within the window; its sign is that of the best-lag cross-correlation (within
    +-margin samples) with the channel of largest amplitude, i.e. negative on channels where the
    pulse is polarity-flipped (bipolar field). A pulse with the same sign on all channels
    (monophasic) therefore gives a profile of one sign.

    Parameters
    ----------
    data : 2-D array
        Multi-channel recording (samples x channels).
    ref_p1_idx, ref_p2_idx : int
        Reference peak/trough sample indices of the pulse.
    margin : int, optional
        Samples added on each side of the pair (default max(3, |P2 - P1| // 2)).

    Returns
    -------
    ch_amps : 1-D array, shape (n_channels,)
        Signed amplitudes (positive = same polarity as the strongest channel).
    """
    if margin is None:
        margin = max(3, abs(ref_p2_idx - ref_p1_idx) // 2)
    lo = max(0, min(ref_p1_idx, ref_p2_idx) - margin)
    hi = min(data.shape[0], max(ref_p1_idx, ref_p2_idx) + margin + 1)
    segment = data[lo:hi, :]
    amplitudes = segment.max(axis=0) - segment.min(axis=0)
    template = segment[:, int(np.argmax(amplitudes))]
    template = template - np.median(template)
    centre = len(segment) - 1
    signs = np.ones(segment.shape[1])
    for ch in range(segment.shape[1]):
        correlation = np.correlate(segment[:, ch] - np.median(segment[:, ch]), template, mode='full')
        lags = correlation[max(0, centre - margin):centre + margin + 1]
        best = lags[np.argmax(np.abs(lags))]
        if best < 0:
            signs[ch] = -1
    return signs * amplitudes


def _estimate_gaussian_pulse_location(data, ref_p1_idx, ref_p2_idx, n_channels):
    """
    Estimate pulse location along a linear electrode array by fitting a Gaussian
    to the per-channel absolute P1-P2 amplitude profile.

    The signed per-channel amplitude is obtained with `_signed_pulse_amplitudes`
    (window over the whole pair plus a margin, sign from the correlation with the strongest
    channel). A Gaussian is fitted to the absolute values; the peak position x0 is the
    location estimate.
    Falls back to an amplitude-weighted centroid if the fit fails or goes out of bounds.

    Parameters
    ----------
    data : 2-D array
        Multi-channel recording (samples x channels).
    ref_p1_idx : int
        Reference P1 sample index in the full recording (from best differential channel).
    ref_p2_idx : int
        Reference P2 sample index in the full recording (from best differential channel).
    n_channels : int
        Number of recording channels.

    Returns
    -------
    location : float
        Estimated fish location in electrode units [0, n_channels-1].
    ch_amps : 1-D array, shape (n_channels,)
        Signed P1-P2 amplitude at each channel (positive = same polarity as the strongest channel).
    fit_success : bool
        True if Gaussian fit converged and x0 is within array bounds.
    """
    ch_amps = _signed_pulse_amplitudes(data, ref_p1_idx, ref_p2_idx)
    location, fit_success = _fit_gaussian_profile(ch_amps)
    return location, ch_amps, fit_success


def _fit_gaussian_profile(ch_amps):
    """
    Fit a Gaussian to the absolute per-channel amplitude profile; the peak position is the
    location in electrode units. Falls back to the amplitude-weighted centroid if the fit
    fails or leaves the array.

    Returns
    -------
    location : float
    fit_success : bool
    """
    n_channels = len(ch_amps)
    abs_amps = np.abs(ch_amps)
    electrode_positions = np.arange(n_channels, dtype=float)
    peak_ch = int(np.argmax(abs_amps))

    def gaussian(x, x0, sigma, A):
        return A * np.exp(-0.5 * ((x - x0) / sigma) ** 2)

    try:
        p0 = [float(peak_ch), 1.5, float(abs_amps[peak_ch])]
        bounds = ([-0.5, 0.3, 0.0], [n_channels - 0.5, float(n_channels), np.inf])
        popt, _ = curve_fit(gaussian, electrode_positions, abs_amps,
                            p0=p0, bounds=bounds, maxfev=500)
        x0 = float(popt[0])
        if -0.5 <= x0 <= n_channels - 0.5:
            return x0, True
    except (RuntimeError, ValueError):
        pass
    total = abs_amps.sum()
    weighted_loc = float(np.dot(electrode_positions, abs_amps) / total) if total > 0 else float(peak_ch)
    return weighted_loc, False


def _fit_dipole_location(spatial_amplitudes, ignore_zeros=False):
    """
    Fit a 1-D dipole model to the signed PCA spatial amplitude profile to estimate
    fish location along the electrode array.

    The model is the potential along a line at perpendicular distance d from a
    current dipole located at x0:

        V(x) = A * (x - x0) / ((x - x0)^2 + d^2)^(3/2)

    The zero-crossing x0 is the fish position. d is the depth of the fish
    perpendicular to the electrode axis. The sign convention on spatial_amplitudes
    must already be normalised (positive loading on the channel with largest absolute
    value) before calling, which `_extract_pca_waveform` guarantees.

    Parameters
    ----------
    spatial_amplitudes : 1-D array, shape (N,)
        Signed PCA spatial amplitudes at each electrode (electrode index 0..N-1).
    ignore_zeros : bool, optional
        If True, channels with an amplitude of exactly 0 (e.g. zero-filled dead channels) are
        left out of the fit and of the sign-change search for the initial position (default
        False: all channels, as in the PCA and P1-only routes).

    Returns
    -------
    x0 : float
        Estimated fish location in electrode-index units [–1, N].
    d : float
        Estimated fish depth in electrode-index units (> 0).
    fit_success : bool
        True if the fit converged and x0 is within [–0.5, N – 0.5].
    """
    N = len(spatial_amplitudes)
    electrode_positions = np.arange(N, dtype=float)
    if ignore_zeros:
        fit_idx = np.flatnonzero(spatial_amplitudes)
        if len(fit_idx) < 4:
            return float(electrode_positions[np.argmax(np.abs(spatial_amplitudes))]), 1.0, False
        x_fit = electrode_positions[fit_idx]
        y_fit = spatial_amplitudes[fit_idx]
    else:
        x_fit = electrode_positions
        y_fit = spatial_amplitudes

    def dipole_model(x, x0, d, A):
        return A * (x - x0) / ((x - x0) ** 2 + d ** 2) ** 1.5

    # Initial x0: interpolated zero-crossing between sign-change neighbours
    if ignore_zeros:
        sign_change = _first_sign_change(spatial_amplitudes)
        if sign_change is not None:
            idx, idx_next = sign_change
            a0 = np.abs(spatial_amplitudes[idx])
            a1 = np.abs(spatial_amplitudes[idx_next])
            x0_guess = idx + (idx_next - idx) * a0 / (a0 + a1 + 1e-12)
        else:
            x0_guess = float(x_fit[np.argmin(np.abs(y_fit))])
    else:
        signs = np.sign(spatial_amplitudes)
        sign_changes = np.where(np.diff(signs) != 0)[0]
        if len(sign_changes) > 0:
            idx = sign_changes[0]
            a0 = np.abs(spatial_amplitudes[idx])
            a1 = np.abs(spatial_amplitudes[idx + 1])
            x0_guess = idx + a0 / (a0 + a1 + 1e-12)
        else:
            x0_guess = float(electrode_positions[np.argmin(np.abs(spatial_amplitudes))])

    # Initial d: the peak is at x0 ± d/sqrt(2), so d ≈ |peak_pos - x0| * sqrt(2)
    peak_fit = int(np.argmax(np.abs(y_fit)))
    peak_pos = float(x_fit[peak_fit])
    dist_to_peak = abs(peak_pos - x0_guess)
    d_guess = max(dist_to_peak * np.sqrt(2), 0.5)

    # Initial A from model evaluated at peak with initial params
    denom = (peak_pos - x0_guess) ** 2 + d_guess ** 2
    A_pred = denom ** 1.5 / (peak_pos - x0_guess + 1e-12)
    A_guess = float(y_fit[peak_fit]) * A_pred

    p0 = [x0_guess, d_guess, A_guess]
    bounds = ([-1.0, 0.1, -np.inf], [float(N), float(N + 1), np.inf])

    try:
        popt, _ = curve_fit(dipole_model, x_fit, y_fit,
                            p0=p0, bounds=bounds, maxfev=1000)
        x0 = float(popt[0])
        d = float(popt[1])
        if -0.5 <= x0 <= N - 0.5:
            return x0, d, True
        else:
            return x0, d, False
    except (RuntimeError, ValueError):
        return x0_guess, d_guess, False


def _estimate_location_dipole_or_gaussian(data, ref_p1_idx, ref_p2_idx, n_channels):
    """
    Estimate single-ended pulse location along the electrode array. Prefers a Gaussian fit
    on the per-channel signed amplitude profile - appropriate for the unipolar amplitude
    falloff-with-distance typical of single-ended monophasic recordings. Only falls back to
    the dipole model (`_fit_dipole_location`, more physically accurate for a genuine bipolar
    field) when the amplitude profile actually crosses zero across the array - otherwise the
    dipole fit has no real zero-crossing to anchor on and converges to a meaningless position
    (confirmed empirically: a pure amplitude-falloff profile with no sign change pulls the
    dipole fit toward whichever channel has the smallest amplitude).

    Parameters
    ----------
    data : 2-D array
        Multi-channel recording (samples x channels).
    ref_p1_idx : int
        Reference P1 sample index in the full recording.
    ref_p2_idx : int
        Reference P2 sample index in the full recording.
    n_channels : int
        Number of recording channels.

    Returns
    -------
    location : float
        Estimated location in electrode units [0, n_channels-1].
    """
    gaussian_loc, ch_amps, _ = _estimate_gaussian_pulse_location(data, ref_p1_idx, ref_p2_idx, n_channels)
    has_sign_change = _first_sign_change(ch_amps) is not None
    if has_sign_change:
        dipole_loc, _, dipole_success = _fit_dipole_location(ch_amps, ignore_zeros=True)
        if dipole_success:
            return dipole_loc
    return gaussian_loc


def _select_best_singleended_channel(data, n_channels, peaks, troughs, search_window=200):
    """
    Select the best single-ended channel for each pulse when `extraction_method='single_channel'`.
    Unlike `_select_differential_channel_pointwise()`, this never rejects a pulse as noise -
    every candidate is force-assigned to a channel; `filter_waveforms()` downstream is the
    sole quality gate. Picks the channel with the largest ABSOLUTE PEAK (not amplitude range,
    which can be inflated by DC drift/noise on a channel with no real pulse) within a window
    around each candidate, then re-detects the true dominant peak/trough on that channel within
    the same window - this allows for the pulse's apparent timing to shift slightly across
    channels (e.g. propagation delay for a large fish near one end of the array).

    Parameters
    ----------
    data : 2-D array
        Multi-channel recording (samples x channels).
    n_channels : int
        Number of channels.
    peaks : 1-D array
        Candidate peak indices.
    troughs : 1-D array
        Candidate trough indices.
    search_window : int, optional
        Margin (in samples) added on both sides of the candidate peak-trough pair; the window
        used both to pick the winning channel and to re-detect the dominant peak/trough on it
        (default 200).

    Returns
    -------
    eod_chan : 1-D array
        Winning channel index for each pulse (always a valid channel, never -1).
    is_differential : 1-D array
        Always 0 (single-ended) for every pulse.
    refined_peaks : 1-D array
        Re-detected peak index (on the winning channel) for each pulse.
    refined_troughs : 1-D array
        Re-detected trough index (on the winning channel) for each pulse.
    """
    n_pulses = len(peaks)
    n_samples = data.shape[0]
    eod_chan = np.zeros(n_pulses, dtype=int)
    is_differential = np.zeros(n_pulses, dtype=int)
    refined_peaks = np.zeros(n_pulses, dtype=int)
    refined_troughs = np.zeros(n_pulses, dtype=int)

    for i in range(n_pulses):
        pair_start = min(peaks[i], troughs[i])
        pair_end = max(peaks[i], troughs[i])
        win_start = max(0, pair_start - search_window)
        win_end = min(n_samples, pair_end + search_window + 1)
        window = data[win_start:win_end, :]

        winning_ch = int(np.argmax(np.max(np.abs(window), axis=0)))
        eod_chan[i] = winning_ch

        win_signal = window[:, winning_ch]
        local_idx = int(np.argmax(np.abs(win_signal)))
        dom_idx = win_start + local_idx

        if win_signal[local_idx] >= 0:
            refined_peaks[i] = dom_idx
            refined_troughs[i] = win_start + int(np.argmin(win_signal))
        else:
            refined_troughs[i] = dom_idx
            refined_peaks[i] = win_start + int(np.argmax(win_signal))

    return eod_chan, is_differential, refined_peaks, refined_troughs


def _extract_pca_waveform(snippet_multichannel, pca_component=0, interp_points=300, 
                         apply_common_average=True):
    """
    Extract EOD waveform using PCA-based noise reduction with 1D spatial interpolation.
    
    This method implements the approach from Zlenko et al. (2024) which uses PCA decomposition
    to separate signal from noise, followed by cubic spline interpolation for high spatial
    resolution along the linear electrode array.
    
    Parameters
    ----------
    snippet_multichannel : 2-D array
        Multi-channel snippet data (M samples × N channels)
    pca_component : int
        Which principal component to use (default 0 = first component with highest variance)
    interp_points : int
        Number of points for 1D spatial interpolation (default 100)
    apply_common_average : bool
        Whether to subtract common-mode signal before PCA (default True)
    
    Returns
    -------
    waveform_interpolated : 1-D array
        PCA-reconstructed waveform with spatial interpolation
    spatial_amplitudes : 1-D array
        Scaled amplitudes at each original electrode position
    explained_variance_ratio : float
        Proportion of variance explained by the selected component
    peak_electrode_channel : int
        Index of the electrode with the highest spatial amplitude (0 to N-1)
    peak_interpolated_location : float
        Interpolated continuous location of peak amplitude along electrode array (0.0 to N-1)
        Provides sub-electrode spatial resolution for peak localization
    """
    from scipy.interpolate import CubicSpline
    
    M, N = snippet_multichannel.shape  # M time samples, N channels
    
    if N < 2:
        raise ValueError("PCA extraction requires at least 2 channels")
    
    # Step 1: Common-mode suppression (optional but recommended)
    if apply_common_average:
        common_avg = np.mean(snippet_multichannel, axis=1, keepdims=True)
        D = snippet_multichannel - common_avg
    else:
        D = snippet_multichannel.copy()
    
    # Step 2: Calculate covariance matrix and perform PCA
    # Covariance of channels (N×N matrix)
    cov_matrix = np.cov(D.T)
    
    # Step 3: Compute eigenvectors and eigenvalues
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    # Sort by eigenvalues (descending order)
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Calculate explained variance ratio
    explained_variance_ratio = eigenvalues[pca_component] / np.sum(eigenvalues)
    
    # Step 4: Calculate projections P = D · C
    # Each column of P is a temporal signal (M samples)
    P = D @ eigenvectors
    
    # Step 5: Select target projection (typically first component)
    pk = P[:, pca_component]  # Shape: (M,)
    ck = eigenvectors[:, pca_component]  # Shape: (N,)

    # Enforce consistent sign convention: the channel with the largest absolute loading is
    # always positive. np.linalg.eigh gives no sign guarantee — it can flip the eigenvector
    # sign between pulses depending on numerics, which mirrors the spatial amplitude profile
    # and causes the peak location to jump randomly between opposite ends of the array.
    if ck[np.argmax(np.abs(ck))] < 0:
        ck = -ck
        pk = -pk

    # Step 6: Dimensional scaling - convert to physical units
    # φk = max(|pk|) · ck gives amplitudes at each electrode
    max_proj = np.max(np.abs(pk))
    spatial_amplitudes = max_proj * ck  # Shape: (N,)

    # Step 7: 1D Spatial Interpolation along electrode array
    electrode_positions = np.arange(N)
    interp_positions = np.linspace(0, N-1, interp_points)

    # Fit the absolute amplitude envelope (always non-negative).
    # bc_type='natural' sets second derivatives to zero at the endpoints, preventing the
    # spline from curving upward past the last data point — the main cause of location
    # estimates sticking at edge electrodes.
    cs = CubicSpline(electrode_positions, np.abs(spatial_amplitudes), bc_type='natural')
    amplitudes_interpolated = cs(interp_positions)
    amplitudes_interpolated = np.clip(amplitudes_interpolated, 0, None)

    peak_spatial_idx = np.argmax(amplitudes_interpolated)

    # Return the temporal waveform scaled by the spatial amplitude at peak location
    waveform_interpolated = pk * (amplitudes_interpolated[peak_spatial_idx] / max_proj)

    # Determine which physical electrode has the highest amplitude
    peak_electrode_channel = np.argmax(np.abs(spatial_amplitudes))

    # Dipole fit gives the fish's actual position (zero-crossing of the bipolar profile),
    # which is more accurate than the spline peak-of-envelope approach (biased toward the
    # nearest electrode rather than the true fish depth-corrected position).
    # Fall back to the spline-envelope peak if the dipole fit fails.
    dipole_x0, _, dipole_success = _fit_dipole_location(spatial_amplitudes)
    if dipole_success:
        peak_interpolated_location = dipole_x0
    else:
        peak_interpolated_location = peak_spatial_idx * (N - 1) / (interp_points - 1)

    return waveform_interpolated, spatial_amplitudes, explained_variance_ratio, peak_electrode_channel, peak_interpolated_location


def calc_fft_peak(signal, rate, lower_thresh=0, upper_thresh=100000, zero_padding_factor=100):
    """
    Calculate the frequency with the highest power in the signal using FFT with zero-padding.

    Parameters
    ----------
    signal : 1-D array
        The input signal to analyze.
    rate : int
        The sample rate of the signal.
    lower_thresh : float, optional
        The lower threshold frequency (default is 0).
    upper_thresh : float, optional
        The upper threshold frequency (default is 100000).
    zero_padding_factor : int, optional
        The factor by which to zero-pad the signal (default is 10).

    Returns
    -------
    peak_freq : float
        The frequency with the highest power in the signal.
    """
    # Zero-pad the signal. The input is real, so only the positive-frequency half is computed
    # (rfft); bins up to (n-1)//2 are the strictly positive frequencies below Nyquist, the same
    # set that the positive-frequency mask of the full FFT selected.
    padded_length = len(signal) * zero_padding_factor
    n_positive = (padded_length - 1) // 2
    fft_spectrum = np.fft.rfft(signal, n=padded_length)[:n_positive + 1]
    freqs = np.fft.rfftfreq(padded_length, 1/rate)[:n_positive + 1]

    # Only consider positive frequencies and within specified range
    valid_idx = np.where((freqs > lower_thresh) & (freqs < upper_thresh))
    peak_freq = freqs[valid_idx][np.argmax(np.abs(fft_spectrum[valid_idx]))]

    return peak_freq

def calc_halfpower_freq(signal, rate, zero_padding_factor=100):
    """
    Upper half-power (-3 dB) frequency of the signal's power spectrum: the first frequency
    above the spectral maximum where power drops below half of the maximum.

    A monophasic pulse has a low-pass spectrum whose maximum sits at DC, so the argmax
    frequency (`calc_fft_peak`) is meaningless there; this bandwidth measure tracks the
    pulse duration instead (about 0.44 / FWHM for a Gaussian pulse).
    """
    padded_length = len(signal) * zero_padding_factor
    power = np.abs(np.fft.rfft(signal, n=padded_length)) ** 2
    freqs = np.fft.rfftfreq(padded_length, 1 / rate)
    peak = int(np.argmax(power))
    below = np.where(power[peak:] < power[peak] / 2)[0]
    return float(freqs[peak + below[0]]) if len(below) > 0 else float(freqs[-1])


def calc_fwhm_width(eod_waveforms, snippet_p1_idc, rate, interp_factor=1):
    """
    Calculate the full width at half maximum (FWHM) of the dominant phase (P1) for each
    waveform. Intended for monophasic (electric eel) pulses, where peak-to-trough distance
    does not represent the true pulse duration since the second phase is small and close by.

    Parameters
    ----------
    eod_waveforms : list of 1-D arrays
        Variable-length waveform snippets, as returned by extract_pulse_snippets().
    snippet_p1_idc : 1-D array
        Index of the dominant phase (P1) within each snippet, as returned by
        extract_pulse_snippets().
    rate : int
        Sample rate of the original signal (before interpolation).
    interp_factor : int, optional
        Interpolation factor applied to the waveforms (default 1, no interpolation).

    Returns
    -------
    fwhm_widths : 1-D array
        FWHM width in microseconds for each waveform.
    """
    wf_rate = rate * interp_factor
    fwhm_widths = np.full(len(eod_waveforms), np.nan)

    for i, snippet in enumerate(eod_waveforms):
        p1_idx = snippet_p1_idc[i]
        if len(snippet) == 0 or p1_idx < 0 or p1_idx >= len(snippet):
            continue

        p1_val = snippet[p1_idx]
        half_max = abs(p1_val) / 2
        signed_snippet = snippet if p1_val >= 0 else -snippet

        # Search left from P1 for the half-max crossing
        left_idx = p1_idx
        while left_idx > 0 and signed_snippet[left_idx - 1] > half_max:
            left_idx -= 1
        if left_idx > 0:
            y0, y1 = signed_snippet[left_idx - 1], signed_snippet[left_idx]
            frac = (half_max - y0) / (y1 - y0) if (y1 - y0) != 0 else 0
            left_crossing = (left_idx - 1) + frac
        else:
            left_crossing = left_idx

        # Search right from P1 for the half-max crossing
        right_idx = p1_idx
        while right_idx < len(signed_snippet) - 1 and signed_snippet[right_idx + 1] > half_max:
            right_idx += 1
        if right_idx < len(signed_snippet) - 1:
            y0, y1 = signed_snippet[right_idx], signed_snippet[right_idx + 1]
            frac = (half_max - y0) / (y1 - y0) if (y1 - y0) != 0 else 0
            right_crossing = right_idx + frac
        else:
            right_crossing = right_idx

        fwhm_widths[i] = (right_crossing - left_crossing) * 1e6 / wf_rate

    return fwhm_widths

def calc_main_phase_fwhm(eod_waveforms, snippet_p1_idc, snippet_p2_idc, snippet_p3_idc, rate, interp_factor=1):
    """
    Calculate the full width at half maximum (FWHM) of the largest phase of each waveform.

    Unlike the distance between two phases (eod_width_us of bi-/triphasic pulses) this width
    does not depend on which neighbouring phase is the larger one (first or third phase of a
    triphasic pulse) and is not quantised to whole samples. The largest phase is chosen among
    the labelled phases (P1, P2 and, if found, P3) after subtracting a straight baseline through
    the two ends of the snippet.

    Parameters
    ----------
    eod_waveforms : list of 1-D arrays
        Variable-length waveform snippets, as returned by extract_pulse_snippets().
    snippet_p1_idc, snippet_p2_idc, snippet_p3_idc : 1-D arrays
        Indices of the labelled phases within each snippet. -1 (P2 of P1-only snippets, P3 not
        found) is ignored.
    rate : int
        Sample rate of the original signal (before interpolation).
    interp_factor : int, optional
        Interpolation factor applied to the waveforms (default 1, no interpolation).

    Returns
    -------
    fwhm_widths : 1-D array
        FWHM width of the largest phase in microseconds for each waveform (NaN if no labelled
        phase lies inside the snippet).
    """
    corrected_waveforms = []
    main_phase_idc = np.full(len(eod_waveforms), -1, dtype=int)

    for i, snippet in enumerate(eod_waveforms):
        snippet = np.asarray(snippet, dtype=float)
        if len(snippet) > 0:
            n_edge = min(10, len(snippet))
            snippet = snippet - np.linspace(np.mean(snippet[:n_edge]), np.mean(snippet[-n_edge:]), len(snippet))
            phase_idc = [int(idx) for idx in (snippet_p1_idc[i], snippet_p2_idc[i], snippet_p3_idc[i])
                         if 0 <= idx < len(snippet)]
            if len(phase_idc) > 0:
                main_phase_idc[i] = max(phase_idc, key=lambda idx: abs(snippet[idx]))
        corrected_waveforms.append(snippet)

    return calc_fwhm_width(corrected_waveforms, main_phase_idc, rate, interp_factor)

def detect_monophasic_pulses(data, rate, thresh, min_width_us=300, max_width_us=10000,
                              min_distance_us=2000, pair_search_us=None):
    """
    Detect monophasic (electric eel) pulses via simple threshold peak-finding, instead of
    thunderfish.pulses.detect_pulses()'s biphasic peak-trough slope-pairing model. Each
    pulse is the locally dominant extremum (positive or negative) above `thresh`; a
    companion extremum of the opposite polarity is located nearby so the output stays
    peak/trough-pair compatible with the rest of the pipeline (unify_across_channels,
    extract_pulse_snippets).

    Parameters
    ----------
    data : 1-D array
        Single-channel (or differential-pair) signal to detect pulses in.
    rate : int
        Sampling rate.
    thresh : float
        Minimum absolute amplitude for a candidate extremum.
    min_width_us, max_width_us : float, optional
        Pulse width bounds in microseconds, applied as a coarse rel_height=0.5 width
        pre-filter at detection time (default 300-10000).
    min_distance_us : float, optional
        Minimum time between two distinct pulses in microseconds (refractory period,
        default 2000). Weaker candidates within this distance of a stronger one are
        discarded (non-max suppression).
    pair_search_us : float, optional
        Window (in microseconds, each side of the dominant extremum) to search for the
        companion opposite-polarity extremum. Defaults to max_width_us.

    Returns
    -------
    peaks : 1-D array of int
        Indices of local maxima (one per pulse: the dominant extremum itself if
        positive-dominant, otherwise its companion).
    troughs : 1-D array of int
        Indices of local minima (one per pulse: the dominant extremum itself if
        negative-dominant, otherwise its companion).
    heights : 1-D array of float
        Absolute amplitude of the dominant extremum for each pulse.
    widths : 1-D array of int
        Width in samples (rel_height=0.5) of the dominant extremum, matching the units
        convention of thunderfish.pulses.detect_pulses().
    """
    if pair_search_us is None:
        pair_search_us = max_width_us

    min_distance_samp = max(1, int(min_distance_us * rate / 1e6))
    min_width_samp = max(1, int(min_width_us * rate / 1e6))
    max_width_samp = max(min_width_samp + 1, int(max_width_us * rate / 1e6))
    pair_search_samp = max(1, int(pair_search_us * rate / 1e6))

    pos_idx, pos_props = find_peaks(data, height=thresh, distance=min_distance_samp,
                                     width=(min_width_samp, max_width_samp), rel_height=0.5)
    neg_idx, neg_props = find_peaks(-data, height=thresh, distance=min_distance_samp,
                                     width=(min_width_samp, max_width_samp), rel_height=0.5)

    cand_idx = np.concatenate([pos_idx, neg_idx])
    if len(cand_idx) == 0:
        return (np.array([], dtype=int), np.array([], dtype=int),
                np.array([]), np.array([], dtype=int))

    cand_height = np.concatenate([pos_props['peak_heights'], neg_props['peak_heights']])
    cand_width = np.concatenate([pos_props['widths'], neg_props['widths']])
    cand_sign = np.concatenate([np.ones(len(pos_idx), dtype=int), -np.ones(len(neg_idx), dtype=int)])

    # Non-max suppression: strongest candidates win within min_distance_samp. A candidate is
    # accepted if no accepted position is closer than min_distance_samp, which only requires
    # checking the nearest accepted positions on each side.
    order = np.argsort(-cand_height)
    accepted_mask = np.zeros(len(cand_idx), dtype=bool)
    accepted_sorted = []
    for i in order:
        pos = int(cand_idx[i])
        k = bisect.bisect_left(accepted_sorted, pos)
        left_ok = k == 0 or pos - accepted_sorted[k - 1] >= min_distance_samp
        right_ok = k == len(accepted_sorted) or accepted_sorted[k] - pos >= min_distance_samp
        if left_ok and right_ok:
            accepted_mask[i] = True
            accepted_sorted.insert(k, pos)

    time_order = np.argsort(cand_idx[accepted_mask])
    dom_idx = cand_idx[accepted_mask][time_order]
    dom_height = cand_height[accepted_mask][time_order]
    dom_width = cand_width[accepted_mask][time_order]
    dom_sign = cand_sign[accepted_mask][time_order]

    peaks = np.zeros(len(dom_idx), dtype=int)
    troughs = np.zeros(len(dom_idx), dtype=int)
    for i in range(len(dom_idx)):
        idx, sign = dom_idx[i], dom_sign[i]
        win_start = max(0, idx - pair_search_samp)
        win_end = min(len(data), idx + pair_search_samp)
        window = data[win_start:win_end]
        if sign > 0:
            peaks[i] = idx
            troughs[i] = win_start + int(np.argmin(window))
        else:
            troughs[i] = idx
            peaks[i] = win_start + int(np.argmax(window))

    return peaks, troughs, dom_height, dom_width.astype(int)


def detect_pulses_envelope(data, rate, thresh=0.001, peak_window_us=1000,
                           shadow_us=5000, shadow_fraction=0.4, highpass_hz=8.0,
                           biphasic_merge_us=2000):
    """
    Detect monophasic (electric eel) pulses on the channel-wide envelope
    env = max over channels of |x_c - baseline_c|.

    One find_peaks pass on the envelope gives one candidate per pulse, independent of
    which channel is loudest. A local-dominance (shadow) rule then removes the flat
    inter-pulse plateau peaks that appear inside dense volleys: a candidate is dropped if
    it is below shadow_fraction times the largest candidate within +-shadow_us.

    Parameters
    ----------
    data : 2-D array (n_samples, n_channels)
        Single-ended channels (1-D input is treated as one channel).
    rate : float
        Sampling rate in Hz.
    thresh : float
        Minimum envelope height and prominence of a candidate.
    peak_window_us : float
        Minimum distance between two candidates in microseconds.
    shadow_us : float
        Half-width of the local-dominance window in microseconds.
    shadow_fraction : float
        Candidates below this fraction of the largest neighbour are dropped.
    highpass_hz : float or None
        Cutoff of the baseline-removal high-pass (SOS, zero phase); None disables it.
    biphasic_merge_us : float
        Two candidates closer than this with opposite polarity on the channel of the larger
        one are the two phases of one biphasic pulse; only the larger is kept. 0 disables it.

    Returns
    -------
    peaks : 1-D array of int
        Sample index of each pulse (P1, the envelope maximum).
    channels : 1-D array of int
        Channel with the largest |x - baseline| at each peak.
    signed_heights : 1-D array of float
        Baseline-corrected amplitude of that channel at the peak (sign = polarity).
    """
    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        data = data[:, np.newaxis]

    if highpass_hz is not None:
        sos = butter(2, highpass_hz, btype='highpass', fs=rate, output='sos')
        corrected = sosfiltfilt(sos, data, axis=0)
    else:
        corrected = data - np.median(data, axis=0)

    envelope = np.max(np.abs(corrected), axis=1)
    distance = max(1, int(round(peak_window_us * rate / 1e6)))
    peaks, _ = find_peaks(envelope, height=thresh, distance=distance, prominence=thresh)

    if len(peaks) == 0:
        return peaks.astype(int), np.array([], dtype=int), np.array([])

    shadow_samples = int(round(shadow_us * rate / 1e6))
    heights = envelope[peaks]
    keep = np.ones(len(peaks), dtype=bool)
    for i, peak in enumerate(peaks):
        lo = np.searchsorted(peaks, peak - shadow_samples)
        hi = np.searchsorted(peaks, peak + shadow_samples, side='right')
        keep[i] = heights[i] >= shadow_fraction * heights[lo:hi].max()
    peaks = peaks[keep]

    if biphasic_merge_us and biphasic_merge_us > 0 and len(peaks) > 1:
        merge_samples = biphasic_merge_us * rate / 1e6
        keep = np.ones(len(peaks), dtype=bool)
        last = 0
        for i in range(1, len(peaks)):
            if peaks[i] - peaks[last] > merge_samples:
                last = i
                continue
            if envelope[peaks[i]] >= envelope[peaks[last]]:
                larger, smaller = i, last
            else:
                larger, smaller = last, i
            channel = np.argmax(np.abs(corrected[peaks[larger]]))
            if corrected[peaks[larger], channel] * corrected[peaks[smaller], channel] < 0:
                keep[smaller] = False
                last = larger
            else:
                last = i
        peaks = peaks[keep]

    channels = np.argmax(np.abs(corrected[peaks]), axis=1)
    signed_heights = corrected[peaks, channels]
    return peaks.astype(int), channels.astype(int), signed_heights

def merge_shared_landmark_pulses(arrays_dict, tolerance=5, interp_factor=1):
    """
    Merge the two halves of a triphasic pulse that the detector returned as two pulses.

    A triphasic EOD (small P1, large P2, small P3) is often detected as two peak/trough pairs,
    (P1, P2) and (P2, P3), which share the large middle landmark. After extraction they appear
    as two pulses on the same or an adjacent channel whose second P1 lies within `tolerance` raw
    samples of the first pulse's P2. The first pair is kept as P1/P2 and the second pair's P2 is
    recorded as its P3 (final_p3_idc, snippet_p3_idc); the second pulse is dropped. The amplitude,
    width and amplitude ratio of the kept pulse are recomputed with P3 (largest phase and its
    larger neighbour). Two independent
    pulses cannot share an extremum, so no amplitude or shape test is needed.

    Parameters
    ----------
    arrays_dict : dict
        Arrays of remove_duplicates (final_peak_idc = P1, final_trough_idc = P2 in raw samples,
        snippet_trough_idc in interpolated snippet samples, eod_chan, waveform_lengths, ...).
    tolerance : int
        Maximum raw-sample distance between the first pulse's P2 and the second pulse's P1.
    interp_factor : int
        Interpolation factor of the snippets (raw sample distances are scaled by it).

    Returns
    -------
    filtered_arrays_dict : dict
    n_merged : int
    """
    p1 = np.asarray(arrays_dict['final_peak_idc'])
    p2 = np.asarray(arrays_dict['final_trough_idc'])
    chan = np.asarray(arrays_dict['eod_chan'])
    n = len(p1)
    min_p3_gap = 3   # raw samples: a trailing phase lies at least this far behind P2; closer means the same pair twice
    if n < 2:
        return arrays_dict, 0
    snippet_p3 = np.array(arrays_dict['snippet_p3_idc'], copy=True)
    final_p3 = np.array(arrays_dict['final_p3_idc'], copy=True)
    snippet_p2 = np.asarray(arrays_dict['snippet_trough_idc'])
    snippet_p1 = np.asarray(arrays_dict['snippet_peak_idc'])
    wf_lengths = np.asarray(arrays_dict['waveform_lengths'])
    waveforms = arrays_dict['eod_waveforms']
    eod_amps = np.array(arrays_dict['eod_amps'], copy=True)
    eod_widths = np.array(arrays_dict['eod_widths'], copy=True)
    amp_ratios = np.array(arrays_dict['amplitude_ratios'], copy=True)
    order = np.argsort(p1, kind='stable')
    keep = np.ones(n, dtype=bool)
    n_merged = 0
    for k in range(n - 1):
        i = order[k]
        if not keep[i]:
            continue
        for m in range(k + 1, n):
            j = order[m]
            if p1[j] - p2[i] > tolerance:
                break
            if not keep[j] or abs(int(chan[j]) - int(chan[i])) > 1 or abs(p1[j] - p2[i]) > tolerance:
                continue
            if p2[j] - p2[i] < min_p3_gap:
                # same labelled pair found twice (identical landmarks), not a trailing phase: left to the proximity dedup
                continue
            final_p3[i] = p2[j]
            p3_in_snippet = snippet_p2[i] + (p2[j] - p2[i]) * interp_factor
            snippet_p3[i] = p3_in_snippet if 0 <= p3_in_snippet < wf_lengths[i] else -1
            if snippet_p3[i] >= 0:
                # P3 is now known: amplitude, width and ratio of the largest phase and its larger neighbour
                old_sep = abs(int(snippet_p2[i]) - int(snippet_p1[i]))
                new_amp, new_sep, new_ratio = _main_phase_pair(
                    np.asarray(waveforms[i]), min(int(snippet_p1[i]), int(snippet_p2[i])), max(int(snippet_p1[i]), int(snippet_p2[i])), int(snippet_p3[i]))
                eod_amps[i] = new_amp
                amp_ratios[i] = new_ratio
                if old_sep > 0:
                    eod_widths[i] = eod_widths[i] * new_sep // old_sep   # width in us scales with the sample separation
            keep[j] = False
            n_merged += 1
            break
    if n_merged == 0:
        return arrays_dict, 0
    arrays_dict = arrays_dict.copy()
    arrays_dict['snippet_p3_idc'] = snippet_p3
    arrays_dict['final_p3_idc'] = final_p3
    arrays_dict['eod_amps'] = eod_amps
    arrays_dict['eod_widths'] = eod_widths
    arrays_dict['amplitude_ratios'] = amp_ratios
    filtered_arrays = {}
    for key, array in arrays_dict.items():
        if key == 'eod_waveforms':
            filtered_arrays[key] = [array[i] for i in range(len(array)) if keep[i]]
        elif np.ndim(array) > 0 and len(array) == n:
            filtered_arrays[key] = np.asarray(array)[keep]
        else:
            filtered_arrays[key] = array
    return filtered_arrays, n_merged

def remove_proximity_duplicates(arrays_dict, proximity_threshold=3):
    """
    Remove duplicates based on proximity: across channels and midpoint within threshold samples.
    
    Args:
        arrays_dict: Dictionary containing all arrays to filter
        proximity_threshold: Maximum sample difference to consider as duplicate
    
    Returns:
        filtered_arrays_dict: Dictionary with filtered arrays
        n_removed: Number of duplicates removed
    """
    final_midpoint_idc = arrays_dict['final_midpoint_idc']
    # eod_chan = arrays_dict['eod_chan']
    eod_amps = arrays_dict['eod_amps']

    # Sort by midpoint index so the sliding window can break early.
    # For each pulse i (in sorted order), advance j while the distance is within
    # the threshold — same-channel neighbours in that window are duplicates.
    # Only non-duplicate pulses are used as seeds (checked via unique_mask_sorted[i]).
    sort_order = np.argsort(final_midpoint_idc, kind='stable')
    sorted_midpoints = final_midpoint_idc[sort_order]
    sorted_amps = eod_amps[sort_order]          # need eod_amps from arrays_dict

    unique_mask_sorted = np.ones(len(sorted_midpoints), dtype=bool)
    i = 0
    while i < len(sorted_midpoints):
        # Collect all pulses within proximity_threshold of pulse i
        j = i + 1
        while j < len(sorted_midpoints) and sorted_midpoints[j] - sorted_midpoints[i] <= proximity_threshold:
            j += 1
        # Window is sorted_midpoints[i:j]
        if j > i + 1:
            window_amps = sorted_amps[i:j]
            best_in_window = i + np.argmax(window_amps)
            for k in range(i, j):
                if k != best_in_window:
                    unique_mask_sorted[k] = False
        i = j   # advance past the whole group

    # Map mask back to original (unsorted) order
    unique_mask = np.empty(len(final_midpoint_idc), dtype=bool)
    unique_mask[sort_order] = unique_mask_sorted

    n_removed = np.sum(~unique_mask)
    
    # Filter all arrays by the unique mask
    filtered_arrays = {}
    for key, array in arrays_dict.items():
        if key == 'eod_waveforms':
            filtered_arrays[key] = [array[i] for i in range(len(array)) if unique_mask[i]]
        else:
            # Check if array is multidimensional before applying mask
            if np.ndim(array) > 0:
                filtered_arrays[key] = array[unique_mask]
            else:
                # Keep scalar values unchanged
                filtered_arrays[key] = array
    
    return filtered_arrays, n_removed


def remove_exact_duplicates(arrays_dict, parameters):
    """
    Remove pulses with identical peak/trough indices, keeping the best quality pulse.
    
    Args:
        arrays_dict: Dictionary containing all arrays to filter
        parameters: Parameters dictionary for amplitude ratio bounds
    
    Returns:
        filtered_arrays_dict: Dictionary with filtered arrays
        n_removed: Number of duplicates removed
    """
    final_peak_idc = arrays_dict['final_peak_idc']
    final_trough_idc = arrays_dict['final_trough_idc']
    waveform_lengths = arrays_dict['waveform_lengths']
    eod_amps = arrays_dict['eod_amps']
    amplitude_ratios = arrays_dict['amplitude_ratios']
    
    def get_param(param_name):
        return parameters.get(param_name, parameters[param_name])
    
    # Create unique identifier for each pulse based on peak and trough indices
    unique_pulses = {}
    duplicate_indices = []
    
    for i in range(len(final_peak_idc)):
        pulse_key = (final_peak_idc[i], final_trough_idc[i])
        
        if pulse_key in unique_pulses:
            # Found duplicate - keep the one with better characteristics
            existing_idx = unique_pulses[pulse_key]
            
            # Comparison criteria (in order of importance):
            # 1. Smaller waveform length (more precise extraction)
            # 2. Higher amplitude (better signal quality)
            # 3. Better amplitude ratio (closer to expected range)
            
            current_length = waveform_lengths[i]
            existing_length = waveform_lengths[existing_idx]
            current_amp = eod_amps[i]
            existing_amp = eod_amps[existing_idx]
            current_ratio = amplitude_ratios[i]
            existing_ratio = amplitude_ratios[existing_idx]
            
            # Decide which one to keep
            keep_current = False
            
            if current_length != existing_length:
                # Prefer smaller length (more precise extraction)
                keep_current = current_length < existing_length
            elif current_amp != existing_amp:
                # If lengths are equal, prefer higher amplitude
                keep_current = current_amp > existing_amp
            else:
                # If both length and amplitude are equal, prefer better amplitude ratio
                # (closer to the middle of acceptable range)
                ratio_min = get_param('amplitude_ratio_min')
                ratio_max = get_param('amplitude_ratio_max')
                ratio_mid = (ratio_min + ratio_max) / 2
                
                current_ratio_distance = abs(current_ratio - ratio_mid)
                existing_ratio_distance = abs(existing_ratio - ratio_mid)
                keep_current = current_ratio_distance < existing_ratio_distance
            
            if keep_current:
                # Mark the existing one for removal and update the dictionary
                duplicate_indices.append(existing_idx)
                unique_pulses[pulse_key] = i
            else:
                # Mark the current one for removal
                duplicate_indices.append(i)
        else:
            # First occurrence of this peak/trough pair
            unique_pulses[pulse_key] = i
    
    n_removed = len(duplicate_indices)
    
    # Remove exact duplicates from all arrays and lists
    if duplicate_indices:
        # Create mask for non-duplicate indices
        non_duplicate_mask = np.ones(len(arrays_dict['eod_waveforms']), dtype=bool)
        non_duplicate_mask[duplicate_indices] = False
        
        # Filter all arrays and lists
        filtered_arrays = {}
                
        for key, array in arrays_dict.items():
            if key == 'eod_waveforms':
                filtered_arrays[key] = [array[i] for i in range(len(array)) if non_duplicate_mask[i]]
            else:
                # Check if array is multidimensional before applying mask
                if np.ndim(array) > 0:
                    filtered_arrays[key] = array[non_duplicate_mask]
                else:
                    # Keep scalar values unchanged
                    filtered_arrays[key] = array
                
    else:
        # No duplicates found, return original arrays
        filtered_arrays = arrays_dict.copy()
    
    return filtered_arrays, n_removed


def remove_duplicates(eod_snippets, eod_amps, eod_widths, eod_chan, is_differential,
                        snippet_peak_idc, snippet_trough_idc, raw_peak_idc, raw_trough_idc,
                        pulse_orientation, amp_ratios, fft_peak_freqs, pulse_locations, 
                        waveform_lengths, snippet_p3_idc, final_p3_idc, parameters):
    """
    Complete duplicate removal pipeline for EOD detection results.
    
    Args:
        All the arrays returned from extract_pulse_snippets()
        parameters: Parameters dictionary
    
    Returns:
        All filtered arrays in the same order as input
    """
    print(f"    Starting duplicate removal from {len(eod_snippets)} pulses")
    
    # Create arrays dictionary for easier handling
    arrays_dict = {
        'eod_waveforms': eod_snippets,
        'eod_amps': eod_amps,
        'eod_widths': eod_widths,
        'ch_amps': np.zeros((len(eod_snippets), 1)),  # Placeholder - needs actual implementation
        'ch_cor_coeffs': np.zeros((len(eod_snippets), 1)),  # Placeholder - needs actual implementation
        'eod_chan': eod_chan,
        'is_differential': is_differential,
        'snippet_peak_idc': snippet_peak_idc,
        'snippet_trough_idc': snippet_trough_idc,
        'snippet_midpoint_idc': (snippet_peak_idc + snippet_trough_idc) // 2,  # Calculate if needed
        'final_peak_idc': raw_peak_idc,
        'final_trough_idc': raw_trough_idc,
        'final_midpoint_idc': (raw_peak_idc + raw_trough_idc) // 2,
        'original_pulse_orientation': pulse_orientation,
        'amplitude_ratios': amp_ratios,
        'waveform_lengths': waveform_lengths,
        'fft_peak_freqs': fft_peak_freqs,
        'pulse_locations': pulse_locations,
        'snippet_p3_idc': snippet_p3_idc,
        'final_p3_idc': final_p3_idc
    }
    
    # Step 0 (biphasic only): fold the (P2, P3) half of a split triphasic pulse into its (P1, P2) half
    if parameters.get('pulse_mode', 'biphasic') != 'monophasic':
        arrays_dict, n_merged = merge_shared_landmark_pulses(
            arrays_dict, tolerance=parameters.get('duplicate_samples', 5),
            interp_factor=parameters.get('interp_factor', 1))
        print(f"    Merged {n_merged} split triphasic pulses (shared landmark)")

    # Step 1: Remove proximity-based duplicates
    arrays_dict, n_proximity_removed = remove_proximity_duplicates(arrays_dict, proximity_threshold=parameters.get('duplicate_samples'))
    print(f"    Removed {n_proximity_removed} proximity-based duplicate pulses")
    
    # Step 2: Remove exact duplicates
    arrays_dict, n_exact_removed = remove_exact_duplicates(arrays_dict, parameters)
    if n_exact_removed > 0:
        print(f"      Removing {n_exact_removed} exact duplicate pulses")
        print(f"      After exact duplicate removal: {len(arrays_dict['eod_waveforms'])} pulses")
    else:
        print(f"      No exact duplicates found")
    
    # Return filtered arrays in original order
    return (
        arrays_dict['eod_waveforms'],
        arrays_dict['eod_amps'], 
        arrays_dict['eod_widths'],
        arrays_dict['eod_chan'],
        arrays_dict['is_differential'],
        arrays_dict['snippet_peak_idc'],
        arrays_dict['snippet_trough_idc'],
        arrays_dict['final_peak_idc'],
        arrays_dict['final_trough_idc'],
        arrays_dict['original_pulse_orientation'],
        arrays_dict['amplitude_ratios'],
        arrays_dict['fft_peak_freqs'],
        arrays_dict['pulse_locations'],
        arrays_dict['waveform_lengths'],
        arrays_dict['snippet_p3_idc'],
        arrays_dict['final_p3_idc']
    )


def filter_waveforms(eod_waveforms, eod_widths, amplitude_ratios, fft_peak_freqs, rate,
                     dur_min=20, dur_max=300,
                     pp_r_min=0.1, pp_r_max=5,
                     fft_freq_min=1000, fft_freq_max=10000,
                     interp_factor=1, return_features=False,
                     return_filteredout_features=False,
                     return_params=False, use_amplitude_ratio=True,
                     eod_fwhm=None, fwhm_min=None, fwhm_max=None):
    """
    Filter variable-length waveforms based on duration, amplitude ratio, and FFT frequency.
    Updated to work with extract_pulse_snippets output format.

    Parameters
    ----------
    eod_waveforms : list of 1-D arrays
        List of variable-length EOD waveforms from extract_pulse_snippets.
    eod_widths : 1-D array
        Width in microseconds between peak and trough from extract_pulse_snippets.
    amplitude_ratios : 1-D array
        Peak-to-trough amplitude ratios from extract_pulse_snippets.
    fft_peak_freqs : 1-D array
        Pre-calculated FFT peak frequencies from extract_pulse_snippets.
    rate : int
        Sample rate of the original signal.
    dur_min : float, optional
        Minimum duration threshold in microseconds (default is 20).
    dur_max : float, optional
        Maximum duration threshold in microseconds (default is 300).
    pp_r_min : float, optional
        Minimum peak-to-peak ratio (default is 0.1).
    pp_r_max : float, optional
        Maximum peak-to-peak ratio (default is 5).
    fft_freq_min : float, optional
        Minimum FFT frequency threshold (default is 1000).
    fft_freq_max : float, optional
        Maximum FFT frequency threshold (default is 10000).
    interp_factor : int, optional
        Factor by which the signal is interpolated (default is 1).
    return_features : bool, optional
        Returns dataframe with waveform features if True.
    return_filteredout_features : bool, optional
        Returns dataframe with filtered out features if True.
    return_params : bool, optional
        Returns dataframe with filter parameters if True.
    use_amplitude_ratio : bool, optional
        If False, the amplitude ratio limits (pp_r_min, pp_r_max) are not applied (default True).
        Used for monophasic pulses, where the ratio is meaningless.
    eod_fwhm : 1-D array, optional
        FWHM of the largest phase in microseconds (calc_main_phase_fwhm). If given, the width
        criterion is fwhm_min <= eod_fwhm <= fwhm_max instead of dur_min <= eod_widths <= dur_max
        (the peak-trough distance of bi-/triphasic pulses is already limited by the detection).
    fwhm_min, fwhm_max : float, optional
        Limits of eod_fwhm in microseconds (needed if eod_fwhm is given).

    Returns
    -------
    keep_indices : 1-D array
        Indices of the kept waveforms.
    """
    n_snippets = len(eod_waveforms)
    wf_rate = rate * interp_factor

    # Use the pre-calculated eod_width (already in microseconds)
    wf_durs = eod_widths.copy()
    
    # Use the pre-calculated amplitude ratios
    wf_ratios = amplitude_ratios.copy()

    # Use the pre-calculated FFT peak frequencies
    fft_freqs = fft_peak_freqs.copy()

    # Apply filters (width criterion: FWHM of the largest phase if given, else eod_width)
    if eod_fwhm is not None:
        width_mask = (eod_fwhm >= fwhm_min) & (eod_fwhm <= fwhm_max)
    else:
        width_mask = (wf_durs >= dur_min) & (wf_durs <= dur_max)
    keep_mask = (
        width_mask &
        (fft_freqs >= fft_freq_min) & (fft_freqs <= fft_freq_max)
    )
    if use_amplitude_ratio:
        keep_mask = keep_mask & (wf_ratios >= pp_r_min) & (wf_ratios <= pp_r_max)

    keep_indices = np.where(keep_mask)[0]
    # eod_waveforms_keep = [eod_waveforms[i] for i in keep_indices]

    return_vars = [keep_indices]

    if return_features:
        features = pd.DataFrame({
            'pp_dur_us': wf_durs[keep_indices],
            'pp_ratio': wf_ratios[keep_indices],
            'fft_freq': fft_freqs[keep_indices]
        })
        return_vars.append(features)

    if return_filteredout_features:
        all_indices = np.arange(len(eod_waveforms))
        filtered_out_indices = np.setdiff1d(all_indices, keep_indices)
        filteredout_features = pd.DataFrame({
            'pp_dur_us': wf_durs[filtered_out_indices],
            'pp_ratio': wf_ratios[filtered_out_indices],
            'fft_freq': fft_freqs[filtered_out_indices]
        })
        return_vars.append(filteredout_features)

    if return_params:
        params = pd.DataFrame({
            'dur_min': [dur_min],
            'dur_max': [dur_max],
            'pp_r_min': [pp_r_min],
            'pp_r_max': [pp_r_max],
            'fft_freq_min': [fft_freq_min],
            'fft_freq_max': [fft_freq_max]
        })
        return_vars.append(params)

    return return_vars


def filter_waveforms_with_classifier(eod_waveforms, eod_widths, amplitude_ratios, fft_peak_freqs, rate,
                                    classifier=None, scaler=None,
                                    dur_min=20, dur_max=300,
                                    pp_r_min=0.1, pp_r_max=5,
                                    fft_freq_min=1000, fft_freq_max=10000,
                                    fish_probability_threshold=0.5,
                                    use_basic_filtering=True,
                                    interp_factor=1, return_features=False,
                                    return_filteredout_features=False,
                                    return_params=False, use_amplitude_ratio=True,
                                    eod_fwhm=None, fwhm_min=None, fwhm_max=None):
    """
    Enhanced waveform filtering using trained Random Forest classifier for fish vs noise discrimination.
    
    This function combines traditional threshold-based filtering with machine learning classification
    to improve pulse quality assessment.

    Parameters
    ----------
    eod_waveforms : list of 1-D arrays
        List of variable-length EOD waveforms from extract_pulse_snippets.
    eod_widths : 1-D array
        Width in microseconds between peak and trough from extract_pulse_snippets.
    amplitude_ratios : 1-D array
        Peak-to-trough amplitude ratios from extract_pulse_snippets.
    fft_peak_freqs : 1-D array
        Pre-calculated FFT peak frequencies from extract_pulse_snippets.
    rate : int
        Sample rate of the original signal.
    classifier : sklearn estimator, optional
        Pre-loaded trained classifier object. If None, uses basic filtering only.
    scaler : sklearn StandardScaler, optional
        Pre-loaded feature scaler object. Required if classifier is provided.
    dur_min : float, optional
        Minimum duration threshold in microseconds (default is 20).
    dur_max : float, optional
        Maximum duration threshold in microseconds (default is 300).
    pp_r_min : float, optional
        Minimum peak-to-peak ratio (default is 0.1).
    pp_r_max : float, optional
        Maximum peak-to-peak ratio (default is 5).
    fft_freq_min : float, optional
        Minimum FFT frequency threshold (default is 1000).
    fft_freq_max : float, optional
        Maximum FFT frequency threshold (default is 10000).
    fish_probability_threshold : float, optional
        Minimum probability threshold for classifying as fish (default is 0.5).
    use_basic_filtering : bool, optional
        Whether to apply basic threshold filtering before ML classification (default is True).
    interp_factor : int, optional
        Factor by which the signal is interpolated (default is 1).
    return_features : bool, optional
        Returns dataframe with waveform features if True.
    return_filteredout_features : bool, optional
        Returns dataframe with filtered out features if True.
    return_params : bool, optional
        Returns dataframe with filter parameters if True.
    use_amplitude_ratio : bool, optional
        If False, the amplitude ratio limits (pp_r_min, pp_r_max) are not applied in the basic
        filtering stage (default True). Used for monophasic pulses, where the ratio is meaningless.
    eod_fwhm : 1-D array, optional
        FWHM of the largest phase in microseconds (calc_main_phase_fwhm). If given, the width
        criterion of the basic filtering stage is fwhm_min <= eod_fwhm <= fwhm_max instead of dur_min <= eod_widths <= dur_max
        (the peak-trough distance of bi-/triphasic pulses is already limited by the detection).
        The classifier features still use eod_widths.
    fwhm_min, fwhm_max : float, optional
        Limits of eod_fwhm in microseconds (needed if eod_fwhm is given).

    Returns
    -------
    keep_indices : 1-D array
        Indices of the kept waveforms.
    [features] : pandas.DataFrame, optional
        Features of kept waveforms if return_features=True.
    [filteredout_features] : pandas.DataFrame, optional
        Features of filtered out waveforms if return_filteredout_features=True.
    [params] : pandas.DataFrame, optional
        Filter parameters if return_params=True.
    """
    
    print(f"    Enhanced filtering: {len(eod_waveforms)} pulses to evaluate")
    
    n_snippets = len(eod_waveforms)
    wf_rate = rate * interp_factor

    # Use the pre-calculated features
    wf_durs = eod_widths.copy()
    wf_ratios = amplitude_ratios.copy()
    fft_freqs = fft_peak_freqs.copy()

    # Initialize keep mask - start with all True
    keep_mask = np.ones(n_snippets, dtype=bool)
    
    # Track filtering stages
    filtering_stages = {
        'initial': n_snippets,
        'after_basic': n_snippets,
        'after_ml': n_snippets
    }

    # Stage 1: Basic threshold filtering (if enabled)
    if use_basic_filtering:
        if eod_fwhm is not None:
            width_mask = (eod_fwhm >= fwhm_min) & (eod_fwhm <= fwhm_max)
        else:
            width_mask = (wf_durs >= dur_min) & (wf_durs <= dur_max)
        basic_mask = (
            width_mask &
            (fft_freqs >= fft_freq_min) & (fft_freqs <= fft_freq_max)
        )
        if use_amplitude_ratio:
            basic_mask = basic_mask & (wf_ratios >= pp_r_min) & (wf_ratios <= pp_r_max)
        keep_mask = keep_mask & basic_mask
        filtering_stages['after_basic'] = np.sum(keep_mask)
        print(f"    Basic filtering: {filtering_stages['initial'] - filtering_stages['after_basic']} pulses removed")

    # Stage 2: Machine Learning Classification (if classifier available)
    ml_predictions = None
    ml_probabilities = None
    
    if classifier is not None and scaler is not None:
        try:
            print(f"    Applying ML classification for fish vs noise discrimination")
            
            # Prepare features for classification
            # Note: feature order should be ['eod_width_us', 'fft_freq_max', 'eod_amplitude_ratio']
            classification_features = np.column_stack([
                wf_durs,      # eod_width_us
                fft_freqs,    # fft_freq_max  
                wf_ratios     # eod_amplitude_ratio
            ])
            
            # Remove any NaN values for classification
            valid_feature_mask = ~np.any(np.isnan(classification_features), axis=1)
            
            if np.sum(valid_feature_mask) > 0:
                # Scale features
                features_scaled = scaler.transform(classification_features[valid_feature_mask])
                
                # Predict probabilities
                probabilities = classifier.predict_proba(features_scaled)
                fish_probabilities = probabilities[:, 1]  # Probability of being fish (class 1)
                
                # Create full probability array
                ml_probabilities = np.full(n_snippets, np.nan)
                ml_probabilities[valid_feature_mask] = fish_probabilities
                
                # Apply probability threshold
                ml_mask = np.ones(n_snippets, dtype=bool)  # Default to keep
                ml_mask[valid_feature_mask] = fish_probabilities >= fish_probability_threshold
                
                # Combine with existing keep mask
                keep_mask = keep_mask & ml_mask
                
                filtering_stages['after_ml'] = np.sum(keep_mask)
                ml_removed = filtering_stages['after_basic'] - filtering_stages['after_ml']
                print(f"    ML classification: {ml_removed} additional pulses removed (noise)")
                print(f"    Fish probability threshold: {fish_probability_threshold}")
                
                # Store predictions for return
                ml_predictions = np.full(n_snippets, np.nan)
                ml_predictions[valid_feature_mask] = (fish_probabilities >= fish_probability_threshold).astype(int)
                
            else:
                print(f"    Warning: No valid features for ML classification")
                
        except Exception as e:
            print(f"    Warning: ML classification failed: {e}")
            print(f"    Continuing with basic filtering only")
    
    elif classifier is not None or scaler is not None:
        print(f"    Warning: Both classifier and scaler must be provided for ML classification")
        print(f"    Continuing with basic filtering only")
    
    # Get final keep indices
    keep_indices = np.where(keep_mask)[0]
    
    print(f"    Final result: {len(keep_indices)} / {n_snippets} pulses kept ({len(keep_indices)/n_snippets*100:.1f}%)")

    # Prepare return variables
    return_vars = [keep_indices]

    if return_features:
        features_dict = {
            'pp_dur_us': wf_durs[keep_indices],
            'pp_ratio': wf_ratios[keep_indices],
            'fft_freq': fft_freqs[keep_indices]
        }
        
        # Add ML predictions if available
        if ml_predictions is not None:
            features_dict['ml_fish_prediction'] = ml_predictions[keep_indices]
        if ml_probabilities is not None:
            features_dict['ml_fish_probability'] = ml_probabilities[keep_indices]
            
        features = pd.DataFrame(features_dict)
        return_vars.append(features)

    if return_filteredout_features:
        all_indices = np.arange(len(eod_waveforms))
        filtered_out_indices = np.setdiff1d(all_indices, keep_indices)
        
        filteredout_dict = {
            'pp_dur_us': wf_durs[filtered_out_indices],
            'pp_ratio': wf_ratios[filtered_out_indices],
            'fft_freq': fft_freqs[filtered_out_indices]
        }
        
        # Add ML predictions for filtered out pulses if available
        if ml_predictions is not None:
            filteredout_dict['ml_fish_prediction'] = ml_predictions[filtered_out_indices]
        if ml_probabilities is not None:
            filteredout_dict['ml_fish_probability'] = ml_probabilities[filtered_out_indices]
            
        filteredout_features = pd.DataFrame(filteredout_dict)
        return_vars.append(filteredout_features)

    if return_params:
        params_dict = {
            'dur_min': [dur_min],
            'dur_max': [dur_max],
            'pp_r_min': [pp_r_min],
            'pp_r_max': [pp_r_max],
            'fft_freq_min': [fft_freq_min],
            'fft_freq_max': [fft_freq_max],
            'fish_probability_threshold': [fish_probability_threshold],
            'use_basic_filtering': [use_basic_filtering],
            'classifier_used': [classifier is not None and scaler is not None]
        }
        
        params = pd.DataFrame(params_dict)
        return_vars.append(params)

    return return_vars


def save_waveforms(waveforms_list, output_path, format="csv", length="fixed"):
    """
    Save waveforms in specified format (unified function for fixed or variable length).
    
    Parameters
    ----------
    waveforms_list : list of 1D arrays
        List of waveforms (all same length for fixed, potentially different lengths for variable)
    output_path : str
        Base path for output files (without extension)
    format : str, optional
        Output format: 'csv' (default, human-readable) or 'npz' (compressed binary)
    length : str, optional
        Length type: 'fixed' (default) or 'variable'
    
    Returns
    -------
    metadata : dict
        Basic metadata about the saved waveforms
    """
    if format not in ["csv", "npz"]:
        raise ValueError(f"Unsupported format: {format}. Use 'csv' or 'npz'.")
    
    if length not in ["fixed", "variable"]:
        raise ValueError(f"Unsupported length type: {length}. Use 'fixed' or 'variable'.")
    
    if length == "fixed":
        if not waveforms_list:
            # Save empty file
            if format == "csv":
                pd.DataFrame().to_csv(f"{output_path}.csv", index=False)
            else:  # npz
                np.savez_compressed(f"{output_path}.npz", waveforms=np.array([]))
            
            metadata = {
                'n_waveforms': 0,
                'waveform_length': 0,
                'total_samples': 0,
                'shape': '(0, 0)' if format == "csv" else (0, 0),
                'dtype': 'float64'
            }
        else:
            if len({len(wf) for wf in waveforms_list}) > 1:
                # Edge-truncated snippets (file borders) cannot be stacked into one 2D array
                print("Warning: waveforms have different lengths; saving 'variable' npz format instead of 'fixed'.")
                return save_waveforms(waveforms_list, output_path, format="npz", length="variable")

            # Stack waveforms into 2D array (n_waveforms, waveform_length)
            waveforms_array = np.stack(waveforms_list, axis=0)
            
            if format == "csv":
                # Save as CSV (each row is a waveform, each column is a time point)
                waveforms_df = pd.DataFrame(waveforms_array)
                waveforms_df.to_csv(f"{output_path}.csv", index=False)
            else:  # npz
                # Save as compressed npz
                np.savez_compressed(f"{output_path}.npz", waveforms=waveforms_array)
            
            metadata = {
                'n_waveforms': len(waveforms_list),
                'waveform_length': len(waveforms_list[0]),
                'total_samples': waveforms_array.size,
                'shape': str(waveforms_array.shape) if format == "csv" else waveforms_array.shape,
                'dtype': str(waveforms_array.dtype)
            }
        
        # Save minimal metadata
        if format == "csv":
            metadata_df = pd.DataFrame([metadata])
            metadata_df.to_csv(f"{output_path}_metadata.csv", index=False)
        else:  # npz -> json
            with open(f"{output_path}_metadata.json", 'w') as f:
                json.dump(metadata, f, separators=(',', ':'))
    
    elif length == "variable":
        # Variable-length only supports npz format
        if format == "csv":
            print("Warning: Variable-length waveforms can only be saved in 'npz' format. Using 'npz'.")

        # Filter out empty waveforms and track original indices
        non_empty_waveforms = []
        non_empty_indices = []
        lengths = []
        
        for i, wf in enumerate(waveforms_list):
            if len(wf) > 0:
                non_empty_waveforms.append(wf)
                non_empty_indices.append(i)
                lengths.append(len(wf))
            else:
                lengths.append(0)
        
        if non_empty_waveforms:
            # Calculate start indices for non-empty waveforms
            start_indices = np.cumsum([0] + lengths[:-1] if lengths else [0])
            
            # Concatenate all non-empty waveforms
            concatenated = np.concatenate(non_empty_waveforms)
            
            # Use float32 instead of float64 for space savings (if precision allows)
            if concatenated.dtype == np.float64:
                # Check if we can safely convert to float32
                max_val = np.max(np.abs(concatenated))
                if max_val < 1e6:  # Safe range for float32
                    concatenated = concatenated.astype(np.float32)
            
            # Save concatenated data with compression
            np.savez_compressed(output_path + '_concatenated.npz', data=concatenated)
        else:
            # Handle case with no valid waveforms
            np.savez_compressed(output_path + '_concatenated.npz', data=np.array([], dtype=np.float32))
            start_indices = np.array([])
        
        metadata = {
            'lengths': lengths,
            'start_indices': start_indices.tolist() if len(start_indices) > 0 else [],
            'non_empty_indices': non_empty_indices,
            'total_waveforms': len(waveforms_list),
            'total_samples': len(concatenated) if non_empty_waveforms else 0,
            'dtype': str(concatenated.dtype) if non_empty_waveforms else 'float32',
            'space_savings': {
                'original_padded_size_estimate': len(waveforms_list) * max(lengths) if lengths else 0,
                'actual_size': len(concatenated) if non_empty_waveforms else 0,
                'compression_ratio': (len(waveforms_list) * max(lengths)) / len(concatenated) if non_empty_waveforms and lengths else 1.0
            }
        }
        
        # Save metadata with compact JSON
        with open(output_path + '_metadata.json', 'w') as f:
            json.dump(metadata, f, separators=(',', ':'))  # Compact format
        
    return metadata


def save_fixed_length_waveforms(waveforms_list, output_path, format="csv"):
    """
    Save fixed-length waveforms in specified format (wrapper of save_waveforms).
    
    Parameters
    ----------
    waveforms_list : list of 1D arrays
        List of waveforms (all same length)
    output_path : str
        Base path for output files (without extension)
    format : str, optional
        Output format: 'csv' (default, human-readable) or 'npz' (compressed binary)
    
    Returns
    -------
    metadata : dict
        Basic metadata about the saved waveforms
    """
    return save_waveforms(waveforms_list, output_path, format=format, length="fixed")

def save_variable_length_waveforms(waveforms_list, output_path):
    """
    Save variable-length waveforms efficiently without zero-padding (wrapper of save_waveforms).
    Optimized to minimize disk space and I/O operations.
    
    Parameters
    ----------
    waveforms_list : list of 1D arrays
        List of waveforms with potentially different lengths
    output_path : str
        Path to save the waveforms
    
    Returns
    -------
    metadata : dict
        Information about the saved waveforms for reconstruction
    """
    return save_waveforms(waveforms_list, output_path, format="npz", length="variable")

def load_waveforms(base_path, format="csv", length="fixed"):
    """
    Load fixed-length waveforms from specified format.
    
    Parameters
    ----------
    base_path : str
        Base path (without extension)
    format : str, optional
        Input format: 'csv' (default, human-readable) or 'npz' (compressed binary)
    length : str, optional
        Length type: 'fixed' (default) or 'variable'
    
    Returns
    -------
    waveforms_list : list of 1D arrays
        List of waveforms
    """
    if format not in ["csv", "npz"]:
        raise ValueError(f"Unsupported format: {format}. Use 'csv' or 'npz'.")
    
    try:
        if length == "fixed":
            # Waveforms of different lengths were saved in the variable-length format instead
            fixed_file = f"{base_path}.csv" if format == "csv" else f"{base_path}.npz"
            if not os.path.exists(fixed_file) and os.path.exists(f"{base_path}_concatenated.npz"):
                return load_waveforms(base_path, format="npz", length="variable")
            if format == "csv":
                # Load from CSV file
                waveforms_df = pd.read_csv(f"{base_path}.csv")
                
                if waveforms_df.empty:
                    return []
                
                # Convert to numpy array
                waveforms_array = waveforms_df.values
            else:  # npz
                # Load from npz file (matches save_waveforms'/save_fixed_length_waveforms'
                # output path for length="fixed" - no "_concatenated" suffix, unlike variable-length)
                data = np.load(f"{base_path}.npz")
                waveforms_array = data['waveforms']
                
                if waveforms_array.size == 0:
                    return []
            
            # Convert back to list of 1D arrays
            waveforms_list = [waveforms_array[i] for i in range(waveforms_array.shape[0])]
        
        elif length == "variable":
            if format == "csv":
                print(f"Warning: Variable-length waveforms cannot be loaded from CSV format")
                return []
            else:  # npz
                waveform_file = np.load(f"{base_path}_concatenated.npz")
                concatenated = waveform_file['data']

                with open(base_path + '_metadata.json', 'r') as f:
                    metadata = json.load(f)
                
                # Reconstruct individual waveforms
                waveforms_list = []
                lengths = metadata['lengths']
                
                # Handle case where some waveforms were empty
                if 'non_empty_indices' in metadata:
                    concatenated_idx = 0
                    for i in range(metadata['total_waveforms']):
                        if lengths[i] == 0:
                            waveforms_list.append(np.array([]))
                        else:
                            wf_len = lengths[i]
                            waveform = concatenated[concatenated_idx:concatenated_idx + wf_len]
                            waveforms_list.append(waveform)
                            concatenated_idx += wf_len
                else:
                    # Original format - all waveforms were non-empty
                    start_indices = metadata['start_indices']
                    for i in range(metadata['total_waveforms']):
                        start_idx = start_indices[i]
                        wf_len = lengths[i]
                        waveform = concatenated[start_idx:start_idx + wf_len]
                        waveforms_list.append(waveform)
                
        return waveforms_list
        
    except FileNotFoundError:
        if length == "variable":
            missing_file = f"{base_path}_concatenated.npz"
        else:
            missing_file = f"{base_path}.csv" if format == "csv" else f"{base_path}.npz"
        print(f"Warning: File {missing_file} not found")
        return []
    except Exception as e:
        print(f"Error loading waveforms: {e}")
        return []


def load_fixed_length_waveforms(base_path, format="csv"):
    """
    Load fixed-length waveforms from specified format (wrapper of load_waveforms).
    
    Parameters
    ----------
    base_path : str
        Base path (without extension)
    format : str, optional
        Input format: 'csv' (default, human-readable) or 'npz' (compressed binary)
    
    Returns
    -------
    waveforms_list : list of 1D arrays
        List of waveforms
    """
    return load_waveforms(base_path, format=format, length="fixed")

def load_variable_length_waveforms(base_path, format="csv"):
    """
    Load variable-length waveforms from efficient storage format (wrapper of load_waveforms).
    Variable-length waveforms are always stored as npz, so `format` is only validated.
    
    Parameters
    ----------
    base_path : str
        Base path (without extensions) for the saved files
    format : str, optional
        Input format: 'csv' (default, human-readable) or 'npz' (compressed binary)
    
    Returns
    -------
    waveforms_list : list of 1D arrays
        List of reconstructed waveforms
    """
    if format not in ["csv", "npz"]:
        raise ValueError(f"Unsupported format: {format}. Use 'csv' or 'npz'.")

    return load_waveforms(base_path, format="npz", length="variable")


############################### SPECIES CLASSIFICATION ######################################
def fit_species_classifier(control_path, waveform_target_length, crop_factor,
                            lda_max_dist_factor=1.5, output_folder=None):
    """
    Load a control reference library of per-individual mean EOD waveforms, then fit
    PCA + LDA species classifiers on it (with per-species out-of-distribution distance
    thresholds in LDA space). Shared by 04_1_Track_Fish.py (fit once, classify during
    tracking) and any standalone reclassification script (fit again with a different
    lda_max_dist_factor/lda_min_probability, reusing already-tracked mean waveforms).

    Parameters
    ----------
    control_path : str
        Folder containing per-individual control *_eod_table.csv and *_eod_waveforms(...).npz files.
    waveform_target_length : int
        Fixed length (samples) that control + field waveforms are normalized/resampled to.
    crop_factor : int
        Crop factor used by normalize_waveforms() for the control waveforms.
    lda_max_dist_factor : float, optional
        Out-of-distribution threshold per species = max(intra-species control scatter) * this factor.
    output_folder : str, optional
        If given, classifier_report.json (LOO CV results, reference set) is written there.

    Returns
    -------
    classifier : dict or None
        None if no usable control waveform files were found. Otherwise a dict with keys
        ref_matrix, ref_ids, ref_species, all_species_codes, pca_cls, lda (None if <2
        species -> 1-NN fallback), lda_sp_centroids, lda_sp_dist_thresholds, loo_accuracy,
        loo_per_species, waveform_target_length, crop_factor.
    """
    reference_library = {}
    ctrl_concat_files = glob.glob(os.path.join(control_path, "*_eod_waveforms_concatenated.npz"))
    ctrl_fixed_files  = glob.glob(os.path.join(control_path, "*_eod_waveforms.npz"))
    concat_ids = set(os.path.basename(f).replace("_eod_waveforms_concatenated.npz", "")
                     for f in ctrl_concat_files)
    ctrl_entries = [(ind_id, 'variable') for ind_id in concat_ids]
    for f in ctrl_fixed_files:
        ind_id = os.path.basename(f).replace("_eod_waveforms.npz", "")
        if ind_id not in concat_ids:
            ctrl_entries.append((ind_id, 'fixed'))

    if not ctrl_entries:
        print("⚠ No control waveform files found — species matching disabled")
        return None

    for ind_id, wf_format in ctrl_entries:
        table_file = os.path.join(control_path, f"{ind_id}_eod_table.csv")
        if not os.path.exists(table_file):
            print(f"  ⚠ No eod_table for {ind_id}, skipping")
            continue
        ctrl_table = pd.read_csv(table_file)
        if 'snippet_p1_idx' not in ctrl_table.columns or 'snippet_p2_idx' not in ctrl_table.columns:
            print(f"  ⚠ Missing p1/p2 idx columns in {ind_id}_eod_table.csv, skipping")
            continue
        wf_base = os.path.join(control_path, f"{ind_id}_eod_waveforms")
        if wf_format == 'variable':
            ctrl_wf_list = load_waveforms(wf_base, format='npz', length='variable')
        else:
            ctrl_wf_arr = np.load(wf_base + '.npz')['waveforms']
            ctrl_wf_list = [ctrl_wf_arr[i] for i in range(ctrl_wf_arr.shape[0])]
        if len(ctrl_wf_list) == 0:
            print(f"  ⚠ Empty waveforms for {ind_id}, skipping")
            continue
        ctrl_p1 = ctrl_table['snippet_p1_idx'].values
        ctrl_p2 = ctrl_table['snippet_p2_idx'].values
        if len(ctrl_wf_list) != len(ctrl_p1):
            print(f"  ⚠ Waveform/table count mismatch for {ind_id} "
                  f"({len(ctrl_wf_list)} vs {len(ctrl_p1)}), skipping")
            continue
        ctrl_wf_norm = normalize_waveforms(
            ctrl_wf_list, ctrl_p1, ctrl_p2,
            method='p1_unity', crop_and_interpolate=True,
            crop_factor=crop_factor, target_length=waveform_target_length
        )
        ctrl_wf_norm = np.array(ctrl_wf_norm)
        ctrl_norms = np.linalg.norm(ctrl_wf_norm, axis=1, keepdims=True)
        ctrl_norms[ctrl_norms == 0] = 1.0
        ctrl_wf_l2 = ctrl_wf_norm / ctrl_norms
        species_code = ind_id[:2].upper()
        reference_library[ind_id] = {
            'mean_wf':      ctrl_wf_l2.mean(axis=0),
            'species_code': species_code
        }
        print(f"  ✓ {ind_id} ({species_code}): {len(ctrl_wf_l2)} pulses")

    if not reference_library:
        print("⚠ No usable control waveform files — species matching disabled")
        return None

    print(f"\n✓ Reference library: {len(reference_library)} individual(s)")
    species_counts = {}
    for info in reference_library.values():
        sp = info['species_code']
        species_counts[sp] = species_counts.get(sp, 0) + 1
    for sp, cnt in sorted(species_counts.items()):
        print(f"  {sp}: {cnt} individual(s)")

    ref_ids = list(reference_library.keys())
    ref_matrix = np.array([reference_library[rid]['mean_wf'] for rid in ref_ids])
    ref_species = [reference_library[rid]['species_code'] for rid in ref_ids]
    all_species_codes = sorted(set(ref_species))
    ref_species_arr = np.array(ref_species)

    n_pca_cls = max(1, min(len(ref_matrix) - 1, waveform_target_length, 20))

    if len(all_species_codes) < 2:
        print("⚠ Only 1 species in reference library — LDA disabled, using 1-NN fallback")
        return {
            'ref_matrix': ref_matrix, 'ref_ids': ref_ids, 'ref_species': ref_species,
            'all_species_codes': all_species_codes, 'pca_cls': None, 'lda': None,
            'lda_sp_centroids': {}, 'lda_sp_dist_thresholds': {},
            'loo_accuracy': None, 'loo_per_species': {},
            'waveform_target_length': waveform_target_length, 'crop_factor': crop_factor,
        }

    pca_cls = PCA(n_components=n_pca_cls)
    ref_pca_scores = pca_cls.fit_transform(ref_matrix)
    lda = LinearDiscriminantAnalysis()
    lda.fit(ref_pca_scores, ref_species_arr)

    # Per-species centroid + distance threshold in LDA space for out-of-distribution detection.
    ctrl_lda_coords = lda.transform(ref_pca_scores)
    lda_sp_centroids = {}
    lda_sp_dist_thresholds = {}
    for _sp in all_species_codes:
        _sp_idx = np.where(ref_species_arr == _sp)[0]
        _sp_coords = ctrl_lda_coords[_sp_idx]
        _centroid = _sp_coords.mean(axis=0)
        _dists = np.linalg.norm(_sp_coords - _centroid, axis=1)
        lda_sp_centroids[_sp] = _centroid
        lda_sp_dist_thresholds[_sp] = float(np.max(_dists) * lda_max_dist_factor) if len(_dists) > 0 else np.inf
    print(f"✓ LDA fitted on {len(ref_matrix)} control mean waveforms "
          f"({len(all_species_codes)} species, {n_pca_cls} PCA components)")
    for _sp in all_species_codes:
        print(f"  {_sp}: LDA dist threshold ({lda_max_dist_factor:.1f}× max ctrl scatter) = {lda_sp_dist_thresholds[_sp]:.4f}")

    # Leave-one-individual-out CV (each ref_matrix row = one individual mean waveform)
    sp_counts_loo = {sp: int((ref_species_arr == sp).sum()) for sp in all_species_codes}
    loo_feasible = all(c >= 2 for c in sp_counts_loo.values())
    if loo_feasible:
        loo = LeaveOneOut()
        loo_correct = 0
        loo_total = 0
        loo_sp_correct = {sp: 0 for sp in all_species_codes}
        loo_sp_total   = {sp: 0 for sp in all_species_codes}
        for train_idx, test_idx in loo.split(ref_pca_scores):
            n_pca_cv = max(1, min(n_pca_cls, len(train_idx) - 1))
            pca_cv = PCA(n_components=n_pca_cv)
            scores_train = pca_cv.fit_transform(ref_matrix[train_idx])
            scores_test = pca_cv.transform(ref_matrix[test_idx])
            lda_cv = LinearDiscriminantAnalysis()
            lda_cv.fit(scores_train, ref_species_arr[train_idx])
            true_sp = ref_species_arr[test_idx][0]
            pred_sp = lda_cv.predict(scores_test)[0]
            is_correct = int(pred_sp == true_sp)
            loo_correct += is_correct
            loo_total += 1
            loo_sp_correct[true_sp] += is_correct
            loo_sp_total[true_sp] += 1
        loo_accuracy = loo_correct / loo_total
        print(f"✓ LOO CV accuracy: {loo_accuracy:.1%} ({loo_correct}/{loo_total})")
        for sp in all_species_codes:
            sp_acc = loo_sp_correct[sp] / loo_sp_total[sp] if loo_sp_total[sp] > 0 else float('nan')
            print(f"  {sp}: {sp_acc:.1%} ({loo_sp_correct[sp]}/{loo_sp_total[sp]})")
        loo_per_species = {
            sp: {
                'accuracy': loo_sp_correct[sp] / loo_sp_total[sp] if loo_sp_total[sp] > 0 else None,
                'correct':  loo_sp_correct[sp],
                'total':    loo_sp_total[sp],
            }
            for sp in all_species_codes
        }
    else:
        loo_accuracy = None
        loo_per_species = {}
        print("⚠ LOO CV skipped: at least one species has only 1 individual")

    classifier = {
        'ref_matrix': ref_matrix, 'ref_ids': ref_ids, 'ref_species': ref_species,
        'all_species_codes': all_species_codes, 'pca_cls': pca_cls, 'lda': lda,
        'lda_sp_centroids': lda_sp_centroids, 'lda_sp_dist_thresholds': lda_sp_dist_thresholds,
        'loo_accuracy': loo_accuracy, 'loo_per_species': loo_per_species,
        'waveform_target_length': waveform_target_length, 'crop_factor': crop_factor,
    }

    if output_folder is not None:
        classifier_report = {
            'waveform_target_length': waveform_target_length,
            'crop_factor': crop_factor,
            'n_pca_components': n_pca_cls,
            'n_ref_individuals': len(ref_matrix),
            'species_n_individuals': {sp: int((ref_species_arr == sp).sum()) for sp in all_species_codes},
            'loo_accuracy': loo_accuracy,
            'loo_per_species': loo_per_species,
            'ref_individuals': ref_ids,
            'lda_max_dist_factor': lda_max_dist_factor,
        }
        classifier_report_path = os.path.join(output_folder, 'classifier_report.json')
        with open(classifier_report_path, 'w') as _f:
            json.dump(classifier_report, _f, indent=2)
        print(f"✓ Saved classifier report: {os.path.basename(classifier_report_path)}")

    return classifier


def classify_fish_waveform(track_mean_wf, classifier, lda_min_probability=0.0):
    """
    Classify a single fish's L2-normalized mean EOD waveform against a fitted classifier
    (from fit_species_classifier()). Same logic used during tracking (04_1_Track_Fish.py)
    and for standalone reclassification of already-tracked fish (reusing their stored
    mean_waveform, without re-running tracking/segmentation).

    Parameters
    ----------
    track_mean_wf : 1D array
        L2-normalized mean waveform of the fish, length == classifier['waveform_target_length'].
    classifier : dict
        Output of fit_species_classifier().
    lda_min_probability : float, optional
        Fish flagged uncertain if the assigned species' softmax probability is below this,
        OR if its LDA-space distance from the assigned species' centroid exceeds that
        species' out-of-distribution threshold.

    Returns
    -------
    result : dict
        species_assigned (with trailing '?' if uncertain), species_uncertain (bool),
        nearest_individual, dist_nearest, dist_margin, lda_dist_centroid, lda_dist_threshold,
        lda_proba_assigned, and lda_proba_{species} / dist_{species} for every reference species.
    """
    ref_matrix = classifier['ref_matrix']
    ref_ids = classifier['ref_ids']
    ref_species = classifier['ref_species']
    all_species_codes = classifier['all_species_codes']
    lda = classifier['lda']

    dists = np.linalg.norm(ref_matrix - track_mean_wf[None, :], axis=1)
    nn_idx = int(np.argmin(dists))
    nn_dist = float(dists[nn_idx])
    sorted_dists = np.sort(dists)
    margin = float(sorted_dists[1] - sorted_dists[0]) if len(sorted_dists) > 1 else np.nan

    result = {
        'nearest_individual': ref_ids[nn_idx],
        'dist_nearest': nn_dist,
        'dist_margin': margin,
    }

    if lda is not None:
        pca_cls = classifier['pca_cls']
        lda_sp_centroids = classifier['lda_sp_centroids']
        lda_sp_dist_thresholds = classifier['lda_sp_dist_thresholds']

        track_pca_s = pca_cls.transform(track_mean_wf[None, :])
        sp_pred = lda.predict(track_pca_s)[0]
        sp_proba = lda.predict_proba(track_pca_s)[0]
        track_lda_coord = lda.transform(track_pca_s)[0]
        lda_dist = float(np.linalg.norm(track_lda_coord - lda_sp_centroids[sp_pred]))
        dist_threshold = lda_sp_dist_thresholds[sp_pred]
        assigned_proba = float(sp_proba[list(lda.classes_).index(sp_pred)])
        uncertain = (assigned_proba < lda_min_probability) or (lda_dist > dist_threshold)

        result['lda_dist_centroid'] = lda_dist
        result['lda_dist_threshold'] = dist_threshold
        for sp, p in zip(lda.classes_, sp_proba):
            result[f'lda_proba_{sp}'] = float(p)
        result['lda_proba_assigned'] = assigned_proba
        result['species_uncertain'] = uncertain
        result['species_assigned'] = f'{sp_pred}?' if uncertain else sp_pred
    else:
        # 1-NN fallback when only 1 species in reference library
        result['species_assigned'] = ref_species[nn_idx]
        result['species_uncertain'] = False
        for sp in all_species_codes:
            sp_mask_idx = [i for i, s in enumerate(ref_species) if s == sp]
            if sp_mask_idx:
                result[f'dist_{sp}'] = float(dists[sp_mask_idx].min())

    return result


def reclassify_session(input_path, output_path, species_classifier, lda_min_probability=0.0):
    """
    Reclassify all fish already tracked in `input_path` (a 04_1_Track_Fish.py session
    output folder) against a fitted `species_classifier` (see fit_species_classifier),
    and write a new session at `output_path` - without re-running tracking. Reuses each
    fish's stored mean waveform from that session's session_*_mean_waveforms.npz files.
    Shared by 04_1b_Reclassify_Species.py (single session, GUI-driven) and
    04_1c_Batch_Reclassify_Species.py (loops this over many sessions).

    Parameters
    ----------
    input_path : str
        Session folder containing tracked_fish_summary.csv, tracked_event_summary.csv
        (optional), and session_*_mean_waveforms.npz/_keys.csv files.
    output_path : str
        Folder to write the new session outputs to (created if missing).
    species_classifier : dict
        Output of fit_species_classifier().
    lda_min_probability : float, optional
        Passed through to classify_fish_waveform().

    Returns
    -------
    fish_summary_df : DataFrame or None
        The new per-fish summary (also written to output_path), or None if the session had
        no usable tracked fish / stored mean waveforms.
    """
    fish_summary_path = os.path.join(input_path, 'tracked_fish_summary.csv')
    if not os.path.exists(fish_summary_path):
        print(f"⚠ No tracked_fish_summary.csv in {input_path}")
        return None
    fish_summary_df = pd.read_csv(fish_summary_path)
    fish_summary_df['entry_time'] = pd.to_datetime(fish_summary_df['entry_time'])
    fish_summary_df['exit_time']  = pd.to_datetime(fish_summary_df['exit_time'])
    print(f"✓ Loaded {len(fish_summary_df)} tracked fish from {os.path.basename(fish_summary_path)}")

    # Keep only tracking-derived columns; species-derived columns are recomputed below.
    base_columns = ['base_name', 'event_id', 'fish_key', 'fish_id', 'entry_time', 'exit_time',
                    'n_pulses', 'duration_s', 'mean_rate_hz', 'std_rate_hz', 'cv_ipi',
                    'mean_location', 'std_location', 'mean_width_us', 'std_width_us', 'cv_amplitude']
    fish_summary_df = fish_summary_df[base_columns]

    mean_wf_by_key = {}
    wf_npz_files = glob.glob(os.path.join(input_path, "session_*_mean_waveforms.npz"))
    for wf_file in wf_npz_files:
        wf_base = wf_file[:-4]  # strip '.npz'
        keys_file = wf_base + '_keys.csv'
        if not os.path.exists(keys_file):
            print(f"  ⚠ No keys file for {os.path.basename(wf_file)}, skipping")
            continue
        wf_list = load_waveforms(wf_base, format='npz', length='fixed')
        keys_df = pd.read_csv(keys_file)
        if len(wf_list) != len(keys_df):
            print(f"  ⚠ Waveform/key count mismatch for {os.path.basename(wf_file)}, skipping")
            continue
        for fish_key, wf in zip(keys_df['fish_key'], wf_list):
            mean_wf_by_key[fish_key] = wf
    print(f"✓ Loaded {len(mean_wf_by_key)} per-fish mean waveforms from {len(wf_npz_files)} session file(s)")

    missing_wf = ~fish_summary_df['fish_key'].isin(mean_wf_by_key)
    if missing_wf.any():
        print(f"⚠ {missing_wf.sum()} fish have no stored mean waveform and will be dropped")
        fish_summary_df = fish_summary_df.loc[~missing_wf].reset_index(drop=True)

    if fish_summary_df.empty:
        print(f"⚠ No usable tracked fish in {input_path}")
        return None

    lda = species_classifier['lda']
    all_species_codes = species_classifier['all_species_codes']

    cls_rows = []
    for _, row in fish_summary_df.iterrows():
        mean_wf = mean_wf_by_key[row['fish_key']]
        cls_result = classify_fish_waveform(mean_wf, species_classifier, lda_min_probability)
        cls_row = {
            'fish_key':           row['fish_key'],
            'species_code':       cls_result['species_assigned'].rstrip('?'),
            'species_assigned':   cls_result['species_assigned'],
            'species_uncertain':  cls_result['species_uncertain'],
            'nearest_individual': cls_result['nearest_individual'],
            'dist_nearest':       cls_result['dist_nearest'],
            'dist_margin':        cls_result['dist_margin'],
        }
        if lda is not None:
            cls_row['lda_dist_centroid']  = cls_result['lda_dist_centroid']
            cls_row['lda_dist_threshold'] = cls_result['lda_dist_threshold']
            cls_row['lda_proba_assigned'] = cls_result['lda_proba_assigned']
            for sp in lda.classes_:
                cls_row[f'lda_proba_{sp}'] = cls_result[f'lda_proba_{sp}']
        else:
            for sp in all_species_codes:
                key = f'dist_{sp}'
                if key in cls_result:
                    cls_row[key] = cls_result[key]
        cls_rows.append(cls_row)

    cls_df = pd.DataFrame(cls_rows)
    fish_summary_df = fish_summary_df.merge(cls_df, on='fish_key', how='left')

    os.makedirs(output_path, exist_ok=True)

    # --- 1: Per-fish summary ---
    new_fish_summary_path = os.path.join(output_path, 'tracked_fish_summary.csv')
    fish_summary_df.to_csv(new_fish_summary_path, index=False)
    print(f"✓ Saved per-fish summary: {os.path.basename(new_fish_summary_path)} ({len(fish_summary_df)} rows)")

    # --- 2: Per-species summary (one row per species per event, uncertain kept as own '?' category) ---
    species_summary_df = (
        fish_summary_df.groupby(['base_name', 'event_id', 'species_assigned'])
        .size().reset_index(name='n_fish')
        .rename(columns={'species_assigned': 'species'})
    )
    species_summary_path = os.path.join(output_path, 'tracked_species_summary.csv')
    species_summary_df.to_csv(species_summary_path, index=False)
    print(f"✓ Saved per-species summary: {os.path.basename(species_summary_path)}")

    # --- 3: Event summary - keep non-species columns from original, replace species columns ---
    # Matches 04_1's convention: n_fish_{sp} counts confident assignments only (species_assigned
    # with no '?' suffix); uncertain fish still count toward n_fish_total.
    orig_event_summary_path = os.path.join(input_path, 'tracked_event_summary.csv')
    if os.path.exists(orig_event_summary_path):
        orig_event_df = pd.read_csv(orig_event_summary_path)
        old_species_cols = [c for c in orig_event_df.columns if c.startswith('n_fish_') and c != 'n_fish_total']
        event_base_df = orig_event_df.drop(columns=old_species_cols)

        event_sp_counts = (
            fish_summary_df.groupby(['event_id', 'species_assigned'])
            .size().unstack(fill_value=0)
        )
        event_sp_counts = event_sp_counts[[c for c in event_sp_counts.columns if c in all_species_codes]]
        event_sp_counts.columns = [f'n_fish_{sp}' for sp in event_sp_counts.columns]
        event_sp_counts = event_sp_counts.reindex(columns=[f'n_fish_{sp}' for sp in all_species_codes], fill_value=0)
        event_sp_counts = event_sp_counts.reset_index()

        event_out_df = event_base_df.merge(event_sp_counts, on='event_id', how='left')
        for col in event_sp_counts.columns:
            if col != 'event_id':
                event_out_df[col] = event_out_df[col].fillna(0).astype(int)
        event_summary_path = os.path.join(output_path, 'tracked_event_summary.csv')
        event_out_df.to_csv(event_summary_path, index=False)
        print(f"✓ Saved event summary: {os.path.basename(event_summary_path)} ({len(event_out_df)} rows)")

    # --- 4: Session-level mean waveforms per species (re-bucketed by new species_code) ---
    for sp, sp_group in fish_summary_df.groupby('species_code'):
        wf_out_base = os.path.join(output_path, f'session_{sp}_mean_waveforms')
        wf_list = [mean_wf_by_key[fk] for fk in sp_group['fish_key']]
        save_waveforms(wf_list, wf_out_base, format='npz', length='fixed')
        keys_df = sp_group[['fish_key', 'mean_location', 'mean_rate_hz', 'entry_time', 'exit_time']]
        keys_df.to_csv(wf_out_base + '_keys.csv', index=False)
        print(f"✓ Saved mean waveforms: {os.path.basename(wf_out_base)}.npz ({len(wf_list)} fish)")

    # --- 5: Session summary figure (location histogram + 2 stacked time bar plots) ---
    all_species_in_summ = sorted(fish_summary_df['species_code'].unique())
    sp_pal_summ = plt.cm.Set1(np.linspace(0, 0.8, max(len(all_species_in_summ), 1)))
    sp_color_summ = {sp: sp_pal_summ[i] for i, sp in enumerate(all_species_in_summ)}

    # Number of electrode lanes: at least 8 (previous fixed value), more if the locations exceed that
    valid_locations = fish_summary_df['mean_location'].dropna()
    n_electrodes = max(8, int(round(valid_locations.max())) + 1) if len(valid_locations) > 0 else 8
    all_int_channels = list(range(n_electrodes))
    ch_pal = plt.cm.tab10(np.linspace(0, 0.9, 8))
    ch_color_summ = {ch: ch_pal[ch % 8] for ch in all_int_channels}

    time_bins_h = np.arange(0, 24.5, 0.5)
    bin_centers = time_bins_h[:-1] + 0.25
    n_bins = len(bin_centers)

    counts_by_sp = {sp: np.zeros(n_bins, dtype=float) for sp in all_species_in_summ}
    counts_by_ch = {ch: np.zeros(n_bins, dtype=float) for ch in all_int_channels}

    for _, fd in fish_summary_df.iterrows():
        if pd.isnull(fd['entry_time']) or pd.isnull(fd['exit_time']):
            continue
        sp = fd['species_code']
        int_ch = max(0, min(n_electrodes - 1, int(round(fd['mean_location'])))) if pd.notnull(fd['mean_location']) else 0
        entry_h = (fd['entry_time'].hour + fd['entry_time'].minute / 60.0 + fd['entry_time'].second / 3600.0) % 24
        exit_h  = (fd['exit_time'].hour  + fd['exit_time'].minute  / 60.0 + fd['exit_time'].second  / 3600.0) % 24
        for b_idx, b_start in enumerate(time_bins_h[:-1]):
            b_end = b_start + 0.5
            if exit_h >= entry_h:
                active = entry_h < b_end and exit_h > b_start
            else:
                active = b_start < exit_h or b_end > entry_h
            if active:
                counts_by_sp[sp][b_idx] += 1
                counts_by_ch[int_ch][b_idx] += 1

    fig_sess, (ax_loc_s, ax_time_ch, ax_time_sp) = plt.subplots(3, 1, figsize=(14, 11))
    fig_sess.suptitle('Session summary (reclassified)', fontsize=11)

    loc_bins = np.arange(-0.25, n_electrodes + 0.25, 0.5)
    for sp in all_species_in_summ:
        sp_locs = fish_summary_df.loc[fish_summary_df['species_code'] == sp, 'mean_location'].dropna()
        if len(sp_locs) > 0:
            ax_loc_s.hist(sp_locs, bins=loc_bins, alpha=0.6,
                          color=sp_color_summ[sp], label=sp, edgecolor='none')
    ax_loc_s.set_xlabel('Mean location (electrode units)')
    ax_loc_s.set_ylabel('Fish count')
    ax_loc_s.set_title('Fish location distribution (0.5-unit bins)')
    ax_loc_s.legend(fontsize=8)

    bottom_ch = np.zeros(n_bins)
    bar_width = 0.5
    for ch in all_int_channels:
        ax_time_ch.bar(bin_centers, counts_by_ch[ch], width=bar_width,
                       bottom=bottom_ch, color=ch_color_summ[ch],
                       label=f'Ch{ch}', edgecolor='none', alpha=0.85)
        bottom_ch += counts_by_ch[ch]
    ax_time_ch.set_xlabel('Hour of day')
    ax_time_ch.set_ylabel('Active fish count')
    ax_time_ch.set_title('Active fish over time — stacked by location (0.5-hour bins)')
    ax_time_ch.set_xlim(0, 24)
    ax_time_ch.set_xticks(np.arange(0, 25, 2))
    ax_time_ch.legend(fontsize=7, ncol=min(len(all_int_channels), 8), loc='upper right')

    bottom_sp = np.zeros(n_bins)
    for sp in all_species_in_summ:
        ax_time_sp.bar(bin_centers, counts_by_sp[sp], width=bar_width,
                       bottom=bottom_sp, color=sp_color_summ[sp],
                       label=sp, edgecolor='none', alpha=0.85)
        bottom_sp += counts_by_sp[sp]
    ax_time_sp.set_xlabel('Hour of day')
    ax_time_sp.set_ylabel('Active fish count')
    ax_time_sp.set_title('Active fish over time — stacked by species (0.5-hour bins)')
    ax_time_sp.set_xlim(0, 24)
    ax_time_sp.set_xticks(np.arange(0, 25, 2))
    ax_time_sp.legend(fontsize=8, loc='upper right')

    plt.tight_layout()
    sess_fig_path = os.path.join(output_path, 'session_summary.png')
    plt.savefig(sess_fig_path, dpi=120, bbox_inches='tight')
    plt.close(fig_sess)
    print(f"✓ Saved session summary figure: {os.path.basename(sess_fig_path)}")

    return fish_summary_df


############################### EVENT EXTRACTION ######################################
def create_channel_events(eod_table, max_ipi_seconds, ignore_channel=False, verbose=False):
    """
    Create channel-wise events from EOD detections using temporal clustering.
    
    Parameters:
    -----------
    eod_table : pd.DataFrame
        DataFrame containing EOD detections with columns: 'timestamp', 'eod_channel', 'eod_amplitude'
    max_ipi_seconds : float
        Maximum inter-pulse interval for temporal clustering
    ignore_channel : bool, default False
        If True, cluster by time only across ALL pulses regardless of `eod_channel` (set this
        for single-ended/monophasic extraction, where `_select_best_singleended_channel()`
        assigns each pulse independently to whichever raw channel has the loudest peak at that
        instant - channel identity is NOT spatially stable pulse-to-pulse the way it is for
        differential tracking, so grouping strictly by channel fragments one continuous pulse
        train into many small events that then fail min_eods_premerge/min_eods_postmerge).
    verbose : bool, default False
        Whether to print detailed processing information
        
    Returns:
    --------
    pd.DataFrame
        Channel events with added metadata columns
    """
    # Keep track of indices (on a copy: the caller's table is not modified)
    eod_table = eod_table.copy()
    eod_table['original_index'] = eod_table.index

    # Sort by timestamp
    sorted_table = eod_table.sort_values('timestamp').copy()
    sorted_table['timestamp_dt'] = pd.to_datetime(sorted_table['timestamp'])

    channel_events_list = []
    channel_event_counter = 0

    if ignore_channel:
        print("  Clustering by time only (ignore_channel=True - single-ended eod_channel is not spatially stable)...")
        # Use a single pseudo-channel (0, not -1) so merge_channel_events' neighbour-channel
        # logic (which skips channel < 0) still re-clusters this chain via max_merge_gap_seconds.
        channel_groups = [(0, sorted_table)]
    else:
        # STAGE 1: Extract channel-wise events using temporal criteria only
        print("  Extracting events per channel ...")
        channels = sorted(sorted_table['eod_channel'].unique())
        print(f"  Processing {len(channels)} channels: {channels}")
        channel_groups = [(channel, sorted_table[sorted_table['eod_channel'] == channel].copy()) for channel in channels]

    for channel, channel_eods in channel_groups:
        if verbose:
            print(f"    Processing channel {channel}...")

        if len(channel_eods) == 0:
            if verbose:
                print(f"      No EODs found for channel {channel}")
            continue

        if verbose:    
            print(f"      Found {len(channel_eods)} EODs")
        
        # Calculate inter-pulse intervals for this channel
        time_diffs = channel_eods['timestamp_dt'].diff().dt.total_seconds()
        
        # Identify event boundaries (gaps > max_ipi_seconds)
        event_boundaries = np.where(time_diffs > max_ipi_seconds)[0]
        
        # Create event segments for this channel
        event_starts = np.concatenate([[0], event_boundaries])
        event_ends = np.concatenate([event_boundaries, [len(channel_eods)]])
        
        if verbose:    
            print(f"      Found {len(event_starts)} temporal clusters")
        
        # Create channel events
        for start_idx, end_idx in zip(event_starts, event_ends):
            event_eods = channel_eods.iloc[start_idx:end_idx].copy()
            
            # Add channel event metadata
            event_eods['channel_event_id'] = channel_event_counter
            event_eods['channel'] = channel
            event_eods['channel_start_time'] = event_eods['timestamp_dt'].min()
            event_eods['channel_end_time'] = event_eods['timestamp_dt'].max()
            event_eods['channel_n_eods'] = len(event_eods)
            # First pulse of an event has no preceding IPI: keep NaN (mean/std/median skip it)
            event_eods['channel_ipi_seconds'] = event_eods['timestamp_dt'].diff().dt.total_seconds().tolist()
            
            channel_events_list.append(event_eods)
            channel_event_counter += 1
            
            if verbose:    
                print(f"        Channel event {channel_event_counter-1}: {len(event_eods)} EODs")

    if not channel_events_list:
        print("  No channel events created!")
        return pd.DataFrame()
        
    channel_events = pd.concat(channel_events_list, ignore_index=True)
    print(f"  {len(channel_events)} total EODs in {channel_event_counter} channel events")
    
    return channel_events


def merge_channel_events(channel_events, max_merge_gap_seconds, verbose=False):
    """
    Merge channel events that are spatially and temporally connected.
    
    Parameters:
    -----------
    channel_events : pd.DataFrame
        DataFrame containing channel events with columns: channel_event_id, channel, 
        channel_start_time, channel_end_time, channel_n_eods
    max_merge_gap_seconds : float
        Maximum gap in seconds for merging neighboring channel events
    verbose : bool, default False
        Whether to print detailed processing information
        
    Returns:
    --------
    pd.DataFrame
        Merged events with additional columns: merged_event_id, merge_order, merge_iteration
    """
    # Get unique channel event summaries
    event_summaries = (channel_events
                    .groupby('channel_event_id')
                    .agg({
                        'channel': 'first',
                        'channel_start_time': 'first', 
                        'channel_end_time': 'first',
                        'channel_n_eods': 'first'
                    })
                    .reset_index())
    max_channel = event_summaries['channel'].max()

    print(f"    Processing {len(event_summaries)} channel events for merging...")
    
    # Initialize merging data structures
    merged_events_list = []
    merged_event_counter = 0
    processed_channel_events = set()

    # Sort by start time for processing
    event_summaries = event_summaries.sort_values('channel_start_time')

    # Lookups by channel event id (event_summaries has one row per id) and the unprocessed-candidate lists per
    # channel in the sorted order, so that the merge loops do not rescan the dataframe
    summary_ids = event_summaries['channel_event_id'].tolist()
    summary_channels = event_summaries['channel'].tolist()
    summary_starts = event_summaries['channel_start_time'].tolist()
    summary_ends = event_summaries['channel_end_time'].tolist()
    event_channel_of = dict(zip(summary_ids, summary_channels))
    event_start_of = dict(zip(summary_ids, summary_starts))
    event_end_of = dict(zip(summary_ids, summary_ends))
    events_on_channel = {}
    for event_id, event_channel in zip(summary_ids, summary_channels):
        events_on_channel.setdefault(event_channel, []).append(event_id)
    rows_of_event = {event_id: rows for event_id, rows in channel_events.groupby('channel_event_id', sort=False)}

    for idx, current_event in event_summaries.iterrows():
        current_id = current_event['channel_event_id']
        
        if current_id in processed_channel_events:
            continue
        
        if verbose:
            print(f"    Processing channel event {current_id} (channel {current_event['channel']})...")
        
        # Start a new merged event with iterative growing
        merged_group = [current_id]
        processed_channel_events.add(current_id)
        
        # Initialize merged event bounds
        current_start = current_event['channel_start_time']
        current_end = current_event['channel_end_time']
        current_channels = {current_event['channel']}
        
        # ITERATIVE MERGING: Keep expanding until no more events can be merged
        found_new_merge = True
        iteration = 0
        merge_iteration = {}
        
        while found_new_merge:
            found_new_merge = False
            iteration += 1
            # Convert datetime objects to pandas Timestamps for safe formatting
            current_start_pd = pd.Timestamp(current_start)
            current_end_pd = pd.Timestamp(current_end)
            if verbose:
                print(f"      Iteration {iteration}: bounds=({current_start_pd.strftime('%H:%M:%S')}-{current_end_pd.strftime('%H:%M:%S')}), channels={sorted(current_channels)}")

            # --- Spatially AND temporally connected merging ---
            # For each channel currently in the merged event, check its specific temporal bounds
            # Only merge neighbor events that are connected in BOTH space AND time
            events_to_merge_this_iteration = []
            new_channels_this_iteration = set()
            
            # For each channel in current merged event, get its specific temporal bounds
            channel_time_bounds = {}
            for ch in current_channels:
                # Find all events in merged_group for this channel and get their combined time bounds
                ch_event_ids = [eid for eid in merged_group if event_channel_of[eid] == ch]
                if ch_event_ids:
                    ch_starts = [event_start_of[eid] for eid in ch_event_ids]
                    ch_ends = [event_end_of[eid] for eid in ch_event_ids]
                    channel_time_bounds[ch] = (min(ch_starts), max(ch_ends))
            
            # For each channel with events in the merged group, check its spatial neighbors (including same channel)
            for ch, (ch_start, ch_end) in channel_time_bounds.items():
                for neighbor_ch in [ch-1, ch, ch+1]:
                    if neighbor_ch < 0 or neighbor_ch > max_channel:
                        continue
                        
                    # Unprocessed events on neighbor channel (in sorted order; processed ids are skipped below)
                    for neighbor_id in events_on_channel.get(neighbor_ch, []):
                        if neighbor_id in processed_channel_events:
                            continue
                            
                        neighbor_start = event_start_of[neighbor_id]
                        neighbor_end = event_end_of[neighbor_id]
                        
                        # Direct temporal overlap between this channel and neighbor
                        direct_overlap = (neighbor_end >= ch_start) and (neighbor_start <= ch_end)
                        
                        # Sequential connection within gap tolerance
                        gap_after = (neighbor_start - ch_end).total_seconds() if neighbor_start > ch_end else float('inf')
                        gap_before = (ch_start - neighbor_end).total_seconds() if ch_start > neighbor_end else float('inf')
                        sequential_connection = min(gap_after, gap_before) <= max_merge_gap_seconds
                        
                        if direct_overlap:
                            gap = 0
                            gap_type = 'direct_overlap'
                            should_merge = True
                        elif sequential_connection:
                            gap = min(gap_after, gap_before)
                            gap_type = 'sequential_connection'
                            should_merge = True
                        else:
                            gap = min(gap_after, gap_before)
                            gap_type = 'too_distant'
                            should_merge = False
                        
                        if should_merge:
                            # Avoid duplicates - check if this neighbor event is already in the merge list
                            already_added = any(event_info['event_id'] == neighbor_id for event_info in events_to_merge_this_iteration)
                            if not already_added:
                                # Convert to pandas Timestamp for safe formatting
                                ch_start_pd = pd.Timestamp(ch_start)
                                ch_end_pd = pd.Timestamp(ch_end)
                                if verbose:
                                    print(f"          CANDIDATE for merging: event {neighbor_id} ch{neighbor_ch} ({gap_type}, gap: {gap:.2f}s) connected to ch{ch} ({ch_start_pd.strftime('%H:%M:%S')}-{ch_end_pd.strftime('%H:%M:%S')})")
                                events_to_merge_this_iteration.append({
                                    'event_id': neighbor_id,
                                    'channel': neighbor_ch,
                                    'start_time': neighbor_start,
                                    'end_time': neighbor_end,
                                    'gap': gap,
                                    'gap_type': gap_type,
                                    'connected_to_channel': ch
                                })
                                processed_channel_events.add(neighbor_id)

            # Merge all qualifying events simultaneously
            if events_to_merge_this_iteration:
                if verbose:
                    print(f"        MERGING {len(events_to_merge_this_iteration)} events simultaneously:")
                events_to_merge_this_iteration.sort(key=lambda x: x['gap'])
                for event_info in events_to_merge_this_iteration:
                    neighbor_id = event_info['event_id']
                    neighbor_channel = event_info['channel']
                    neighbor_start = event_info['start_time']
                    neighbor_end = event_info['end_time']
                    if verbose:
                        print(f"          - Event {neighbor_id} ch{neighbor_channel} ({event_info['gap_type']}, gap: {event_info['gap']:.2f}s)")
                    if neighbor_id not in merged_group:
                        merged_group.append(neighbor_id)
                        merge_iteration[neighbor_id] = iteration
                    if neighbor_id not in processed_channel_events:
                        processed_channel_events.add(neighbor_id)
                    if neighbor_channel not in new_channels_this_iteration:
                        new_channels_this_iteration.add(neighbor_channel)
                    if neighbor_channel not in current_channels:
                        current_channels.add(neighbor_channel)
                    current_start = min(current_start, neighbor_start)
                    current_end = max(current_end, neighbor_end)
                found_new_merge = True
                # Convert datetime objects to pandas Timestamps for safe formatting
                current_start_pd = pd.Timestamp(current_start)
                current_end_pd = pd.Timestamp(current_end)
                if verbose:
                    print(f"          UPDATED bounds after parallel merge: ({current_start_pd.strftime('%H:%M:%S')}-{current_end_pd.strftime('%H:%M:%S')})")
            else:
                if verbose:
                    print(f"        No qualifying events found for any temporal edge of channels {sorted(current_channels)}")
            if not found_new_merge:
                if verbose:
                    print(f"        No more mergeable neighbors found for any temporal edge of channels {sorted(current_channels)}")
            elif len(new_channels_this_iteration) == 0:
                if verbose:
                    print(f"        Temporal bounds changed but no new channels added - stopping to prevent infinite loop")
                found_new_merge = False
        
        # Assign merged event ID to all EODs in the final merged group
        if verbose:
            print(f"      Final merged group after {iteration} iterations: {merged_group} -> merged_event_id {merged_event_counter}")
        # Convert datetime objects to pandas Timestamps for safe formatting
        current_start_pd = pd.Timestamp(current_start)
        current_end_pd = pd.Timestamp(current_end)
        if verbose:
            print(f"      Final channels: {sorted(current_channels)}, final bounds: ({current_start_pd.strftime('%H:%M:%S')}-{current_end_pd.strftime('%H:%M:%S')})")

        for merge_order, channel_event_id in enumerate(merged_group):
            event_eods = rows_of_event[channel_event_id].copy()
            event_eods['merged_event_id'] = merged_event_counter
            event_eods['merge_order'] = merge_order  # Store the order in which this channel event was merged
            event_eods['merge_iteration'] = merge_iteration.get(channel_event_id, 1)
            event_eods['event_start_time'] = current_start_pd
            event_eods['event_end_time'] = current_end_pd
            merged_events_list.append(event_eods)

        merged_event_counter += 1

    # Clean up merging loop variables
    del processed_channel_events, merged_group, merge_iteration

    if merged_events_list:
        merged_events = pd.concat(merged_events_list, ignore_index=True)
        print(f"  {len(merged_events)} total EODs in {merged_event_counter} merged events")
        
        # Clean up merging variables to free memory
        del merged_events_list
        del event_summaries
        gc.collect()
        
        return merged_events
    else:
        print("  No merged events found!")
        return pd.DataFrame()
    

def sustained_amplitude(timestamps, amplitudes, k=5, max_ipi=0.5):
    """
    Largest amplitude level that k consecutive pulses reach together.

    Over all windows of k consecutive pulses (sorted by time) whose successive intervals are all
    shorter than max_ipi, the minimum amplitude of the window is taken; the result is the maximum of
    these minima. An event passes the run rule "at least k consecutive pulses >= E" exactly when
    sustained_amplitude(...) >= E. Unlike the maximum amplitude it is not set by isolated spikes, and
    unlike a fraction of pulses it does not depend on the event length. k = 1 returns the maximum.

    Parameters
    ----------
    timestamps : array-like of float
        Pulse times in seconds.
    amplitudes : array-like of float
        Pulse amplitudes (eod_amplitude).
    k : int
        Number of consecutive pulses (5 = min_eods_premerge of the field presets).
    max_ipi : float
        Maximum interval in seconds between successive pulses of a window.

    Returns
    -------
    float
        Sustained amplitude, 0.0 if there is no window of k pulses.
    """
    t = np.asarray(timestamps, dtype=float)
    a = np.asarray(amplitudes, dtype=float)
    if len(t) == 0:
        return 0.0
    if k <= 1:
        return float(np.max(a))
    if len(t) < k:
        return 0.0
    order = np.argsort(t, kind='stable')
    t = t[order]
    a = a[order]
    window_t = np.lib.stride_tricks.sliding_window_view(t, k)
    window_a = np.lib.stride_tricks.sliding_window_view(a, k)
    contiguous = np.diff(window_t, axis=1).max(axis=1) < max_ipi
    if not contiguous.any():
        return 0.0
    return float(window_a.min(axis=1)[contiguous].max())


def event_amplitude_statistics(timestamps, amplitudes, k=5, max_ipi=0.5):
    """Amplitude statistics of an event for the event summary: median, 90th percentile and the
    sustained amplitude of k consecutive pulses (see sustained_amplitude); every event threshold on
    the sustained amplitude can then be applied after extraction."""
    a = np.asarray(amplitudes, dtype=float)
    return {
        'median_amplitude': float(np.median(a)),
        'p90_amplitude': float(np.percentile(a, 90)),
        'sustained_amplitude': sustained_amplitude(timestamps, a, k=k, max_ipi=max_ipi),
    }


def filter_events(events_to_filter, min_eods_per_event, min_amplitude, min_run_pulses=1, max_ipi_seconds=0.5):
    """
    Filter events based on size and amplitude criteria.
    
    The amplitude criterion is the run rule: an event needs at least min_run_pulses consecutive pulses
    (successive intervals < max_ipi_seconds) with amplitude >= min_amplitude, i.e.
    sustained_amplitude(k=min_run_pulses) >= min_amplitude. It is robust against isolated spikes and does
    not depend on the event length. min_run_pulses = 1 reduces to "at least one pulse >= min_amplitude"
    (the maximum rule of all earlier extractions and of the frozen Suriname scripts, which call this
    function with three arguments).
    
    Parameters:
    -----------
    events_to_filter : pd.DataFrame
        Events that don't reach file end and need filtering (channel events or merged events; the
        'timestamp_dt' column from create_channel_events is needed for min_run_pulses > 1)
    min_eods_per_event : int
        Minimum number of EODs required per event
    min_amplitude : float
        Amplitude level of the run rule
    min_run_pulses : int, default 1
        Number of consecutive pulses at or above min_amplitude (the field presets use 5)
    max_ipi_seconds : float, default 0.5
        Interval limit between successive pulses of a run
    
    Returns:
    --------
    events_filtered : pd.DataFrame
        Filtered events
    """
    print(f"  Removing events with <{min_eods_per_event} pulses OR no run of {min_run_pulses} consecutive pulses ≥{min_amplitude} amplitude...")

    if 'channel_event_id' in events_to_filter.columns and 'merged_event_id' not in events_to_filter.columns:
        id_col = 'channel_event_id'
    elif 'channel_event_id' in events_to_filter.columns and 'merged_event_id' in events_to_filter.columns:
        id_col = 'merged_event_id'

    # Criterion 1: Size filter (at least min_eods_per_event EODs)
    # Count EODs per merged event
    event_sizes = events_to_filter.groupby(id_col).size()

    print(f"  Event sizes: min={event_sizes.min()}, max={event_sizes.max()}, mean={event_sizes.mean():.1f}")
    valid_size_ids = event_sizes[event_sizes >= min_eods_per_event].index

    # Criterion 2: Amplitude filter (run rule)
    if 'timestamp_dt' in events_to_filter.columns:
        time_column = events_to_filter['timestamp_dt'].values.astype('datetime64[ns]').astype(np.int64) / 1e9
    elif min_run_pulses <= 1:
        time_column = np.zeros(len(events_to_filter))
    else:
        raise ValueError("filter_events needs the 'timestamp_dt' column for min_run_pulses > 1")
    amplitude_column = events_to_filter['eod_amplitude'].values
    event_amplitude = pd.Series({
        event_id: sustained_amplitude(time_column[rows], amplitude_column[rows], k=min_run_pulses, max_ipi=max_ipi_seconds)
        for event_id, rows in events_to_filter.groupby(id_col).indices.items()})
    valid_amplitude_ids = event_amplitude[event_amplitude >= min_amplitude].index

    # Combined filter: channel events must pass BOTH criteria
    valid_event_ids = valid_size_ids.intersection(valid_amplitude_ids)

    # Calculate removal statistics
    n_total = events_to_filter[id_col].nunique()
    n_removed_size = n_total - len(valid_size_ids)
    n_removed_amplitude = n_total - len(valid_amplitude_ids)
    n_removed_total = n_total - len(valid_event_ids)

    print(f"  Events passing size filter: {len(valid_event_ids)} / {len(event_sizes)}")
    print(f"    Original channel events: {n_total}")
    print(f"    Failed size criterion (<{min_eods_per_event} pulses): {n_removed_size}")
    print(f"    Failed amplitude criterion (no run of {min_run_pulses} pulses ≥{min_amplitude}): {n_removed_amplitude}")
    print(f"    Remaining after combined filter: {len(valid_event_ids)}")
    print(f"    Total removed: {n_removed_total}")

    if len(valid_event_ids) == 0:
        print("  No events passed size filtering!")
        # print("  Consider reducing min_eods_per_event parameter")
        events_filtered = pd.DataFrame(columns=events_to_filter.columns)
        return events_filtered
        # exit(1)

    # Filter to keep only valid events
    events_filtered = events_to_filter[events_to_filter[id_col].isin(valid_event_ids)].copy()

    return events_filtered

class EventState:
    """State carried from file to file while creating events (process_events / flush_pending_events).

    Create one before the file loop and pass it to every call. After the loop,
    `event_summaries` holds one dict per saved event.
    """
    def __init__(self):
        self.event_counter = 0              # total events numbered so far
        self.event_summaries = []
        self.retained_data = None           # audio tail of an event still open at the file end
        self.retained_data_start_time = None
        self.retained_eod_table = None
        self.retained_eod_waveforms = None
        self.retained_audio_start_idx = None
        self.retained_row_event_ids = None  # per retained EOD: number of its event if early parts of it were saved (0 = none)
        self.early_parts = {}               # {event number: early parts saved to disk (n_parts, eods, waveforms, start_time, fname)}
        self.n_prev_retained = 0            # row count of retained_eod_table entering the current file


def _event_summary(event_id, event_eods, event_start_time, event_end_time, parameters):
    """One row of the event summary table for the pulses `event_eods` of an event.

    `event_start_time` / `event_end_time` are the limits of the saved event audio.
    """
    return {
        'event_id': event_id,
        'eod_start_time': event_eods['timestamp_dt'].min(),
        'eod_end_time': event_eods['timestamp_dt'].max(),
        'event_start_time': event_start_time,
        'event_end_time': event_end_time,
        'duration_seconds': (event_eods['timestamp_dt'].max() - event_eods['timestamp_dt'].min()).total_seconds(),
        'n_eods': len(event_eods),
        'n_channels': event_eods['eod_channel'].nunique(),
        'channels_used': ','.join(map(str, sorted(event_eods['eod_channel'].unique()))),
        'mean_ipi_seconds': event_eods['channel_ipi_seconds'].mean(),
        'ipi_cv': event_eods['channel_ipi_seconds'].std() / event_eods['channel_ipi_seconds'].mean() if event_eods['channel_ipi_seconds'].mean() > 0 else 0,
        'median_ipi_seconds': event_eods['channel_ipi_seconds'].median(),
        'mean_amplitude': event_eods['eod_amplitude'].mean(),
        'max_amplitude': event_eods['eod_amplitude'].max(),
        **event_amplitude_statistics(event_eods['timestamp_dt'].values.astype('datetime64[ns]').astype(np.int64) / 1e9,
                                     event_eods['eod_amplitude'].values, k=5, max_ipi=parameters['max_ipi_seconds']),
        'mean_width_ms': event_eods['eod_width_us'].mean() / 1000 if 'eod_width_us' in event_eods.columns else 0,
        'n_files': event_eods['filename'].nunique() if 'filename' in event_eods.columns else 1,
        'file_names': ','.join(event_eods['filename'].unique()) if 'filename' in event_eods.columns else 'unknown',
        'dead_channels_file': event_eods['dead_channels_file'].iloc[0] if 'dead_channels_file' in event_eods.columns else ''
    }


def _save_early_parts_only(state, parameters, output_path, keep=()):
    """Write table, waveforms and summary of events that consist only of early parts.

    The audio of the early parts of a long event is saved while the event is still open
    (process_events, case b). If the event does not continue in the next file (no pulses left,
    or the rest did not pass the event filters), the pulses of these parts are written here.
    Events whose number is in `keep` continue and stay in `state.early_parts`.
    """
    for event_id in sorted(set(state.early_parts) - set(keep)):
        early = state.early_parts.pop(event_id)
        event_eods = pd.concat(early['eods'], ignore_index=True)
        event_eods['event_start_time'] = event_eods['event_start_time'].min()
        event_eods['event_end_time'] = event_eods['event_end_time'].max()
        state.event_summaries.append(_event_summary(
            event_id, event_eods, early['start_time'],
            event_eods['event_end_time'].iloc[0] + dt.timedelta(seconds=parameters['margin']), parameters))
        event_base = os.path.join(output_path, f"{early['fname'][:-4]}_event_{event_id}")
        save_waveforms(early['waveforms'], event_base + '_waveforms', length=parameters['extraction_window'])
        event_eods.to_csv(event_base + '_eod_table.csv', index=False)
        print(f"      Saved event {event_id} from its {early['n_parts']} early part(s) only: {event_base}_eod_table.csv")


def process_events(state, parameters, rate, output_path, data, file_start_time, fname,
                   combined_eod_table, combined_eod_waveforms, is_last_file):
    """Create, filter and save the events of the combined (retained + new) EOD table.

    Events still open at the end of `data` are kept in `state` for the next file,
    unless this is the last file.

    An event still open at the file end that is longer than 2 x split_duration is written in parts:
    the audio of its early parts is saved at once (`..._event_N_part_K.wav`) and removed from the
    retained audio; the pulses of these parts are kept in `state.early_parts` and are written into
    the one table of the event when it ends. In that table (index - part_audio_start_sample) is the
    index in the wav of `audio_part`. The pulses of such an event stay one event and are not
    filtered again in the next file.

    Parameters
    ----------
    state : EventState
        Carry-over state; updated in place (also event_counter and event_summaries).
    parameters : dict
        Extraction parameters (max_ipi_seconds, ignore_channel, pre_merge_filtering, min_eods_premerge,
        min_amplitude, merge_events, max_merge_gap_seconds, post_merge_filtering, min_eods_postmerge,
        margin, split_duration (optional), create_plots, extraction_method, extraction_window).
    rate : float
        Sample rate of `data`.
    output_path : str
        Folder for the event files.
    data : ndarray
        Audio (retained tail + current file), shape (samples, channels), starting at file_start_time.
    file_start_time : datetime
        Time of the first sample of `data`.
    fname : str
        File name (event files are named after it).
    combined_eod_table, combined_eod_waveforms
        Retained + new EODs in the frame of `data`.
    is_last_file : bool
        If True nothing is retained and events at the end are written.
    """
    print("  Creating events from extracted EODs...")
    # Create events from eod_table
    print(f"    Stage 1 - Channel-wise temporal clustering using max_ipi_seconds = {parameters['max_ipi_seconds']}")

    if len(combined_eod_table) == 0:
        print("No data to process!")
        return

    # Create Channel Events
    # ignore_channel is a user-set checkbox (Event Processing Options) - single-ended
    # extraction (extraction_method='single_channel') assigns eod_channel independently
    # per pulse (whichever raw channel has the loudest peak that instant), which is not
    # spatially stable pulse-to-pulse like differential tracking, so it defaults to
    # True for that mode in the GUI presets (see create_channel_events docstring).
    channel_events = create_channel_events(
        combined_eod_table,
        parameters['max_ipi_seconds'],
        ignore_channel=parameters['ignore_channel']
    )

    if len(channel_events) == 0:
        print("No channel events created!")
        state.retained_eod_table = None
        state.retained_eod_waveforms = None
        state.retained_row_event_ids = None
        state.n_prev_retained = 0
        _save_early_parts_only(state, parameters, output_path)
        return

    if parameters['pre_merge_filtering']:
        filtered_channel_events = filter_events(channel_events, parameters['min_eods_premerge'], parameters['min_amplitude'],
                                                min_run_pulses=parameters.get('min_amplitude_run', 1),
                                                max_ipi_seconds=parameters['max_ipi_seconds'])
        # Pulses of an event with early parts already saved were accepted in an earlier file and are
        # not filtered again: the saved parts cut channel events, and a cut piece can fail on its own.
        if state.retained_row_event_ids is not None:
            carried_rows = np.flatnonzero(state.retained_row_event_ids > 0)
            carried_channel_events = channel_events.loc[channel_events['original_index'].isin(carried_rows), 'channel_event_id'].unique()
            readded = channel_events[channel_events['channel_event_id'].isin(carried_channel_events) &
                                     ~channel_events['channel_event_id'].isin(filtered_channel_events['channel_event_id'])]
            if len(readded) > 0:
                # (an empty filter result has no column types: do not concatenate with it)
                filtered_channel_events = pd.concat([filtered_channel_events, readded]).sort_index() if len(filtered_channel_events) > 0 else readded.copy()
    else:
        filtered_channel_events = channel_events.copy()

    if len(filtered_channel_events) == 0:
        print("    No channel events remaining after pre-merge filtering!")
        state.retained_eod_table = None
        state.retained_eod_waveforms = None
        state.retained_row_event_ids = None
        state.n_prev_retained = 0
        _save_early_parts_only(state, parameters, output_path)
        return

    if parameters['merge_events']:
        # Merge channel events across channels
        print(f"    Stage 2 - Merging channel events using max_merge_gap_seconds = {parameters['max_merge_gap_seconds']}")
        merged_events = merge_channel_events(filtered_channel_events, parameters['max_merge_gap_seconds'])

        if len(merged_events) == 0:
            print("No merged events created!")
            state.retained_eod_table = None
            state.retained_eod_waveforms = None
            state.retained_row_event_ids = None
            state.n_prev_retained = 0
            _save_early_parts_only(state, parameters, output_path)
            return
    else:
        merged_events = filtered_channel_events.copy()
        merged_events['merged_event_id'] = merged_events['channel_event_id']
        merged_events['event_start_time'] = merged_events['channel_start_time']
        merged_events['event_end_time'] = merged_events['channel_end_time']

    # Events with early parts already saved (case b below) are found again by their retained
    # pulses, because merged_event_id is renumbered in every file. The retained pulses are the
    # first rows of the combined table, in the order of state.retained_row_event_ids.
    continued_event_ids = {}   # {merged_event_id: pre-assigned event number}
    if state.retained_row_event_ids is not None:
        for eid in np.unique(state.retained_row_event_ids[state.retained_row_event_ids > 0]):
            retained_rows = np.flatnonzero(state.retained_row_event_ids == eid)
            mids = merged_events.loc[merged_events['original_index'].isin(retained_rows), 'merged_event_id'].unique()
            if len(mids) > 0 and not set(mids) & set(continued_event_ids):
                # The pulses of one event stay one event, even if the pulses that connected them lie in the saved parts
                in_event = merged_events['merged_event_id'].isin(mids)
                merged_events.loc[in_event, 'merged_event_id'] = mids[0]
                merged_events.loc[in_event, 'event_start_time'] = merged_events.loc[in_event, 'event_start_time'].min()
                merged_events.loc[in_event, 'event_end_time'] = merged_events.loc[in_event, 'event_end_time'].max()
                continued_event_ids[mids[0]] = int(eid)
        state.retained_row_event_ids = None
    saved_rows = []   # original_index of the pulses of early parts saved in this call

    # Flag events that reach the end of the file
    merged_events['reaches_file_end'] = merged_events['event_end_time'] >= file_start_time + dt.timedelta(seconds=len(data)/rate - parameters['max_ipi_seconds'])

    # Retain events that reach the end of the file and prepare data for next file
    events_at_end = merged_events[merged_events['reaches_file_end']].copy()
    if len(events_at_end) > 0 and not is_last_file:  # Don't retain for last file
        print(f"    Found {len(events_at_end['merged_event_id'].unique())} event(s) reaching file end - will retain for next file")

        # Calculate retention start index
        retain_start_time = events_at_end['event_start_time'].min() - dt.timedelta(seconds=parameters['margin'])
        retain_start_idx = max(0, int((retain_start_time - file_start_time).total_seconds() * rate))

        # Store audio for next iteration (unchanged — used for event WAV export)
        state.retained_data = data[retain_start_idx:, :].copy()
        state.retained_data_start_time = file_start_time + dt.timedelta(seconds=retain_start_idx / rate)
        # Store EOD table rows to skip re-detection of the retained region
        ret_eod_mask = combined_eod_table['midpoint_idx'] >= retain_start_idx
        state.retained_eod_table = combined_eod_table[ret_eod_mask].drop(columns=['original_index'], errors='ignore').copy()
        state.retained_audio_start_idx = retain_start_idx

        print(f"    Retaining {len(state.retained_data)} samples ({len(state.retained_data)/rate:.2f}s) starting from {state.retained_data_start_time}")
        print(f"    Retained {len(state.retained_eod_table)} EODs for next iteration")

        # ---- Case b: flush early parts of retained events that exceed 2x split_duration ----
        # The audio of an early part is written now. Its pulses and waveforms are kept in
        # state.early_parts and are written with the table of the event when the event ends.
        split_duration = parameters.get('split_duration', 0.0)
        if split_duration > 0:
            split_dur_samp = int(split_duration * rate)
            margin_samp = int(parameters['margin'] * rate)
            earliest_unsaved_samp = None  # within retained_data buffer
            for mid in events_at_end['merged_event_id'].unique():
                mid_eods = events_at_end[events_at_end['merged_event_id'] == mid]
                # The event audio starts one margin before the first pulse (as for unsplit events)
                event_start_in_buf = max(0, int(mid_eods['midpoint_idx'].min()) - retain_start_idx - margin_samp)
                event_retained_duration = (len(state.retained_data) - event_start_in_buf) / rate
                n_save = 0
                if event_retained_duration > 2 * split_duration:
                    # Pre-assign the event number if not already done in an earlier file
                    if mid not in continued_event_ids:
                        state.event_counter += 1
                        continued_event_ids[mid] = int(state.event_counter)
                    event_num = continued_event_ids[mid]
                    early = state.early_parts.setdefault(event_num, {
                        'n_parts': 0, 'eods': [], 'waveforms': [],
                        'start_time': state.retained_data_start_time + dt.timedelta(seconds=event_start_in_buf / rate)})
                    early['fname'] = fname
                    n_save = int((len(state.retained_data) - event_start_in_buf) / split_dur_samp) - 1
                    for i in range(n_save):
                        early['n_parts'] += 1
                        part_num = early['n_parts']
                        part_buf_start = event_start_in_buf + i * split_dur_samp
                        part_buf_end   = event_start_in_buf + (i + 1) * split_dur_samp
                        abs_part_start = retain_start_idx + part_buf_start
                        abs_part_end   = retain_start_idx + part_buf_end
                        part_audio = state.retained_data[part_buf_start:part_buf_end]
                        part_wall_start = state.retained_data_start_time + dt.timedelta(seconds=part_buf_start / rate)
                        part_eods = mid_eods[
                            (mid_eods['midpoint_idx'] >= abs_part_start) &
                            (mid_eods['midpoint_idx'] < abs_part_end)
                        ].copy()
                        saved_rows.extend(part_eods['original_index'].tolist())
                        early['waveforms'].extend([combined_eod_waveforms[j] for j in part_eods['original_index']])
                        # Table rows of this part: the indices count from the start of part 1
                        # (part k starts at (k - 1) x split_dur_samp, as in an event split at its end)
                        part_offset = (part_num - 1) * split_dur_samp
                        table_eods = part_eods.copy()
                        table_eods['event_id'] = event_num
                        table_eods['original_p1_idx'] = table_eods['p1_idx']
                        table_eods['original_p2_idx'] = table_eods['p2_idx']
                        table_eods['original_midpoint_idx'] = table_eods['midpoint_idx']
                        for col in ['p1_idx', 'p2_idx', 'p3_idx', 'midpoint_idx']:
                            if col in part_eods.columns:
                                # negative values (-1 = P2/P3 not set) are not sample indices; leave them
                                unset = part_eods[col] < 0 if col in ('p2_idx', 'p3_idx') else pd.Series(False, index=part_eods.index)
                                table_eods[col] = table_eods[col].where(unset, table_eods[col] - abs_part_start + part_offset)
                                part_eods[col] = part_eods[col].where(part_eods[col] < 0, part_eods[col] - abs_part_start)
                        table_eods['audio_part'] = part_num
                        table_eods['part_audio_start_sample'] = part_offset
                        early['eods'].append(table_eods)
                        part_audio_file = os.path.join(output_path, f'{fname[:-4]}_event_{event_num}_part_{part_num}.wav')
                        aio.write_audio(part_audio_file, part_audio, rate)
                        print(f"      Saved case-b part audio: {part_audio_file}")
                        if parameters['create_plots'] and len(part_eods) > 0:
                            create_event_plots(
                                event_id=event_num,
                                event_eods=part_eods,
                                event_data=part_audio,
                                event_start_time=part_wall_start,
                                sample_rate=rate,
                                output_path=output_path,
                                extraction_method=parameters['extraction_method'],
                                part_suffix=f'_part_{part_num}'
                            )
                # Track unsaved start for buffer trimming (an event without early parts is unsaved from its start)
                unsaved_buf_start = event_start_in_buf + n_save * split_dur_samp
                if earliest_unsaved_samp is None or unsaved_buf_start < earliest_unsaved_samp:
                    earliest_unsaved_samp = unsaved_buf_start
            # Trim retained buffer to discard saved samples (only if a part was saved in this call)
            if len(saved_rows) > 0 and earliest_unsaved_samp > 0:
                new_retain_abs = retain_start_idx + earliest_unsaved_samp
                state.retained_data = state.retained_data[earliest_unsaved_samp:].copy()
                state.retained_data_start_time = state.retained_data_start_time + dt.timedelta(seconds=earliest_unsaved_samp / rate)
                state.retained_audio_start_idx = new_retain_abs
                state.retained_eod_table = state.retained_eod_table[state.retained_eod_table['midpoint_idx'] >= new_retain_abs]
                print(f"    Case-b trim: removed {earliest_unsaved_samp} samples, {len(state.retained_eod_table)} EODs remain in buffer")
        # ---- End case b ----

    else:
        # Clear retention variables
        state.retained_data = None
        state.retained_data_start_time = None
        state.retained_eod_table = None
        state.retained_eod_waveforms = None
        state.retained_audio_start_idx = None
        if len(events_at_end) > 0:
            print(f"    Found {len(events_at_end['merged_event_id'].unique())} event(s) reaching file end (last file - not retaining)")

    # Events still pending at the file end are left for the next file (retained_data is set).
    # An event that does not reach the file end is final if it starts before the retained region
    # (its pulses inside the region are taken out of the retained table); one that starts inside
    # the region is left for the next file, where it is formed again from the retained table.
    # Without retention (no event at the end, or last file) every event is final.
    if state.retained_data is not None:
        event_first_idx = merged_events.groupby('merged_event_id')['midpoint_idx'].transform('min')
        safe_end_mask = ~merged_events['reaches_file_end'] & (event_first_idx < state.retained_audio_start_idx)
        processed_rows = np.concatenate([merged_events.loc[safe_end_mask, 'original_index'].values, np.array(saved_rows, dtype=int)])
        state.retained_eod_table = state.retained_eod_table[~state.retained_eod_table.index.isin(processed_rows)]
        state.retained_eod_waveforms = [combined_eod_waveforms[i] for i in state.retained_eod_table.index]
        row_merged_id = merged_events.set_index('original_index')['merged_event_id']
        state.retained_row_event_ids = np.array([continued_event_ids.get(row_merged_id.get(i), 0) for i in state.retained_eod_table.index], dtype=int)
        state.retained_eod_table = state.retained_eod_table.reset_index(drop=True)
    else:
        safe_end_mask = pd.Series(True, index=merged_events.index)
    events_to_filter = merged_events[safe_end_mask].copy()
    print(f"    Events to process normally: {len(events_to_filter['merged_event_id'].unique())}")

    # Post-merge filter: remove events based on size AND amplitude criteria
    if parameters['post_merge_filtering']:
        final_events = filter_events(events_to_filter, parameters['min_eods_postmerge'], parameters['min_amplitude'],
                                     min_run_pulses=parameters.get('min_amplitude_run', 1),
                                     max_ipi_seconds=parameters['max_ipi_seconds'])
        # The rest of an event with early parts already saved belongs to an accepted event: not filtered again
        continued_rest = events_to_filter[events_to_filter['merged_event_id'].isin(list(continued_event_ids)) &
                                          ~events_to_filter['merged_event_id'].isin(final_events['merged_event_id'])]
        if len(continued_rest) > 0:
            final_events = pd.concat([final_events, continued_rest]).sort_index() if len(final_events) > 0 else continued_rest.copy()
    else:
        final_events = events_to_filter.copy()

    # Early parts of events that do not continue (no pulses left, or the rest was filtered out)
    carried_event_ids = set(state.retained_row_event_ids[state.retained_row_event_ids > 0].tolist()) if state.retained_data is not None else set()
    final_merged_ids = set(final_events['merged_event_id'].unique())
    _save_early_parts_only(state, parameters, output_path,
                           keep=carried_event_ids | {eid for mid, eid in continued_event_ids.items() if mid in final_merged_ids})

    if len(final_events) == 0:
        print("    No final events to process after filtering!")
        return

    # Reassign sequential event IDs, re-using the pre-assigned IDs of events with early parts
    for mid in sorted(final_events['merged_event_id'].unique()):
        if mid in continued_event_ids:
            final_events.loc[final_events['merged_event_id'] == mid, 'event_id'] = continued_event_ids[mid]
        else:
            state.event_counter += 1
            final_events.loc[final_events['merged_event_id'] == mid, 'event_id'] = int(state.event_counter)

    state.n_prev_retained = 0

    # Clean up event data
    del merged_events, channel_events, filtered_channel_events, events_to_filter
    gc.collect()

    # Add event information to event_summaries
    # Create event summary directly from event_table BEFORE the processing loop
    for event_id in sorted(final_events['event_id'].unique()):
        event_id = int(event_id)
        event_eods = final_events[final_events['event_id'] == event_id]
        early = state.early_parts.pop(event_id, None)   # early parts of this event saved in earlier files

        # Limits of the audio saved now; the summary covers the early parts too
        event_start_time = max(file_start_time, event_eods['event_start_time'].iloc[0] - dt.timedelta(seconds=parameters['margin']))
        event_end_time = event_eods['event_end_time'].iloc[0] + dt.timedelta(seconds=parameters['margin'])
        if early is None:
            summary = _event_summary(event_id, event_eods, event_start_time, event_end_time, parameters)
        else:
            summary = _event_summary(event_id, pd.concat(early['eods'] + [event_eods], ignore_index=True),
                                     early['start_time'], event_end_time, parameters)

        state.event_summaries.append(summary)
        print("      Created event summary")

        # Save waveforms for this event
        event_eod_indices = event_eods['original_index'].values
        event_eod_waveforms = [combined_eod_waveforms[i] for i in event_eod_indices]
        if early is not None:
            event_eod_waveforms = early['waveforms'] + event_eod_waveforms
        if len(event_eod_waveforms) > 0:
            event_waveform_base = os.path.join(output_path, f'{fname[:-4]}_event_{event_id}_waveforms')
            save_waveforms(event_eod_waveforms, event_waveform_base, length=parameters['extraction_window'])
            print(f"      Saved event waveforms: {event_waveform_base}_waveforms")

        # Save audio segment for this event
        event_audio_start_idx = max(0, int((event_start_time - file_start_time).total_seconds() * rate))
        event_audio_end_idx = int((event_end_time - file_start_time).total_seconds() * rate)

        # Extract full event audio window
        event_data = data[event_audio_start_idx:event_audio_end_idx,:]

        # Determine split parameters for this event
        start_part = (early['n_parts'] if early is not None else 0) + 1
        split_duration = parameters.get('split_duration', 0.0)
        split_dur_samp = int(split_duration * rate) if split_duration > 0 else 0
        needs_parts = start_part > 1 or (split_duration > 0 and len(event_data) > split_dur_samp)

        # Compute p1/p2/midpoint indices relative to event audio segment (for eod_table)
        event_eods['original_p1_idx'] = event_eods['p1_idx']
        event_eods['original_p2_idx'] = event_eods['p2_idx']
        event_eods['original_midpoint_idx'] = event_eods['midpoint_idx']
        event_eods['p1_idx'] = event_eods['p1_idx'] - event_audio_start_idx
        event_eods['p2_idx'] = event_eods['p2_idx'].where(event_eods['p2_idx'] < 0, event_eods['p2_idx'] - event_audio_start_idx)
        event_eods['midpoint_idx'] = event_eods['midpoint_idx'] - event_audio_start_idx
        if 'p3_idx' in event_eods.columns:
            event_eods['p3_idx'] = event_eods['p3_idx'].where(event_eods['p3_idx'] < 0, event_eods['p3_idx'] - event_audio_start_idx)

        # Compute part boundaries and assign audio_part + part_audio_start_sample columns
        if needs_parts and split_duration > 0 and len(event_data) > split_dur_samp:
            part_boundaries = list(range(0, len(event_data), split_dur_samp)) + [len(event_data)]
            audio_parts = np.full(len(event_eods), -1, dtype=int)
            part_starts = np.full(len(event_eods), -1, dtype=int)
            for _pi in range(len(part_boundaries) - 1):
                _mask = (
                    (event_eods['midpoint_idx'].values >= part_boundaries[_pi]) &
                    (event_eods['midpoint_idx'].values < part_boundaries[_pi + 1])
                )
                audio_parts[_mask] = start_part + _pi
                part_starts[_mask] = part_boundaries[_pi]
            event_eods['audio_part'] = audio_parts
            event_eods['part_audio_start_sample'] = part_starts
        else:
            part_boundaries = None
            event_eods['audio_part'] = start_part
            event_eods['part_audio_start_sample'] = 0

        # Save event EOD table (always whole event, regardless of splitting)
        event_output_file = os.path.join(output_path, f'{fname[:-4]}_event_{event_id}_eod_table.csv')
        if early is None:
            event_eods.to_csv(event_output_file, index=False)
        else:
            # The indices count from the start of part 1: shift the pulses of this file behind the early parts
            table_eods = event_eods.copy()
            early_offset = early['n_parts'] * split_dur_samp
            table_eods['p1_idx'] = table_eods['p1_idx'] + early_offset
            table_eods['midpoint_idx'] = table_eods['midpoint_idx'] + early_offset
            # negative values (-1 = P2/P3 not set) are not sample indices; leave them
            table_eods['p2_idx'] = table_eods['p2_idx'].where(table_eods['original_p2_idx'] < 0, table_eods['p2_idx'] + early_offset)
            if 'p3_idx' in table_eods.columns:
                table_eods['p3_idx'] = table_eods['p3_idx'].where(table_eods['p3_idx'] < 0, table_eods['p3_idx'] + early_offset)
            table_eods['part_audio_start_sample'] = table_eods['part_audio_start_sample'] + early_offset
            table_eods = pd.concat(early['eods'] + [table_eods], ignore_index=True)
            table_eods['event_start_time'] = table_eods['event_start_time'].min()
            table_eods['event_end_time'] = table_eods['event_end_time'].max()
            table_eods.to_csv(event_output_file, index=False)
        print(f"      Saved event EOD table: {event_output_file}")

        # Save audio and plots — split into parts if event exceeds split_duration
        if needs_parts and split_duration > 0 and len(event_data) > split_dur_samp:
            for i in range(len(part_boundaries) - 1):
                part_num = start_part + i
                part_start = part_boundaries[i]
                part_end = part_boundaries[i + 1]
                part_audio = event_data[part_start:part_end]
                part_wall_start = event_start_time + dt.timedelta(seconds=part_start / rate)
                part_eods = event_eods[
                    (event_eods['midpoint_idx'] >= part_start) &
                    (event_eods['midpoint_idx'] < part_end)
                ].copy()
                part_eods['p1_idx'] = part_eods['p1_idx'] - part_start
                part_eods['p2_idx'] = part_eods['p2_idx'].where(part_eods['p2_idx'] < 0, part_eods['p2_idx'] - part_start)
                part_eods['midpoint_idx'] = part_eods['midpoint_idx'] - part_start
                if 'p3_idx' in part_eods.columns:
                    part_eods['p3_idx'] = part_eods['p3_idx'].where(part_eods['p3_idx'] < 0, part_eods['p3_idx'] - part_start)
                part_audio_file = os.path.join(output_path, f'{fname[:-4]}_event_{event_id}_part_{part_num}.wav')
                aio.write_audio(part_audio_file, part_audio, rate)
                print(f"      Saved part audio: {part_audio_file}")
                if parameters['create_plots'] and len(part_eods) > 0:
                    create_event_plots(
                        event_id=event_id,
                        event_eods=part_eods,
                        event_data=part_audio,
                        event_start_time=part_wall_start,
                        sample_rate=rate,
                        output_path=output_path,
                        extraction_method=parameters['extraction_method'],
                        part_suffix=f'_part_{part_num}'
                    )
        else:
            # Single audio/plot file — add part suffix only if this is a continuation
            part_suffix = f'_part_{start_part}' if needs_parts else ''
            event_audio_output_file = os.path.join(output_path, f'{fname[:-4]}_event_{event_id}{part_suffix}.wav')
            aio.write_audio(event_audio_output_file, event_data, rate)
            print(f"      Saved event audio segment: {event_audio_output_file}")
            if parameters['create_plots']:
                create_event_plots(
                    event_id=event_id,
                    event_eods=event_eods,
                    event_data=event_data,
                    event_start_time=event_start_time,
                    sample_rate=rate,
                    output_path=output_path,
                    extraction_method=parameters['extraction_method'],
                    part_suffix=part_suffix
                )
        del event_eods, event_eod_waveforms, event_data

    del final_events, events_at_end


def flush_pending_events(state, parameters, rate, output_path, data, file_start_time, fname, is_last_file):
    """Finalise events retained from the previous file when the current file adds no pulses.

    `data` is the combined audio (retained tail + current file) starting at file_start_time;
    `state`, `parameters`, `rate` and `output_path` are as in process_events.
    """
    if state.retained_eod_table is None:
        return
    state.n_prev_retained = len(state.retained_eod_table)
    flush_table = state.retained_eod_table.drop(columns=['original_index'], errors='ignore').copy()
    for col in ['midpoint_idx', 'p1_idx', 'p2_idx', 'p3_idx']:
        if col in flush_table.columns:
            # negative values (-1 = P2/P3 not set) are not sample indices; leave them
            flush_table[col] = flush_table[col].where(flush_table[col] < 0, flush_table[col] - state.retained_audio_start_idx)
    flush_table['relative_time_s'] -= state.retained_audio_start_idx / rate
    flush_waveforms = state.retained_eod_waveforms
    state.retained_eod_table = None
    state.retained_eod_waveforms = None
    state.retained_audio_start_idx = None
    print(f"    No new pulses in this file: finalising {len(flush_table)} retained EODs")
    process_events(state, parameters, rate, output_path, data, file_start_time, fname,
                   flush_table.reset_index(drop=True), flush_waveforms, is_last_file)



def create_event_plots(event_id, event_eods, event_data, event_start_time, sample_rate, output_path, max_plot_duration=300, extraction_method='differential', part_suffix=''):
    """
    Create detection plots for EOD events with memory-efficient handling.
    Adapts to PCA (single-ended) or Differential extraction methods.
    
    Parameters:
    -----------
    event_id : int
        Unique identifier for the event
    event_eods : pd.DataFrame
        DataFrame containing EOD detection data for this event
    event_data : np.ndarray
        Audio data for the event (samples x channels)
    event_start_time : datetime
        Start time of the event
    sample_rate : int
        Audio sampling rate
    output_path : str or Path
        Directory to save plots
    max_plot_duration : float
        Maximum duration (seconds) before applying downsampling
    extraction_method : str
        'PCA' for single-ended data or 'Differential' for differential data
    
    Returns:
    --------
    str : Path to saved plot file
    """
    print(f"        Creating event plot (method: {extraction_method})...")
    
    # Calculate event properties
    event_duration = len(event_data) / sample_rate
    event_size_mb = event_data.nbytes / (1024 * 1024)
    print(f"        Event duration: {event_duration:.1f}s, size: {event_size_mb:.1f}MB")
    
    if len(event_eods) == 0:
        print(f"        Warning: No EODs found for event {event_id}")
        return None
    
    # Get channel event information with fallback handling
    merged_channel_event_ids = event_eods['channel_event_id'].unique()
    
    # Handle merge_iteration data with robust fallback
    if 'merge_iteration' in event_eods.columns and not event_eods['merge_iteration'].isna().all():
        merge_event_data = (event_eods[['channel_event_id', 'merge_iteration']]
                            .drop_duplicates()
                            .sort_values('merge_iteration')
                            .reset_index(drop=True))
        
        if len(merge_event_data) > 0:
            max_iteration = int(merge_event_data['merge_iteration'].max())
            color_map = plt.get_cmap('tab20', max_iteration + 1)
            channel_event_colors = {
                int(iteration): color_map(i) 
                for i, iteration in enumerate(merge_event_data['merge_iteration'].unique())
            }
        else:
            # Fallback if merge data is empty
            merge_event_data = pd.DataFrame({
                'channel_event_id': merged_channel_event_ids, 
                'merge_iteration': [1] * len(merged_channel_event_ids)
            })
            channel_event_colors = {1: plt.get_cmap('tab20')(0)}
    else:
        print(f"        No merge iteration data available for event {event_id}, using default coloring")
        merge_event_data = pd.DataFrame({
            'channel_event_id': merged_channel_event_ids, 
            'merge_iteration': [1] * len(merged_channel_event_ids)
        })
        color_map = plt.get_cmap('tab20', len(merged_channel_event_ids))
        channel_event_colors = {1: color_map(0)}
    
    # Calculate plotting parameters
    offset_diff = np.max(event_eods['eod_amplitude']) * 1.5
    
    # Determine downsampling strategy
    if event_duration > max_plot_duration:
        plot_step = 3  # Fixed 3x downsampling for long events
        print(f"        Long event detected - applying 3x downsampling")
    else:
        plot_step = 1  # Original resolution for shorter events
        print(f"        Normal event - using original resolution")
    
    # Determine data format and plotting parameters based on extraction method.
    # 'single_channel' and 'pca' both plot raw per-channel data (n_channels lanes, eod_channel
    # is a raw channel index); only 'differential' plots diff pairs (n_channels-1 lanes,
    # eod_channel is a pair index). Old 'PCA'/'Differential' strings accepted for backward compat.
    is_single_ended = extraction_method in ('pca', 'single_channel', 'PCA')
    # Lane ch is centred at (ch + 0.5) * offset_diff. A single-ended lane is an electrode
    # (position ch), a differential lane is the pair (ch, ch+1) (position ch + 0.5), so
    # pulse_location (electrode units) maps to (location + location_lane_offset) * offset_diff.
    location_lane_offset = 0.5 if is_single_ended else 0.0
    n_channels = event_data.shape[1]
    if is_single_ended:
        n_plot_channels = n_channels
        channel_label_prefix = 'Ch'
        plot_title_method = 'PCA' if extraction_method in ('pca', 'PCA') else 'Single-Ended'
    else:  # Differential
        n_plot_channels = n_channels - 1
        channel_label_prefix = 'Ch'
        plot_title_method = 'Differential'
    
    # Create the plot
    plt.figure(figsize=(20, 8))
    
    # Plot signals for each channel
    for ch in range(n_plot_channels):
        # Calculate signal data based on extraction method
        if is_single_ended:
            # Use single-ended channel data
            channel_data = event_data[::plot_step, ch]
            ch_label = f'{channel_label_prefix}{ch}'
        else:  # Differential
            # Calculate differential signal
            channel_data = np.diff(event_data[::plot_step, ch:ch+2], axis=1).flatten()
            ch_label = f'{channel_label_prefix}{ch}-{ch+1}'
        
        # Create time coordinates for downsampled data
        time_indices = np.arange(0, len(event_data), plot_step)[:len(channel_data)]
        time_offsets = pd.to_timedelta(time_indices / sample_rate, unit='s')
        x_coords = event_start_time + time_offsets
        
        plt.plot(x_coords, channel_data + (ch + 0.5) * offset_diff, linewidth=0.5, label=ch_label)
        
        # Plot detected pulses for this channel
        ch_eods = event_eods[event_eods['eod_channel'] == ch]
        if len(ch_eods) > 0:
            # Plot peaks (red)
            if 'p1_idx' in ch_eods.columns:
                peak_sample_indices = ch_eods['p1_idx'].values.astype(np.int64)
                valid_peaks = ((peak_sample_indices >= 0) & 
                                (peak_sample_indices < len(event_data)) & 
                                (~np.isnan(peak_sample_indices)))
                
                if np.any(valid_peaks):
                    valid_peak_samples = peak_sample_indices[valid_peaks]
                    peak_timestamps = event_start_time + pd.to_timedelta(valid_peak_samples / sample_rate, unit='s')
                    
                    if is_single_ended:
                        peak_values = event_data[valid_peak_samples, ch]
                    else:
                        peak_values = np.diff(event_data[valid_peak_samples, ch:ch+2], axis=1).flatten()
                    
                    plt.plot(peak_timestamps, peak_values + (ch + 0.5) * offset_diff, 
                            'o', markersize=3, color='red', alpha=0.8, 
                            label='P1' if ch == 0 else "")
            
            # Plot troughs (blue)
            if 'p2_idx' in ch_eods.columns:
                trough_sample_indices = ch_eods['p2_idx'].values.astype(np.int64)
                valid_troughs = ((trough_sample_indices >= 0) & 
                                (trough_sample_indices < len(event_data)) & 
                                (~np.isnan(trough_sample_indices)))
                
                if np.any(valid_troughs):
                    valid_trough_samples = trough_sample_indices[valid_troughs]
                    trough_timestamps = event_start_time + pd.to_timedelta(valid_trough_samples / sample_rate, unit='s')
                    
                    if is_single_ended:
                        trough_values = event_data[valid_trough_samples, ch]
                    else:
                        trough_values = np.diff(event_data[valid_trough_samples, ch:ch+2], axis=1).flatten()
                    
                    plt.plot(trough_timestamps, trough_values + (ch + 0.5) * offset_diff, 
                            'o', markersize=3, color='blue', alpha=0.8, 
                            label='P2' if ch == 0 else "")
            
            # Plot pulse_location visualization for this channel
            if 'pulse_location' in ch_eods.columns and len(ch_eods) > 0:
                for _, eod_row in ch_eods.iterrows():
                    if 'p1_idx' in eod_row and not pd.isna(eod_row['p1_idx']):
                        p1_idx = int(eod_row['p1_idx'])
                        if p1_idx >= 0 and p1_idx < len(event_data) and 'pulse_location' in eod_row:
                            peak_loc = eod_row['pulse_location']
                            if not pd.isna(peak_loc):
                                p1_timestamp = event_start_time + pd.to_timedelta(p1_idx / sample_rate, unit='s')
                                location_y = (peak_loc + location_lane_offset) * offset_diff
                                # Draw thin line from channel offset to pulse_location offset
                                plt.plot([p1_timestamp, p1_timestamp], [(ch + 0.5) * offset_diff, location_y], 
                                        'k-', linewidth=0.5, alpha=0.6)
                                # Mark pulse_location with small black marker
                                plt.plot(p1_timestamp, location_y, 'ko', markersize=2, alpha=0.8)
        
        # Clean up arrays immediately to save memory
        del channel_data, x_coords
        gc.collect()
    
    # Overlay colored boxes for each original channel event
    # A single channel event (e.g. ignore_channel=True) has no merge structure to show
    show_channel_event_boxes = len(merge_event_data) > 1
    midpoints_for_merge_lines = []
    for _, merge_event_row in (merge_event_data.iterrows() if show_channel_event_boxes else []):
        cid = merge_event_row['channel_event_id']
        iteration = int(merge_event_row['merge_iteration'])
        ce_eods = event_eods[event_eods['channel_event_id'] == cid]
        
        if len(ce_eods) == 0:
            continue
            
        # Lane of the channel event: the channel with most of its pulses (all of them unless the
        # event was built with ignore_channel, where its pulses come from several channels)
        ch = ce_eods['eod_channel'].mode().iloc[0]
        
        # Calculate time bounds for this channel event
        if 'midpoint_idx' in ce_eods.columns:
            min_sample = int(np.nanmin(ce_eods['midpoint_idx']))
            max_sample = int(np.nanmax(ce_eods['midpoint_idx']))
            min_timestamp = event_start_time + pd.to_timedelta(min_sample / sample_rate, unit='s')
            max_timestamp = event_start_time + pd.to_timedelta(max_sample / sample_rate, unit='s')
            mean_sample = int(np.nanmean(ce_eods['midpoint_idx']))
            mean_timestamp = event_start_time + pd.to_timedelta(mean_sample / sample_rate, unit='s')
        else:
            min_timestamp = event_start_time
            max_timestamp = event_start_time + pd.to_timedelta(len(event_data) / sample_rate, unit='s')
            mean_timestamp = event_start_time + pd.to_timedelta(len(event_data) / (2 * sample_rate), unit='s')
        
        width_seconds = (max_timestamp - min_timestamp).total_seconds()
        
        # Convert timestamps to matplotlib format
        min_timestamp_mpl = mdates.date2num(min_timestamp.to_pydatetime())
        width_days = width_seconds / 86400.0  # Convert to days for matplotlib
        mean_timestamp_mpl = mdates.date2num(mean_timestamp.to_pydatetime())
        
        # Store midpoint for merge lines
        midpoints_for_merge_lines.append((mean_timestamp_mpl, (ch + 0.5) * offset_diff, iteration))
        
        # Draw colored rectangle for this channel event
        rect = mpatches.Rectangle(
            (min_timestamp_mpl, (ch + 0.5) * offset_diff - 0.5 * offset_diff),
            width_days, offset_diff,
            linewidth=2, edgecolor=channel_event_colors[iteration], 
            facecolor='none', alpha=0.7, zorder=10
        )
        plt.gca().add_patch(rect)
        
        # Add iteration number annotation
        text_timestamp_mpl = min_timestamp_mpl + width_days * 0.05
        text_y = (ch + 0.5) * offset_diff + 0.3 * offset_diff
        plt.text(text_timestamp_mpl, text_y, str(iteration), 
                fontsize=12, fontweight='bold', 
                color=channel_event_colors[iteration], 
                bbox=dict(boxstyle='circle,pad=0.3', facecolor='white', 
                            edgecolor=channel_event_colors[iteration], alpha=0.8),
                ha='center', va='center', zorder=15)
        
        # Draw mean midpoint marker
        plt.plot([mean_timestamp_mpl], [(ch + 0.5) * offset_diff], 
                marker='s', color=channel_event_colors[iteration], 
                markersize=10, zorder=11)
    
    # Draw lines connecting merged channel events (merge path)
    if len(midpoints_for_merge_lines) > 1:
        midpoints_sorted = sorted(midpoints_for_merge_lines, key=lambda x: x[0])  # Sort by time
        plt.plot([m[0] for m in midpoints_sorted], [m[1] for m in midpoints_sorted], 
                color='black', linestyle='--', linewidth=2, alpha=0.5, zorder=12)
    
    # Configure plot appearance
    # plt.ylim(bottom=None, top=(n_plot_channels - 0.5) * offset_diff)
    
    title_base = f'Event {event_id} - {plot_title_method} EOD Detections'
    if plot_step > 1:
        title_base += f' (downsampled {plot_step}x)'
    title_base += f'\nDuration: {event_duration:.1f}s'
    if show_channel_event_boxes:
        title_base += ' - Colored boxes: merged channel events'
    plt.title(title_base)
    
    plt.legend(loc='upper right')
    plt.xlabel('Time')
    plt.ylabel('Voltage (stacked by channel)')
    
    # Format x-axis for better timestamp readability
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
    plt.gca().xaxis.set_major_locator(mdates.SecondLocator(interval=max(1, int(event_duration/10))))
    plt.xticks(rotation=45)
    
    # Save plot
    plot_filename = f'event_{event_id:03d}{part_suffix}_detection.png'
    plot_path = Path(output_path) / plot_filename
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    plt.clf()
    plt.close('all')
    
    print(f"        Created plot: {plot_filename}")
    return str(plot_path)


############################### Clustering and Tracking ######################################

def normalize_waveforms(eod_snippets, snippet_p1_idc, snippet_p2_idc, 
                       method='p1_unity', baseline_correction=True,
                       min_amplitude_threshold=0.001, return_normalization_info=False,
                       crop_and_interpolate=False, crop_factor=7, target_length=150,
                       pulse_mode='biphasic'):
    """
    Normalize EOD waveforms for visualization, averaging, and classification.
    
    Parameters
    ----------
    eod_snippets : list of arrays
        List of EOD waveform snippets (variable or fixed length)
    snippet_p1_idc : array
        P1 (normalizing peak) indices within each snippet
    snippet_p2_idc : array  
        P2 (opposite polarity) indices within each snippet. -1 marks P1-only snippets
        (monophasic envelope route): they are already baseline-corrected, 'peak_to_peak'
        reduces to 'p1_unity', and cropping uses the FWHM of P1 instead of the P1-P2 distance.
    method : str, default 'p1_unity'
        Normalization method:
        - 'p1_unity': P1 amplitude = +1 (head-positive orientation)
        - 'peak_to_peak': Normalize by P1-P2 amplitude difference, P1 = +1
        - 'rms': Root mean square normalization
        - 'zscore': Z-score normalization (mean=0, std=1)
        - 'minmax': Min-max scaling to [0, 1] range
    baseline_correction : bool, default True
        Remove DC offset by centering around baseline
    min_amplitude_threshold : float, default 0.001
        Minimum P1-P2 amplitude difference for valid normalization
    return_normalization_info : bool, default False
        If True, return additional normalization metadata
    crop_and_interpolate : bool, default False
        If True, crop waveforms relative to P-P duration and interpolate to fixed length.
        Removes excess baseline and normalizes temporal scale across different pulse durations.
    crop_factor : float, default 7
        Multiplier for peak-peak duration to define crop window size (only used if crop_and_interpolate=True)
    target_length : int, default 150
        Target number of samples after interpolation (only used if crop_and_interpolate=True)
    pulse_mode : str, default 'biphasic'
        'monophasic' treats every snippet as P1-only (the P2 index, a noise/undershoot companion
        of a monophasic pulse, is ignored): no baseline re-estimation (the snippets are already
        median-corrected by extract_pulse_snippets) and cropping by the FWHM of P1.
    
    Returns
    -------
    normalized_snippets : list of arrays
        Normalized waveform snippets, one per input snippet in the same order. A snippet that
        cannot be normalized (invalid indices, error) is replaced by zeros of length
        target_length and listed in rejected_indices.
    normalization_info : dict (optional)
        Metadata about normalization process, arrays aligned with the input snippets
        (NaN for rejected ones):
        - original_p1_amplitudes, original_p2_amplitudes
        - scaling_factors, baseline_offsets
        - rejected_indices (waveforms that failed normalization)
    
    Notes
    -----
    - All waveforms are oriented so P1 is positive (head-positive)
    - Waveforms with insufficient P1-P2 amplitude difference are flagged # DEACTIVATED, UNNECESSARY
    - For machine learning applications, consider 'zscore' method
    - For visualization and averaging, 'p1_unity' or 'peak_to_peak' work well
    - Crop and interpolate option useful for waveform similarity comparisons with minimal baseline interference
    """
    
    if len(eod_snippets) == 0:
        if return_normalization_info:
            return [], {'rejected_indices': [], 'scaling_factors': [], 'baseline_offsets': []}
        return []
    
    # Validate inputs
    n_snippets = len(eod_snippets)
    if len(snippet_p1_idc) != n_snippets or len(snippet_p2_idc) != n_snippets:
        raise ValueError("Length mismatch between snippets and P1/P2 indices")
    
    # Initialize output
    normalized_snippets = []
    rejected_indices = []
    crop_windows = []  # length in samples of the crop window each snippet was resampled from (0 = none)
    
    # Normalization metadata
    original_p1_amplitudes = []
    original_p2_amplitudes = []
    scaling_factors = []
    baseline_offsets = []
    
    for i, snippet in enumerate(eod_snippets):
        try:
            # Get P1 and P2 indices for this snippet
            p1_idx = int(snippet_p1_idc[i])
            p2_idx = int(snippet_p2_idc[i])
            has_p2 = p2_idx >= 0 and pulse_mode != 'monophasic'
            
            # Validate indices (P2 = -1 is valid: P1-only snippet)
            if p1_idx < 0 or p1_idx >= len(snippet) or (has_p2 and p2_idx >= len(snippet)):
                print(f"Warning: Invalid P1/P2 indices for snippet {i}, skipping")
                rejected_indices.append(i)
                snippet = np.zeros(target_length)
                normalized_snippets.append(snippet)
                crop_windows.append(0)
                original_p1_amplitudes.append(np.nan)
                original_p2_amplitudes.append(np.nan)
                scaling_factors.append(np.nan)
                baseline_offsets.append(np.nan)
                continue
            
            # Get original amplitudes
            # original_snippet = snippet.copy()
            p1_amp = snippet[p1_idx]
            p2_amp = snippet[p2_idx] if has_p2 else 0.0
            original_p1_amp = p1_amp
            original_p2_amp = p2_amp
            
            # # Check for sufficient amplitude difference
            # amplitude_diff = abs(p1_amp - p2_amp)
            # if amplitude_diff < min_amplitude_threshold:
            #     print(f"Warning: Insufficient amplitude difference ({amplitude_diff:.6f}) for snippet {i}, skipping")
            #     rejected_indices.append(i)
            #     continue
            
            # Baseline correction
            baseline_offset = 0
            # P1-only snippets were already median-baseline corrected by extract_pulse_snippets_p1;
            # the first-10-samples baseline would be noisy (and can hit a neighbouring pulse)
            if baseline_correction and has_p2:
                if method == 'zscore':
                    # For zscore, baseline correction is part of the method
                    baseline_offset = np.mean(snippet)
                else:
                    # Use pre-P1 baseline if available, otherwise whole waveform mean
                    if p1_idx >= 10:
                        baseline_offset = np.mean(snippet[:min(10, p1_idx)])
                    else:
                        baseline_offset = np.mean(snippet)
                snippet = snippet - baseline_offset
                # Update amplitudes after baseline correction
                p1_amp = snippet[p1_idx]
                p2_amp = snippet[p2_idx]
            
            # Ensure P1 is positive (head-positive orientation)
            if p1_amp < 0:
                snippet = -snippet
                p1_amp = -p1_amp
                p2_amp = -p2_amp
            
            # Apply normalization method
            if method == 'p1_unity':
                # P1 amplitude = +1
                scale_factor = 1.0 / p1_amp if p1_amp != 0 else 1.0
                snippet = snippet * scale_factor
                
            elif method == 'peak_to_peak':
                # Normalize by P1-P2 difference, P1 = +1
                amplitude_diff = p1_amp - p2_amp
                scale_factor = 1.0 / amplitude_diff if amplitude_diff != 0 else 1.0
                snippet = snippet * scale_factor
                
            elif method == 'rms':
                # RMS normalization
                rms = np.sqrt(np.mean(snippet**2))
                scale_factor = 1.0 / rms if rms != 0 else 1.0
                snippet = snippet * scale_factor
                
            elif method == 'zscore':
                # Z-score normalization (mean=0, std=1)
                mean_val = np.mean(snippet)
                std_val = np.std(snippet)
                if std_val != 0:
                    snippet = (snippet - mean_val) / std_val
                    scale_factor = 1.0 / std_val
                else:
                    scale_factor = 1.0
                    
            elif method == 'minmax':
                # Min-max scaling to [0, 1]
                min_val = np.min(snippet)
                max_val = np.max(snippet)
                if max_val != min_val:
                    snippet = (snippet - min_val) / (max_val - min_val)
                    scale_factor = 1.0 / (max_val - min_val)
                else:
                    scale_factor = 1.0
                    
            else:
                raise ValueError(f"Unknown normalization method: {method}")
            
            # Apply cropping and interpolation if requested
            crop_window_samples = 0
            if crop_and_interpolate:
                # Calculate peak-peak duration and midpoint (P1-only: FWHM of P1, centred on P1)
                if has_p2:
                    pp_duration = abs(p2_idx - p1_idx)
                    midpoint = (p1_idx + p2_idx) // 2
                else:
                    fwhm_samples = calc_fwhm_width([snippet], [p1_idx], 1)[0] / 1e6
                    pp_duration = fwhm_samples if np.isfinite(fwhm_samples) and fwhm_samples >= 1 else 10
                    midpoint = p1_idx
                
                # Define crop window: crop_factor × P-P duration, centered on midpoint
                half_window = int(pp_duration * crop_factor / 2)
                start_idx = max(0, midpoint - half_window)
                end_idx = min(len(snippet), midpoint + half_window)
                
                # Crop waveform
                cropped = snippet[start_idx:end_idx]
                
                # Handle edge case: very short crop
                if len(cropped) < 2:
                    # Use wider window around midpoint
                    start_idx = max(0, midpoint - 25)
                    end_idx = min(len(snippet), midpoint + 25)
                    cropped = snippet[start_idx:end_idx]
                
                # Interpolate to fixed length
                if len(cropped) >= 2:
                    crop_window_samples = len(cropped)
                    x_old = np.linspace(0, 1, len(cropped))
                    x_new = np.linspace(0, 1, target_length)
                    
                    # Use linear interpolation (fast and sufficient for EODs)
                    f = interp1d(x_old, cropped, kind='linear', fill_value='extrapolate')
                    snippet = f(x_new)
                else:
                    # Fallback: pad with zeros if something went wrong
                    snippet = np.zeros(target_length)
            
            # Metadata and snippet are appended together so that all outputs stay aligned
            original_p1_amplitudes.append(original_p1_amp)
            original_p2_amplitudes.append(original_p2_amp)
            baseline_offsets.append(baseline_offset)
            scaling_factors.append(scale_factor)
            normalized_snippets.append(snippet)
            crop_windows.append(crop_window_samples)
            
        except Exception as e:
            print(f"Warning: Failed to normalize snippet {i}: {e}")
            rejected_indices.append(i)
            # Placeholders keep the outputs aligned with the input snippets
            normalized_snippets.append(np.zeros(target_length))
            crop_windows.append(0)
            original_p1_amplitudes.append(np.nan)
            original_p2_amplitudes.append(np.nan)
            scaling_factors.append(np.nan)
            baseline_offsets.append(np.nan)
    
    print(f"Normalized {n_snippets - len(rejected_indices)}/{n_snippets} waveforms using '{method}' method")
    if len(rejected_indices) > 0:
        print(f"Rejected {len(rejected_indices)} waveforms due to normalization issues")
    
    if return_normalization_info:
        normalization_info = {
            'method': method,
            'baseline_correction': baseline_correction,
            'min_amplitude_threshold': min_amplitude_threshold,
            'original_p1_amplitudes': np.array(original_p1_amplitudes),
            'original_p2_amplitudes': np.array(original_p2_amplitudes),
            'scaling_factors': np.array(scaling_factors),
            'baseline_offsets': np.array(baseline_offsets),
            'rejected_indices': rejected_indices,
            'crop_window_samples': np.array(crop_windows),
            'n_normalized': n_snippets - len(rejected_indices),
            'n_rejected': len(rejected_indices)
        }
        return normalized_snippets, normalization_info
    
    return normalized_snippets


def plot_normalization_comparison(original_snippets, normalized_snippets, 
                                snippet_p1_idc, snippet_p2_idc,
                                normalization_info=None, n_examples=5, 
                                figsize=(15, 10), save_path=None):
    """
    Create comparison plots showing original vs normalized waveforms.
    
    Parameters
    ----------
    original_snippets : list of arrays
        Original EOD waveform snippets
    normalized_snippets : list of arrays
        Normalized EOD waveform snippets
    snippet_p1_idc : array
        P1 indices within each snippet
    snippet_p2_idc : array
        P2 indices within each snippet
    normalization_info : dict, optional
        Normalization metadata from normalize_waveforms
    n_examples : int, default 5
        Number of example waveforms to plot
    figsize : tuple, default (15, 10)
        Figure size
    save_path : str, optional
        Path to save the plot
    """
    
    if len(normalized_snippets) == 0:
        print("No normalized waveforms to plot")
        return
    
    n_examples = min(n_examples, len(normalized_snippets))
    indices = np.linspace(0, len(normalized_snippets)-1, n_examples, dtype=int)
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # Plot 1: Example original waveforms
    ax1 = axes[0, 0]
    for i, idx in enumerate(indices):
        if idx < len(original_snippets):
            snippet = original_snippets[idx]
            p1_idx = int(snippet_p1_idc[idx]) if idx < len(snippet_p1_idc) else len(snippet)//2
            p2_idx = int(snippet_p2_idc[idx]) if idx < len(snippet_p2_idc) else len(snippet)//2
            
            ax1.plot(snippet, alpha=0.7, label=f'EOD {idx}')
            ax1.plot(p1_idx, snippet[p1_idx], 'ro', markersize=4)
            if p2_idx >= 0:
                ax1.plot(p2_idx, snippet[p2_idx], 'bo', markersize=4)
    
    ax1.set_title('Original Waveforms')
    ax1.set_xlabel('Sample')
    ax1.set_ylabel('Amplitude')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Example normalized waveforms
    ax2 = axes[0, 1]
    for i, idx in enumerate(indices):
        # normalized_snippets is aligned with the input snippets; rejected ones are zero placeholders
        orig_idx = idx
        if normalization_info and orig_idx in normalization_info['rejected_indices']:
            continue
        snippet = normalized_snippets[orig_idx]
        
        if orig_idx < len(snippet_p1_idc):
            p1_idx = int(snippet_p1_idc[orig_idx])
            p2_idx = int(snippet_p2_idc[orig_idx])
            
            ax2.plot(snippet, alpha=0.7, label=f'EOD {orig_idx}')
            if p1_idx < len(snippet):
                ax2.plot(p1_idx, snippet[p1_idx], 'ro', markersize=4)
            if 0 <= p2_idx < len(snippet):
                ax2.plot(p2_idx, snippet[p2_idx], 'bo', markersize=4)
    
    method_title = normalization_info['method'] if normalization_info else 'normalized'
    ax2.set_title(f'Normalized Waveforms ({method_title})')
    ax2.set_xlabel('Sample')
    ax2.set_ylabel('Normalized Amplitude')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: All normalized waveforms overlay
    ax3 = axes[1, 0]
    for snippet in normalized_snippets:
        ax3.plot(snippet, alpha=0.3, color='blue', linewidth=0.5)
    
    # Plot mean waveform
    if len(normalized_snippets) > 0:
        # Align all waveforms to same length for averaging
        max_length = max(len(s) for s in normalized_snippets)
        aligned_waveforms = []
        for snippet in normalized_snippets:
            if len(snippet) == max_length:
                aligned_waveforms.append(snippet)
            else:
                # Simple padding/truncation
                if len(snippet) < max_length:
                    padded = np.pad(snippet, (0, max_length - len(snippet)), 'constant')
                    aligned_waveforms.append(padded)
                else:
                    aligned_waveforms.append(snippet[:max_length])
        
        if aligned_waveforms:
            mean_waveform = np.mean(aligned_waveforms, axis=0)
            ax3.plot(mean_waveform, 'r-', linewidth=2, label='Mean')
            ax3.legend()
    
    ax3.set_title(f'All Normalized Waveforms (n={len(normalized_snippets)})')
    ax3.set_xlabel('Sample')
    ax3.set_ylabel('Normalized Amplitude')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Normalization statistics
    ax4 = axes[1, 1]
    if normalization_info:
        valid_indices = ~np.isnan(normalization_info['scaling_factors'])
        if np.any(valid_indices):
            scaling_factors = normalization_info['scaling_factors'][valid_indices]
            p1_amps = normalization_info['original_p1_amplitudes'][valid_indices]
            
            ax4.scatter(p1_amps, scaling_factors, alpha=0.6)
            ax4.set_xlabel('Original P1 Amplitude')
            ax4.set_ylabel('Scaling Factor')
            ax4.set_title(f'Normalization Scaling\n({normalization_info["n_normalized"]} normalized, {normalization_info["n_rejected"]} rejected)')
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, 'No valid normalization data', ha='center', va='center', transform=ax4.transAxes)
    else:
        ax4.text(0.5, 0.5, 'No normalization info available', ha='center', va='center', transform=ax4.transAxes)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Normalization comparison plot saved to: {save_path}")
    
    plt.show()
    
    return fig

def create_tracking_plot(event_id, event_eods, event_data, event_start_time, sample_rate, output_path, max_plot_duration=300, extraction_method='differential'):
    """
    Create tracking plots for EOD events with memory-efficient handling.
    Adapts to PCA (single-ended) or Differential extraction methods.
    
    Parameters:
    -----------
    event_id : str
        Unique identifier for the event
    event_eods : pd.DataFrame
        DataFrame containing EOD detection data for this event
    event_data : np.ndarray
        Audio data for the event (samples x channels)
    event_start_time : datetime
        Start time of the event
    sample_rate : int
        Audio sampling rate
    output_path : str or Path
        Directory to save plots
    max_plot_duration : float
        Maximum duration (seconds) before applying downsampling
    extraction_method : str
        'PCA' for single-ended data or 'Differential' for differential data
    
    Returns:
    --------
    str : Path to saved plot file
    """
    print(f"        Creating event plot (method: {extraction_method})...")
    
    # Calculate event properties
    event_duration = len(event_data) / sample_rate
    event_size_mb = event_data.nbytes / (1024 * 1024)
    print(f"        Event duration: {event_duration:.1f}s, size: {event_size_mb:.1f}MB")
    
    if len(event_eods) == 0:
        print(f"        Warning: No EODs found for event {event_id}")
        return None
    
    # Determine fish IDs from tracking data if available
    fish_ids = event_eods['fish_id'].unique() if 'fish_id' in event_eods.columns else []
    if len(fish_ids) == 0:
        print(f"        No fish IDs associated with this event")
        return None
    
    # Create color map for fish IDs
    color_map = plt.get_cmap('tab10', len(fish_ids))
    
    if len(fish_ids) > 1:
        id_colors = {
            int(iteration): color_map(i) 
            for i, iteration in enumerate(event_eods['fish_id'].unique())
        }
    else:
        id_colors = {fish_ids[0]: color_map(0)}
    
    # Calculate plotting parameters
    offset_diff = np.max(event_eods['eod_amplitude']) * 1.5
    
    # Determine downsampling strategy
    if event_duration > max_plot_duration:
        plot_step = 3  # Fixed 3x downsampling for long events
        print(f"        Long event detected - applying 3x downsampling")
    else:
        plot_step = 1  # Original resolution for shorter events
        print(f"        Normal event - using original resolution")
    
    # Determine data format and plotting parameters based on extraction method.
    # See create_event_plots for why 'single_channel' and 'pca' share plotting logic.
    is_single_ended = extraction_method in ('pca', 'single_channel', 'PCA')
    # Lane i is centred at i * offset_diff. A single-ended lane is an electrode (position i), a
    # differential lane is the pair (i, i+1) (position i + 0.5), so pulse_location (electrode
    # units) maps to (location + location_lane_offset) * offset_diff.
    location_lane_offset = 0.0 if is_single_ended else -0.5
    n_channels = event_data.shape[1]
    if is_single_ended:
        n_plot_channels = n_channels
        channel_label_prefix = 'Ch'
        plot_title_method = 'PCA' if extraction_method in ('pca', 'PCA') else 'Single-Ended'
    else:  # Differential
        n_plot_channels = n_channels - 1
        channel_label_prefix = 'Ch'
        plot_title_method = 'Differential'
    
    # Create the plot
    plt.figure(figsize=(20, 8))
    
    # Plot signals for each channel
    for i in range(n_plot_channels):
        # Calculate signal data based on extraction method
        if is_single_ended:
            # Use single-ended channel data
            channel_data = event_data[::plot_step, i]
            ch_label = f'{channel_label_prefix}{i}'
        else:  # Differential
            # Calculate differential signal
            channel_data = np.diff(event_data[::plot_step, i:i+2], axis=1).flatten()
            ch_label = f'{channel_label_prefix}{i}-{i+1}'
        
        # Create time coordinates for downsampled data
        time_indices = np.arange(0, len(event_data), plot_step)[:len(channel_data)]
        time_offsets = pd.to_timedelta(time_indices / sample_rate, unit='s')
        x_coords = event_start_time + time_offsets
        
        plt.plot(x_coords, channel_data + i * offset_diff, linewidth=0.5, label=ch_label)
        
        # Plot detected pulses for this channel and fish id
        for fish_id in fish_ids:
        
            ch_eods = event_eods[(event_eods['eod_channel'] == i) & (event_eods['fish_id'] == fish_id)]
            if len(ch_eods) > 0:
                # Plot peaks (red)
                if 'p1_idx' in ch_eods.columns:
                    peak_sample_indices = ch_eods['p1_idx'].values.astype(np.int64)
                    valid_peaks = ((peak_sample_indices >= 0) & 
                                    (peak_sample_indices < len(event_data)) & 
                                    (~np.isnan(peak_sample_indices)))
                    
                    if np.any(valid_peaks):
                        valid_peak_samples = peak_sample_indices[valid_peaks]
                        peak_timestamps = event_start_time + pd.to_timedelta(valid_peak_samples / sample_rate, unit='s')
                        
                        if is_single_ended:
                            peak_values = event_data[valid_peak_samples, i]
                        else:
                            peak_values = np.diff(event_data[valid_peak_samples, i:i+2], axis=1).flatten()
                        
                        plt.plot(peak_timestamps, peak_values + i * offset_diff, 
                                'o', markersize=3, color=id_colors[fish_id], alpha=0.8, 
                                label='P1' if i == 0 else "")
                
                # Plot troughs (blue)
                if 'p2_idx' in ch_eods.columns:
                    trough_sample_indices = ch_eods['p2_idx'].values.astype(np.int64)
                    valid_troughs = ((trough_sample_indices >= 0) & 
                                    (trough_sample_indices < len(event_data)) & 
                                    (~np.isnan(trough_sample_indices)))
                    
                    if np.any(valid_troughs):
                        valid_trough_samples = trough_sample_indices[valid_troughs]
                        trough_timestamps = event_start_time + pd.to_timedelta(valid_trough_samples / sample_rate, unit='s')
                        
                        if is_single_ended:
                            trough_values = event_data[valid_trough_samples, i]
                        else:
                            trough_values = np.diff(event_data[valid_trough_samples, i:i+2], axis=1).flatten()
                        
                        plt.plot(trough_timestamps, trough_values + i * offset_diff, 
                                'o', markersize=3, color=id_colors[fish_id], alpha=0.8, 
                                label='P2' if i == 0 else "")
                
                # Plot pulse_location visualization for this channel
                if 'pulse_location' in ch_eods.columns and 'midpoint_idx' in ch_eods.columns:
                    midpoint_sample_indices = ch_eods['midpoint_idx'].values.astype(np.int64)
                    valid_midpoints = ((midpoint_sample_indices >= 0) &
                                    (midpoint_sample_indices < len(event_data)) & 
                                    (~np.isnan(midpoint_sample_indices)))
                    if np.any(valid_midpoints):
                        valid_midpoint_samples = midpoint_sample_indices[valid_midpoints]
                        midpoint_timestamps = event_start_time + pd.to_timedelta(valid_midpoint_samples / sample_rate, unit='s')
                        location_y = (ch_eods['pulse_location'].values[valid_midpoints] + location_lane_offset) * offset_diff
                    
                        plt.plot(midpoint_timestamps, location_y, 
                                '-', linewidth=0.5, color=id_colors[fish_id], alpha=0.8, 
                                label='Peak Loc' if i == 0 else "")
                        
                        plt.plot(midpoint_timestamps, location_y, 
                                'x', markersize=3, color=id_colors[fish_id], alpha=0.8, 
                                label='Peak Loc' if i == 0 else "")
                    
        # Clean up arrays immediately to save memory
        del channel_data, x_coords
        gc.collect()
    
    
    # Configure plot appearance
    # plt.ylim(bottom=None, top=(n_plot_channels - 0.5) * offset_diff)
    
    title_base = f'Event {event_id} - {plot_title_method} EOD Detections'
    if plot_step > 1:
        title_base += f' (downsampled {plot_step}x)'
    title_base += f'\nDuration: {event_duration:.1f}s - Colored boxes: merged channel events'
    plt.title(title_base)
    
    # plt.legend(loc='upper right')
    plt.xlabel('Time')
    plt.ylabel('Voltage (stacked by channel)')
    
    # Format x-axis for better timestamp readability
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
    plt.gca().xaxis.set_major_locator(mdates.SecondLocator(interval=max(1, int(event_duration/10))))
    plt.xticks(rotation=45)
    
    # Save plot
    plot_filename = f'{event_id}_detection.png'
    plot_path = Path(output_path) / plot_filename
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    plt.clf()
    plt.close('all')
    
    print(f"        Created plot: {plot_filename}")
    return str(plot_path)

############################### Wave-Type EOD Analysis Functions ######################################

def compute_wave_psd(data_channel, rate, freq_resolution=1.0):
    """
    Compute a power spectral density using thunderlab's psd(), suitable as input
    to detect_fundamental_and_harmonics().

    Parameters
    ----------
    data_channel : 1-D array
        Single-channel (or single differential pair) voltage trace.
    rate : float
        Sampling rate in Hz.
    freq_resolution : float
        Desired frequency resolution in Hz (see thunderlab.powerspectrum.psd).

    Returns
    -------
    psd_freqs : 1-D array
        Frequency bins in Hz.
    psd : 1-D array
        Linear (not decibel) power spectral density.
    """
    psd_freqs, psd = tl_powerspectrum.psd(data_channel, rate, freq_resolution=freq_resolution)
    return psd_freqs, psd


def _custom_harmonic_search(psd_freqs, psd, freq_min, freq_max, max_harmonics=10, harmonic_tol_hz=None, n_candidates=20):
    """
    Lenient fallback fundamental/harmonic search, used when
    thunderfish.harmonics.harmonic_groups() finds no group (e.g. its noise-floor
    thresholds, tuned for typical field recordings, reject an otherwise valid but
    unusually clean or unusually noisy signal). Picks the strongest candidate peak
    in [freq_min, freq_max] that has power at 2x, 3x, ... within a frequency
    tolerance, scoring candidates by (number of harmonics found) * (summed power).

    Parameters
    ----------
    psd_freqs, psd : 1-D arrays
        Frequency bins and linear power, as returned by compute_wave_psd().
    freq_min, freq_max : float
        Frequency range to search for a fundamental frequency.
    max_harmonics : int
        Maximum number of harmonics to check for (including the fundamental).
    harmonic_tol_hz : float or None
        Frequency tolerance for matching a harmonic peak. Defaults to
        max(2 * frequency resolution, 0.5% of freq_max).
    n_candidates : int
        Number of strongest candidate peaks in the band to test.

    Returns
    -------
    f0, harmonic_freqs, harmonic_powers, f0_power_db : same as detect_fundamental_and_harmonics(),
        or (None, None, None, None) if no candidate had at least one supporting harmonic.
    """
    band_mask = (psd_freqs >= freq_min) & (psd_freqs <= freq_max)
    if not np.any(band_mask):
        return None, None, None, None

    band_freqs = psd_freqs[band_mask]
    band_psd = psd[band_mask]

    freq_resolution = np.mean(np.diff(psd_freqs))
    if harmonic_tol_hz is None:
        harmonic_tol_hz = max(2 * freq_resolution, 0.005 * freq_max)

    candidate_order = np.argsort(band_psd)[::-1][:n_candidates]

    best_score = -np.inf
    best_result = None

    for candidate_idx in candidate_order:
        f0_candidate = band_freqs[candidate_idx]
        harmonic_freqs = [f0_candidate]
        harmonic_powers = [band_psd[candidate_idx]]

        for harmonic_number in range(2, max_harmonics + 1):
            target_freq = f0_candidate * harmonic_number
            if target_freq > psd_freqs[-1]:
                break
            nearby_mask = np.abs(psd_freqs - target_freq) <= harmonic_tol_hz
            if not np.any(nearby_mask):
                continue
            nearby_freqs = psd_freqs[nearby_mask]
            nearby_powers = psd[nearby_mask]
            local_idx = np.argmax(nearby_powers)
            harmonic_freqs.append(nearby_freqs[local_idx])
            harmonic_powers.append(nearby_powers[local_idx])

        n_harmonics_found = len(harmonic_freqs)
        total_power = sum(harmonic_powers)
        score = n_harmonics_found * total_power

        if n_harmonics_found >= 2 and score > best_score:
            best_score = score
            best_result = (f0_candidate, np.array(harmonic_freqs), np.array(harmonic_powers))

    if best_result is None:
        return None, None, None, None

    f0, harmonic_freqs, harmonic_powers = best_result
    f0_power_db = 10 * np.log10(np.sum(harmonic_powers) + 1e-20)

    return f0, harmonic_freqs, harmonic_powers, f0_power_db


def detect_fundamental_and_harmonics(psd_freqs, psd, freq_min, freq_max, mains_freq=50.0, max_harmonics=10):
    """
    Detect the strongest wave-type EOD fundamental frequency and its harmonics from a
    power spectrum. Tries thunderfish.harmonics.harmonic_groups() first (peaks
    belonging to the mains frequency and its harmonics are excluded automatically);
    falls back to a more lenient custom harmonic-support search
    (_custom_harmonic_search()) if harmonic_groups() finds nothing.

    Parameters
    ----------
    psd_freqs : 1-D array
        Frequency bins in Hz, as returned by compute_wave_psd().
    psd : 1-D array
        Linear power spectral density, as returned by compute_wave_psd().
    freq_min, freq_max : float
        Frequency range in Hz within which to search for a fundamental frequency.
    mains_freq : float
        Mains power frequency in Hz to exclude (50 or 60).
    max_harmonics : int
        Maximum number of harmonics to return for the detected group.

    Returns
    -------
    f0 : float or None
        Detected fundamental frequency in Hz. None if no fundamental was found.
    harmonic_freqs : 1-D array or None
        Frequencies of the fundamental and its harmonics in Hz.
    harmonic_powers : 1-D array or None
        Linear power of the fundamental and its harmonics.
    f0_power_db : float or None
        Summed power of the detected group, in decibel.
    """
    groups, fzero_harmonics, mains, all_freqs, good_freqs, low_threshold, high_threshold, center = tf_harmonics.harmonic_groups(
        psd_freqs, psd, min_freq=freq_min, max_freq=freq_max, mains_freq=mains_freq, max_harmonics=max_harmonics
    )

    if len(groups) == 0:
        return _custom_harmonic_search(psd_freqs, psd, freq_min, freq_max, max_harmonics=max_harmonics)

    fundamentals_and_power = tf_harmonics.fundamental_freqs_and_power(groups)
    best_group_idx = np.argmax(fundamentals_and_power[:, 1])

    f0 = fundamentals_and_power[best_group_idx, 0]
    f0_power_db = fundamentals_and_power[best_group_idx, 1]
    harmonic_group = groups[best_group_idx]
    harmonic_freqs = harmonic_group[:, 0]
    harmonic_powers = harmonic_group[:, 1]

    return f0, harmonic_freqs, harmonic_powers, f0_power_db


def apply_notch_filter(data, rate, notch_freq=50.0, n_harmonics=3, quality_factor=30.0):
    """
    Apply cascaded notch filters at notch_freq and its harmonics (e.g. 50, 100, 150 Hz)
    to remove mains contamination.

    Parameters
    ----------
    data : 1-D array
        Input signal.
    rate : float
        Sampling rate in Hz.
    notch_freq : float
        Base notch frequency in Hz (e.g. 50 or 60).
    n_harmonics : int
        Number of harmonics to notch out, including the fundamental (e.g. 3 removes
        notch_freq, 2*notch_freq, 3*notch_freq).
    quality_factor : float
        Quality factor of each notch (higher = narrower notch).

    Returns
    -------
    filtered_data : 1-D array
        Notch-filtered signal.
    """
    filtered_data = data.copy()
    nyquist = 0.5 * rate

    for harmonic_idx in range(1, n_harmonics + 1):
        freq_to_notch = notch_freq * harmonic_idx
        if freq_to_notch >= nyquist:
            break
        b, a = iirnotch(freq_to_notch, quality_factor, rate)
        filtered_data = filtfilt(b, a, filtered_data)

    return filtered_data


def compute_envelope_power(data, rate, f0, bandwidth_hz=10.0):
    """
    Compute the instantaneous power envelope of the signal in a narrow band around
    the detected fundamental frequency, using a bandpass filter followed by the
    Hilbert transform.

    Parameters
    ----------
    data : 1-D array
        Input signal (single channel or differential pair).
    rate : float
        Sampling rate in Hz.
    f0 : float
        Fundamental frequency in Hz to center the band around.
    bandwidth_hz : float
        Full bandwidth of the bandpass filter around f0, in Hz.

    Returns
    -------
    envelope_power : 1-D array
        Instantaneous power (squared envelope amplitude), same length as data.
    """
    lowcut = max(1.0, f0 - bandwidth_hz / 2.0)
    highcut = f0 + bandwidth_hz / 2.0

    band_data = bandpass_filter(data, rate, lowcut, highcut, order=4)
    analytic_signal = hilbert(band_data)
    envelope_power = np.abs(analytic_signal) ** 2

    return envelope_power


def find_active_wave_segments(envelope_power, rate, noise_floor_db_threshold=10.0, min_duration_s=0.5):
    """
    Find time segments where the envelope power around the fundamental frequency
    is within noise_floor_db_threshold dB of the recording's peak envelope power,
    i.e. where the fish is discharging near its strongest observed amplitude.

    The peak is taken as the 95th percentile (rather than the max) to be robust to
    single-sample spikes. This makes segment detection work equally well for
    continuously-present wave-type EODs (everything ends up close to the peak, so
    the whole recording is one active segment) and intermittent ones (only the
    strong stretches qualify).

    Parameters
    ----------
    envelope_power : 1-D array
        Instantaneous power, as returned by compute_envelope_power().
    rate : float
        Sampling rate in Hz.
    noise_floor_db_threshold : float
        Number of decibels the envelope power is allowed to drop below the peak
        and still be considered active.
    min_duration_s : float
        Minimum duration of an active segment, in seconds. Shorter segments are
        discarded.

    Returns
    -------
    active_segments : list of (int, int)
        List of (start_idx, end_idx) sample index pairs marking active segments.
    peak_power : float
        Reference peak power (linear, 95th percentile), for reference/plotting.
    """
    peak_power = max(np.percentile(envelope_power, 95), 1e-20)
    threshold_power = peak_power / (10 ** (noise_floor_db_threshold / 10.0))

    above_threshold = envelope_power >= threshold_power
    min_duration_samples = int(min_duration_s * rate)

    # Run starts/ends from the transitions of the padded boolean array
    transitions = np.diff(np.concatenate(([False], above_threshold, [False])).astype(np.int8))
    seg_starts = np.where(transitions == 1)[0]
    seg_ends = np.where(transitions == -1)[0]
    long_enough = (seg_ends - seg_starts) >= min_duration_samples
    active_segments = list(zip(seg_starts[long_enough].tolist(), seg_ends[long_enough].tolist()))

    return active_segments, peak_power


def extract_period_aligned_snippets(data_channel, rate, f0, active_segments, target_length=100):
    """
    Extract single-period snippets from active wave-type segments, aligned to
    rising (negative-to-positive) zero-crossings. The period between each pair of
    consecutive zero-crossings is tracked per cycle, so slow drift in EOD frequency
    is accounted for rather than assuming one fixed global period. Zero-crossings
    are located on a fundamental-only bandpass-filtered copy of the signal (to avoid
    jitter from harmonic-induced spurious crossings), but the extracted snippets
    keep the original, harmonic-rich waveform shape.

    Parameters
    ----------
    data_channel : 1-D array
        Full-length single channel / differential pair signal.
    rate : float
        Sampling rate in Hz.
    f0 : float
        Fundamental frequency in Hz, used only to sanity-check cycle durations
        (cycles far from the expected period are discarded).
    active_segments : list of (int, int)
        Sample index pairs marking active wave segments, as returned by
        find_active_wave_segments().
    target_length : int
        Number of samples each variable-length raw snippet is resampled to, so all
        snippets can be stacked into a single 2-D array.

    Returns
    -------
    resampled_snippets : 2-D array, shape (n_snippets, target_length)
        Snippets resampled to a common length via linear interpolation.
    raw_snippets : list of 1-D arrays
        Original, variable-length raw snippets (one period each).
    cycle_periods_s : 1-D array
        Duration of each extracted cycle, in seconds.
    """
    expected_period_s = 1.0 / f0
    min_period_s = expected_period_s * 0.5
    max_period_s = expected_period_s * 1.5

    raw_snippets = []
    cycle_periods_s = []

    for seg_start, seg_end in active_segments:
        segment_data = data_channel[seg_start:seg_end]

        # zero-crossings are located on a narrowband (fundamental-only) copy of the
        # segment, since strong harmonics in the raw signal otherwise cause spurious
        # extra zero-crossings and jitter in the crossing sample, which shows up as
        # snippets shifted along the x-axis when overlaid. The raw (harmonic-rich)
        # waveform shape is still extracted, just using these more reliable indices.
        phase_reference = bandpass_filter(segment_data, rate, max(1.0, f0 * 0.7), f0 * 1.3, order=4)
        sign_changes = np.where(np.diff(np.sign(phase_reference)) > 0)[0]
        if len(sign_changes) < 2:
            continue

        for crossing_idx in range(len(sign_changes) - 1):
            cycle_start = sign_changes[crossing_idx]
            cycle_end = sign_changes[crossing_idx + 1]
            cycle_duration_s = (cycle_end - cycle_start) / rate

            if cycle_duration_s < min_period_s or cycle_duration_s > max_period_s:
                continue

            raw_snippets.append(segment_data[cycle_start:cycle_end].copy())
            cycle_periods_s.append(cycle_duration_s)

    if len(raw_snippets) == 0:
        return np.empty((0, target_length)), [], np.array([])

    resampled_snippets = np.empty((len(raw_snippets), target_length))
    for snippet_idx, snippet in enumerate(raw_snippets):
        original_x = np.linspace(0, 1, len(snippet))
        target_x = np.linspace(0, 1, target_length)
        interpolator = interp1d(original_x, snippet, kind='linear')
        resampled_snippets[snippet_idx] = interpolator(target_x)

    return resampled_snippets, raw_snippets, np.array(cycle_periods_s)


def align_wave_polarity(snippets):
    """
    Correct polarity flips between period snippets (e.g. caused by a fish rotating
    relative to the electrodes, which can invert the recorded dipole field sign),
    using an incrementally updated running-template cross-correlation, analogous to
    template alignment in spike sorting.

    Parameters
    ----------
    snippets : 2-D array, shape (n_snippets, n_samples)
        Fixed-length, resampled period snippets (e.g. from
        extract_period_aligned_snippets()).

    Returns
    -------
    aligned_snippets : 2-D array, shape (n_snippets, n_samples)
        Snippets with polarity corrected to match a common running template.
    flipped_mask : 1-D bool array, shape (n_snippets,)
        True where the snippet's sign was flipped.
    running_template : 1-D array
        Final running mean template used for alignment.
    """
    n_snippets = snippets.shape[0]
    aligned_snippets = np.empty_like(snippets)
    flipped_mask = np.zeros(n_snippets, dtype=bool)

    running_template = snippets[0].copy()
    aligned_snippets[0] = snippets[0]

    for snippet_idx in range(1, n_snippets):
        snippet = snippets[snippet_idx]
        correlation = np.dot(running_template, snippet)

        if correlation < 0:
            snippet = -snippet
            flipped_mask[snippet_idx] = True

        aligned_snippets[snippet_idx] = snippet
        running_template = (running_template * snippet_idx + snippet) / (snippet_idx + 1)

    return aligned_snippets, flipped_mask, running_template


def normalize_wave_snippets(snippets):
    """
    Peak-to-peak normalize each period snippet to the range [-0.5, 0.5], centered
    on its own midpoint amplitude.

    Parameters
    ----------
    snippets : 2-D array, shape (n_snippets, n_samples)
        Period snippets (e.g. polarity-aligned output of align_wave_polarity()).

    Returns
    -------
    normalized_snippets : 2-D array, shape (n_snippets, n_samples)
        Peak-to-peak normalized snippets.
    """
    peak_to_peak = np.max(snippets, axis=1) - np.min(snippets, axis=1)
    peak_to_peak[peak_to_peak == 0] = 1.0
    midpoint = (np.max(snippets, axis=1) + np.min(snippets, axis=1)) / 2.0

    normalized_snippets = (snippets - midpoint[:, np.newaxis]) / peak_to_peak[:, np.newaxis]

    return normalized_snippets