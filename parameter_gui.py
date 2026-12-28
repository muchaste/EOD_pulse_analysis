"""
Parameter Configuration GUI for EOD Pulse Analysis

This module provides a comprehensive GUI for configuring analysis parameters,
file paths, and machine learning settings for EOD pulse extraction scripts.
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import configparser
import json
import os

# Field-extraction parameter presets per pulse_mode. The monophasic (eel) values use the
# envelope detection route; they were tuned on Suriname 2024 events (see
# Suriname_2024_eodlogger/05_1_Validate_envelope_route.py) and may need retuning elsewhere.
# extraction_window 'variable' only selects the concatenated npz + json waveform output; the
# envelope route itself always uses extraction_window_length_us.
FIELD_BIPHASIC_PRESET = {
    'thresh': 0.02,
    'bandpass_low_cutoff': 100,
    'bandpass_high_cutoff': 15000,
    'min_rel_slope_diff': 0.25,
    'min_width_us': 30,
    'max_width_us': 1000,
    'width_fac_detection': 7.0,
    'min_distance_us': 2000,
    'duplicate_samples': 5,
    'interp_factor': 3,
    'amplitude_ratio_min': 0.2,
    'amplitude_ratio_max': 4.0,
    'peak_fft_freq_min': 100,
    'peak_fft_freq_max': 15000,
    'min_fwhm_us': 15,
    'max_fwhm_us': 550,
    'extraction_window_length_us': 4000,
    'extraction_window_factor': 10.0,
    'search_window': 10,
    'extraction_window': 'fixed',
    'extraction_method': 'differential',
    'detection_method': 'per_channel',
    'location_method': 'auto',
    'ignore_channel': False,
    'envelope_peak_window_us': 1000,
    'envelope_shadow_us': 5000,
    'envelope_shadow_fraction': 0.4,
    'envelope_highpass_hz': 8.0,
    'envelope_biphasic_merge_us': 2000,
    'min_amplitude': 0.04,
    'min_amplitude_run': 5,
    'max_ipi_seconds': 5.0,
    'min_eods_premerge': 5,
    'max_merge_gap_seconds': 0.5,
    'min_eods_postmerge': 30,
    'margin': 1.0,
}

FIELD_MONOPHASIC_PRESET = {
    'thresh': 0.001,
    'bandpass_low_cutoff': 20,
    'bandpass_high_cutoff': 500,
    'min_rel_slope_diff': 0.25,
    'min_width_us': 300,
    'max_width_us': 2000,
    'width_fac_detection': 7.0,
    'min_distance_us': 2000,
    'duplicate_samples': 5,
    'interp_factor': 3,
    'amplitude_ratio_min': 1.0,
    'amplitude_ratio_max': 50.0,
    'peak_fft_freq_min': 40,
    'peak_fft_freq_max': 3000,
    'extraction_window_length_us': 8000,
    'extraction_window_factor': 10.0,
    'search_window': 200,
    'extraction_window': 'variable',
    'extraction_method': 'single_channel',
    'detection_method': 'envelope',
    'location_method': 'auto',
    'ignore_channel': True,
    'envelope_peak_window_us': 1000,
    'envelope_shadow_us': 5000,
    'envelope_shadow_fraction': 0.4,
    'envelope_highpass_hz': 8.0,
    'envelope_biphasic_merge_us': 2000,
    'min_amplitude': 0.001,
    'min_amplitude_run': 1,
    'max_ipi_seconds': 20.0,
    'min_eods_premerge': 5,
    'max_merge_gap_seconds': 20.0,
    'min_eods_postmerge': 30,
    'margin': 1.0,
}

# Control-recording presets per pulse_mode (single-channel recordings, generic per-channel route).
# The monophasic values are first-pass estimates taken from the field presets; the fixed window
# must be well beyond the pulse (median baseline correction).
CONTROL_BIPHASIC_PRESET = {
    'thresh': 0.1,
    'min_width_us': 30,
    'max_width_us': 1000,
    'interp_factor': 1,
    'amplitude_ratio_min': 0.2,
    'amplitude_ratio_max': 4.0,
    'peak_fft_freq_min': 50,
    'peak_fft_freq_max': 10000,
    'min_fwhm_us': 15,
    'max_fwhm_us': 550,
    'extraction_window_length_us': 4000,
    'search_window': 10,
    'extraction_window': 'fixed',
}

CONTROL_MONOPHASIC_PRESET = {
    'thresh': 0.001,
    'min_width_us': 300,
    'max_width_us': 2000,
    'interp_factor': 3,
    'amplitude_ratio_min': 1.0,
    'amplitude_ratio_max': 50.0,
    'peak_fft_freq_min': 40,
    'peak_fft_freq_max': 3000,
    'extraction_window_length_us': 8000,
    'search_window': 200,
    'extraction_window': 'fixed',
}


# Mirrors pulse_functions._VALID_LOCATION_METHODS - duplicated here (rather than imported)
# to keep this GUI module free of pulse_functions' heavy third-party dependencies. Keep in
# sync if the valid combinations in pulse_functions.py change.
VALID_LOCATION_METHODS = {
    'differential':   ['auto', 'flip_weighted', 'gaussian', 'dipole'],
    'single_channel': ['auto', 'gaussian', 'dipole'],
    'pca':            ['auto', 'pca_spatial', 'gaussian', 'dipole'],
}

# detection_method: 'per_channel' (thunderfish / detect_monophasic_pulses on each channel or pair)
# or 'envelope' (one pass on the channel-wide envelope, P1-only; monophasic pulses - on biphasic
# pulses each phase registers as its own fast double pulse, a separate project). The envelope
# route supports single_channel and pca extraction (P1-only variants).
# TODO: after a successful test, drop the per_channel monophasic route (detect_monophasic_pulses).
VALID_EXTRACTION_FOR_DETECTION = {
    'per_channel': ['differential', 'single_channel', 'pca'],
    'envelope':    ['single_channel', 'pca'],
}


class ParameterConfigGUI:
    """
    Comprehensive GUI for configuring all analysis parameters, paths, and ML settings.
    """
    
    def __init__(self, parent, default_mode='biphasic'):
        self.parent = parent
        self.parent.title("EOD Pulse Extraction - Parameter Configuration")
        self.default_mode = default_mode
        
        # Create main frame with scrollbar
        main_frame = ttk.Frame(parent, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights for resizing
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        
        # Create canvas and scrollbar (wider for landscape layout)
        canvas = tk.Canvas(main_frame, height=1000, width=700)
        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        main_frame.rowconfigure(0, weight=1)
        
        # Store parameter widgets
        self.param_vars = {}
        self.path_vars = {}
        self.ml_vars = {}
        
        current_row = 0
        
        # ===== CONFIG FILE MANAGEMENT =====
        config_frame = ttk.LabelFrame(scrollable_frame, text="Configuration File", padding="10")
        config_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1
        
        ttk.Button(config_frame, text="Load Config", command=self.load_config).grid(row=0, column=0, padx=5)
        ttk.Button(config_frame, text="Save Config", command=self.save_config).grid(row=0, column=1, padx=5)
        
        # ===== PATH SETTINGS =====
        path_frame = ttk.LabelFrame(scrollable_frame, text="File and Folder Paths", padding="10")
        path_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1
        
        # Input path
        ttk.Label(path_frame, text="Input Folder (WAV files):").grid(row=0, column=0, sticky=tk.W)
        self.path_vars['input_path'] = tk.StringVar()
        ttk.Entry(path_frame, textvariable=self.path_vars['input_path'], width=60).grid(row=0, column=1, padx=5)
        ttk.Button(path_frame, text="Browse", 
                  command=lambda: self.browse_folder('input_path')).grid(row=0, column=2)
        
        # Calibration file
        ttk.Label(path_frame, text="Calibration File:").grid(row=1, column=0, sticky=tk.W)
        self.path_vars['cal_file'] = tk.StringVar()
        ttk.Entry(path_frame, textvariable=self.path_vars['cal_file'], width=60).grid(row=1, column=1, padx=5)
        ttk.Button(path_frame, text="Browse", 
                  command=lambda: self.browse_file('cal_file', 
                  [("CSV files", "*.csv"), ("All files", "*.*")])).grid(row=1, column=2)
        
        # Output path
        ttk.Label(path_frame, text="Output Folder:").grid(row=2, column=0, sticky=tk.W)
        self.path_vars['output_path'] = tk.StringVar()
        ttk.Entry(path_frame, textvariable=self.path_vars['output_path'], width=60).grid(row=2, column=1, padx=5)
        ttk.Button(path_frame, text="Browse", 
                  command=lambda: self.browse_folder('output_path')).grid(row=2, column=2)
        
        # Source parameter (special case - dropdown)
        ttk.Label(path_frame, text="Data Source:").grid(row=3, column=0, sticky=tk.W, pady=2)
        self.param_vars['source'] = tk.StringVar(value='multich_linear')
        source_combo = ttk.Combobox(path_frame, textvariable=self.param_vars['source'], 
                                    values=['multich_linear', '1ch_diff'], state='readonly', width=15)
        source_combo.grid(row=3, column=1, sticky=tk.W, padx=5)

        # ===== ML FILTERING SETTINGS =====
        ml_frame = ttk.LabelFrame(scrollable_frame, text="Machine Learning Filtering", padding="10")
        ml_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1
        
        self.ml_vars['use_ml_filtering'] = tk.BooleanVar(value=False)
        ttk.Checkbutton(ml_frame, text="Use ML-based Fish vs Noise Classification", 
                       variable=self.ml_vars['use_ml_filtering'],
                       command=self.toggle_ml_fields).grid(row=0, column=0, columnspan=3, sticky=tk.W)
        
        ttk.Label(ml_frame, text="Classifier File:").grid(row=1, column=0, sticky=tk.W)
        self.ml_vars['classifier_path'] = tk.StringVar()
        self.ml_classifier_entry = ttk.Entry(ml_frame, textvariable=self.ml_vars['classifier_path'], 
                                             width=60, state='disabled')
        self.ml_classifier_entry.grid(row=1, column=1, padx=5)
        self.ml_classifier_btn = ttk.Button(ml_frame, text="Browse", state='disabled',
                                           command=lambda: self.browse_file('classifier_path',
                                           [("Pickle files", "*.pkl"), ("All files", "*.*")], ml=True))
        self.ml_classifier_btn.grid(row=1, column=2)
        
        ttk.Label(ml_frame, text="Fish Probability Threshold (0.1-0.9):").grid(row=2, column=0, sticky=tk.W)
        self.ml_vars['fish_probability_threshold'] = tk.DoubleVar(value=0.5)
        self.ml_threshold_entry = ttk.Entry(ml_frame, textvariable=self.ml_vars['fish_probability_threshold'], 
                                            width=10, state='disabled')
        self.ml_threshold_entry.grid(row=2, column=1, sticky=tk.W, padx=5)
        
        # ===== PULSE EXTRACTION PARAMETERS (Detection + Filtering + Options) =====
        pulse_frame = ttk.LabelFrame(scrollable_frame, text="Pulse Extraction", padding="10")
        pulse_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1
        
        # Left column 
        # Bandpass Filter Option
        self.param_vars['enable_bandpass_filter'] = tk.BooleanVar(value=False)
        self.bandpass_check = ttk.Checkbutton(pulse_frame, text="Bandpass Filter (Detection Only)",
                                              variable=self.param_vars['enable_bandpass_filter'])
        self.bandpass_check.grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=2)
        
        detection_params = [
            ('thresh', 'Detection Threshold:', 0.02, float),
            ('bandpass_low_cutoff', 'BP Low Cutoff (Hz):', 100, float),
            ('bandpass_high_cutoff', 'BP High Cutoff (Hz):', 15000, float),
            ('min_rel_slope_diff', 'Min Relative Slope Difference:', 0.25, float),
            ('min_width_us', 'Min Pulse Width (μs):', 30, float),
            ('max_width_us', 'Max Pulse Width (μs):', 1000, float),
            ('width_fac_detection', 'Width Factor for Detection:', 7.0, float),
            ('min_distance_us', 'Min Pulse Distance (μs, monophasic only):', 2000, float),
            ('duplicate_samples', 'Duplicate Removal Samples:', 5, int),
            ('envelope_peak_window_us', 'Envelope: Peak Window (μs):', 1000, float),
            ('envelope_shadow_us', 'Envelope: Shadow Window (μs):', 5000, float),
            ('envelope_shadow_fraction', 'Envelope: Shadow Fraction:', 0.4, float),
            ('envelope_highpass_hz', 'Envelope: High-pass (Hz):', 8.0, float),
            ('envelope_biphasic_merge_us', 'Envelope: Biphasic Merge (μs, 0=off):', 2000, float)
        ]
        
        self.pulse_entries = {}
        for i, (key, label, default, dtype) in enumerate(detection_params):
            ttk.Label(pulse_frame, text=label).grid(row=i+1, column=0, sticky=tk.W, pady=2)
            if dtype == float:
                self.param_vars[key] = tk.DoubleVar(value=default)
            else:
                self.param_vars[key] = tk.IntVar(value=default)
            entry = ttk.Entry(pulse_frame, textvariable=self.param_vars[key], width=12)
            entry.grid(row=i+1, column=1, sticky=tk.W, padx=5)
            self.pulse_entries[key] = entry
        
        # Add vertical separator
        ttk.Separator(pulse_frame, orient='vertical').grid(row=0, column=2, rowspan=17, sticky='ns', padx=10)
        
        # Right column
        
        filter_params = [
            ('interp_factor', 'Interpolation Factor:', 3, int),
            ('amplitude_ratio_min', 'Min Amplitude Ratio:', 0.2, float),
            ('amplitude_ratio_max', 'Max Amplitude Ratio:', 4.0, float),
            ('peak_fft_freq_min', 'Min FFT Peak Frequency (Hz):', 100, float),
            ('peak_fft_freq_max', 'Max FFT Peak Frequency (Hz):', 15000, float),
            ('min_fwhm_us', 'Min Largest-Phase FWHM (μs, bi-/triphasic):', 15, float),
            ('max_fwhm_us', 'Max Largest-Phase FWHM (μs, bi-/triphasic):', 550, float),
            ('extraction_window_length_us', 'Waveform Window Length (μs):', 4000, float),
            ('extraction_window_factor', 'Waveform Window Factor:', 10.0, float),
            ('search_window', 'Search Window (samples):', 10, int)
        ]
        
        for i, (key, label, default, dtype) in enumerate(filter_params):
            ttk.Label(pulse_frame, text=label).grid(row=i, column=3, sticky=tk.W, pady=2)
            if dtype == float:
                self.param_vars[key] = tk.DoubleVar(value=default)
            else:
                self.param_vars[key] = tk.IntVar(value=default)
            entry = ttk.Entry(pulse_frame, textvariable=self.param_vars[key], width=12)
            entry.grid(row=i, column=4, sticky=tk.W, padx=5)
            self.pulse_entries[key] = entry

        # Extraction method dropdown (replaces the old waveform_extraction + return_diff pair) -
        # determines which channel(s) the waveform is built from: differential flip-pair,
        # single largest-amplitude channel, or PCA projection across all channels.
        next_row = len(filter_params)
        ttk.Label(pulse_frame, text="Extraction Method:").grid(row=next_row, column=3, sticky=tk.W, pady=2)
        self.param_vars['extraction_method'] = tk.StringVar(value='differential')
        self.extraction_combo = ttk.Combobox(pulse_frame, textvariable=self.param_vars['extraction_method'],
                                             values=VALID_EXTRACTION_FOR_DETECTION['per_channel'],
                                             state='readonly', width=12)
        self.extraction_combo.grid(row=next_row, column=4, sticky=tk.W, padx=5)
        self.extraction_combo.bind('<<ComboboxSelected>>', self.update_location_method_options)

        # Location method dropdown - valid options depend on extraction_method (see
        # VALID_LOCATION_METHODS and pulse_functions._VALID_LOCATION_METHODS)
        ttk.Label(pulse_frame, text="Location Method:").grid(row=next_row+1, column=3, sticky=tk.W, pady=2)
        self.param_vars['location_method'] = tk.StringVar(value='auto')
        self.location_method_combo = ttk.Combobox(pulse_frame, textvariable=self.param_vars['location_method'],
                                                  values=VALID_LOCATION_METHODS['differential'], state='readonly', width=12)
        self.location_method_combo.grid(row=next_row+1, column=4, sticky=tk.W, padx=5)

        ttk.Label(pulse_frame, text="Symmetry Threshold:").grid(row=next_row+2, column=3, sticky=tk.W, pady=2)
        self.param_vars['symmetry_threshold'] = tk.DoubleVar(value=0.3)
        ttk.Entry(pulse_frame, textvariable=self.param_vars['symmetry_threshold'], width=8).grid(
            row=next_row+2, column=4, sticky=tk.W, padx=5)
        
        # Extraction window mode dropdown
        ttk.Label(pulse_frame, text="Extraction window:").grid(row=next_row+3, column=3, sticky=tk.W, pady=2)
        self.param_vars['extraction_window'] = tk.StringVar(value='fixed')
        length_combo = ttk.Combobox(pulse_frame, textvariable=self.param_vars['extraction_window'], 
                                    values=['fixed', 'variable'], state='readonly', width=12)
        length_combo.grid(row=next_row+3, column=4, sticky=tk.W, padx=5)
        
        # Pulse Mode preset selector (species-specific defaults)
        ttk.Label(pulse_frame, text="Pulse Mode:", font=('TkDefaultFont', 9, 'bold')).grid(
            row=next_row+4, column=3, sticky=tk.W, pady=2)
        self.param_vars['pulse_mode'] = tk.StringVar(value=self.default_mode)
        pulse_mode_combo = ttk.Combobox(pulse_frame, textvariable=self.param_vars['pulse_mode'],
                                        values=['biphasic', 'monophasic'], state='readonly', width=12)
        pulse_mode_combo.grid(row=next_row+4, column=4, sticky=tk.W, padx=5)
        pulse_mode_combo.bind('<<ComboboxSelected>>', self.apply_pulse_mode_preset)

        # Detection method (see VALID_EXTRACTION_FOR_DETECTION); selecting 'envelope' restricts
        # the extraction methods to those it supports
        ttk.Label(pulse_frame, text="Detection Method:").grid(row=next_row+5, column=3, sticky=tk.W, pady=2)
        self.param_vars['detection_method'] = tk.StringVar(value='per_channel')
        detection_combo = ttk.Combobox(pulse_frame, textvariable=self.param_vars['detection_method'],
                                       values=list(VALID_EXTRACTION_FOR_DETECTION), state='readonly', width=12)
        detection_combo.grid(row=next_row+5, column=4, sticky=tk.W, padx=5)
        detection_combo.bind('<<ComboboxSelected>>', self.update_extraction_method_options)

        # Case A/B search for a missed first phase (P1) / trailing phase (P3) in extract_pulse_snippets
        # (bounded search; on by default, needed for triphasic species, bug 17/18)
        self.param_vars['triphasic_search'] = tk.BooleanVar(value=True)
        ttk.Checkbutton(pulse_frame, text="Triphasic P1/P3 search",
                        variable=self.param_vars['triphasic_search']).grid(
            row=next_row+6, column=3, columnspan=2, sticky=tk.W, pady=2)
        if self.default_mode == 'monophasic':
            self.apply_pulse_mode_preset()
        self.update_detection_field_states()
        
        # ===== EVENT CREATION PARAMETERS =====
        event_frame = ttk.LabelFrame(scrollable_frame, text="Event Creation Parameters", padding="10")
        event_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1
        
        # Create Events checkbox at the top
        self.param_vars['create_events'] = tk.BooleanVar(value=True)
        self.create_events_checkbox = ttk.Checkbutton(
            event_frame, text="Create Events from EODs", 
            variable=self.param_vars['create_events'],
            command=self.toggle_event_fields)
        self.create_events_checkbox.grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 10))
        
        # Left column - Numeric parameters
        event_params = [
            ('min_amplitude', 'Event Amplitude Level (of the run):', 0.04, float),
            ('min_amplitude_run', 'Min Consecutive Pulses at/above Level (1 = max rule):', 5, int),
            ('max_ipi_seconds', 'Max Inter-Pulse Interval (s):', 5.0, float),
            ('min_eods_premerge', 'Min EODs Pre-Merge:', 5, int),
            ('max_merge_gap_seconds', 'Max Merge Gap (s):', 0.5, float),
            ('min_eods_postmerge', 'Min EODs Post-Merge:', 30, int),
            ('margin', 'Event Time Margin (s):', 1.0, float),
            ('split_duration', 'Max Part Duration (s, 0=off):', 0.0, float),
        ]
        
        self.event_param_widgets = []  # Store widgets for enable/disable
        
        for i, (key, label, default, dtype) in enumerate(event_params):
            lbl = ttk.Label(event_frame, text=label)
            lbl.grid(row=i+1, column=0, sticky=tk.W, pady=2)
            if dtype == float:
                self.param_vars[key] = tk.DoubleVar(value=default)
            else:
                self.param_vars[key] = tk.IntVar(value=default)
            entry = ttk.Entry(event_frame, textvariable=self.param_vars[key], width=12)
            entry.grid(row=i+1, column=1, sticky=tk.W, padx=5)
            self.event_param_widgets.extend([lbl, entry])
        
        # Add vertical separator
        ttk.Separator(event_frame, orient='vertical').grid(row=0, column=2, rowspan=9, sticky='ns', padx=10)
        
        # Right column - Boolean options
        ttk.Label(event_frame, text="Event Processing Options", font=('TkDefaultFont', 9, 'bold')).grid(
            row=0, column=3, columnspan=2, sticky=tk.W, pady=(0, 10))
        
        event_boolean_params = [
            ('merge_events', 'Merge Channel Events', True),
            ('pre_merge_filtering', 'Filter Before Merging', True),
            ('post_merge_filtering', 'Filter After Merging', True),
            ('ignore_channel', 'Ignore Channel (time-only clustering)', False),
        ]
        
        for i, (key, label, default) in enumerate(event_boolean_params):
            self.param_vars[key] = tk.BooleanVar(value=default)
            cb = ttk.Checkbutton(event_frame, text=label, variable=self.param_vars[key])
            cb.grid(row=i+1, column=3, columnspan=2, sticky=tk.W, pady=2)
            self.event_param_widgets.append(cb)
        
        # ===== PROCESSING OPTIONS =====
        options_frame = ttk.LabelFrame(scrollable_frame, text="Processing Options", padding="10")
        options_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1
        
        boolean_params = [
            ('save_filtered_out', 'Save Filtered-Out Pulses', False),
            ('create_plots', 'Create Diagnostic Plots', True),
        ]
        
        for i, (key, label, default) in enumerate(boolean_params):
            self.param_vars[key] = tk.BooleanVar(value=default)
            ttk.Checkbutton(options_frame, text=label, variable=self.param_vars[key]).grid(
                row=i, column=0, sticky=tk.W, pady=2)
        
        # # Filtering method
        # ttk.Label(options_frame, text="Filtering Method:").grid(row=len(boolean_params)+1, column=0, sticky=tk.W, pady=2)
        # self.param_vars['filtering_method'] = tk.StringVar(value='basic')
        # filter_combo = ttk.Combobox(options_frame, textvariable=self.param_vars['filtering_method'], 
        #                             values=['basic', 'ml_enhanced'], state='readonly', width=15)
        # filter_combo.grid(row=len(boolean_params)+1, column=1, sticky=tk.W, padx=5)
        
        # ===== ACTION BUTTONS =====
        button_frame = ttk.Frame(scrollable_frame, padding="10")
        button_frame.grid(row=current_row, column=0, columnspan=3, pady=10)
        current_row += 1
        
        ttk.Button(button_frame, text="Start Processing", command=self.on_ok, 
                  style='Accent.TButton').grid(row=0, column=0, padx=5)
        ttk.Button(button_frame, text="Cancel", command=self.on_cancel).grid(row=0, column=1, padx=5)
        
        # Result flag
        self.result = None
        
        # Initialize event fields state
        self.toggle_event_fields()
        
    def toggle_ml_fields(self):
        """Enable/disable ML-related fields based on checkbox state."""
        if self.ml_vars['use_ml_filtering'].get():
            self.ml_classifier_entry.config(state='normal')
            self.ml_classifier_btn.config(state='normal')
            self.ml_threshold_entry.config(state='normal')
        else:
            self.ml_classifier_entry.config(state='disabled')
            self.ml_classifier_btn.config(state='disabled')
            self.ml_threshold_entry.config(state='disabled')
    
    def toggle_event_fields(self):
        """Enable/disable event-related fields based on create_events checkbox state."""
        state = 'normal' if self.param_vars['create_events'].get() else 'disabled'
        for widget in self.event_param_widgets:
            widget.config(state=state)
    
    def apply_pulse_mode_preset(self, event=None):
        """Apply the detection/filtering preset for the currently selected pulse mode."""
        mode = self.param_vars['pulse_mode'].get()
        preset = FIELD_BIPHASIC_PRESET if mode == 'biphasic' else FIELD_MONOPHASIC_PRESET
        for key, value in preset.items():
            if key in self.param_vars:
                self.param_vars[key].set(value)
        self.update_extraction_method_options()

    def update_extraction_method_options(self, event=None):
        """Restrict extraction_method choices to those supported by the selected detection_method."""
        valid_options = VALID_EXTRACTION_FOR_DETECTION[self.param_vars['detection_method'].get()]
        self.extraction_combo.config(values=valid_options)
        if self.param_vars['extraction_method'].get() not in valid_options:
            self.param_vars['extraction_method'].set(valid_options[0])
        self.update_location_method_options()
        self.update_detection_field_states()

    def update_detection_field_states(self):
        """Envelope detection uses its own high-pass and ignores the band-pass; per-channel detection ignores the envelope_* fields.
        The amplitude ratio limits and the FWHM limits of the largest phase are not applied for monophasic pulses / envelope
        detection (the ratio is meaningless there; the width limits act on the FWHM of P1)."""
        envelope = self.param_vars['detection_method'].get() == 'envelope'
        if envelope:
            self.param_vars['enable_bandpass_filter'].set(False)
        self.bandpass_check.config(state='disabled' if envelope else 'normal')
        ratio_unused = envelope or self.param_vars['pulse_mode'].get() == 'monophasic'
        for key in ('amplitude_ratio_min', 'amplitude_ratio_max', 'min_fwhm_us', 'max_fwhm_us'):
            self.pulse_entries[key].config(state='disabled' if ratio_unused else 'normal')
        for key, entry in self.pulse_entries.items():
            if key.startswith('bandpass_'):
                entry.config(state='disabled' if envelope else 'normal')
            elif key.startswith('envelope_'):
                entry.config(state='normal' if envelope else 'disabled')

    def update_location_method_options(self, event=None):
        """Restrict location_method choices to those valid for the selected extraction_method.
        TODO (future step): extend this pattern to also enable/disable the fixed-length
        (extraction_window_length_us) vs variable-length (extraction_window_factor) fields
        based on the extraction_window ('fixed'/'variable') selection, so only the input(s)
        actually used by the current extraction_method + location_method + extraction_window
        combination are active - mirrors toggle_event_fields()'s enable/disable pattern.
        """
        extraction_method = self.param_vars['extraction_method'].get()
        valid_options = VALID_LOCATION_METHODS.get(extraction_method, ['auto'])
        self.location_method_combo.config(values=valid_options)
        if self.param_vars['location_method'].get() not in valid_options:
            self.param_vars['location_method'].set('auto')
    
    def browse_folder(self, var_name):
        """Open folder selection dialog."""
        folder = filedialog.askdirectory(title=f"Select {var_name.replace('_', ' ').title()}")
        if folder:
            self.path_vars[var_name].set(folder)
    
    def browse_file(self, var_name, filetypes, ml=False):
        """Open file selection dialog."""
        initialdir = None
        if ml and self.path_vars.get('output_path'):
            initialdir = self.path_vars['output_path'].get()
        
        filename = filedialog.askopenfilename(
            title=f"Select {var_name.replace('_', ' ').title()}",
            filetypes=filetypes,
            initialdir=initialdir
        )
        if filename:
            if ml:
                self.ml_vars[var_name].set(filename)
            else:
                self.path_vars[var_name].set(filename)
    
    def save_config(self):
        """Save current configuration to a .cfg file."""
        filename = filedialog.asksaveasfilename(
            title="Save Configuration",
            defaultextension=".cfg",
            filetypes=[("Config files", "*.cfg"), ("All files", "*.*")]
        )
        
        if not filename:
            return
        
        config = configparser.ConfigParser()
        
        # Paths section
        config['Paths'] = {k: v.get() for k, v in self.path_vars.items()}
        
        # ML section
        config['MachineLearning'] = {
            'use_ml_filtering': str(self.ml_vars['use_ml_filtering'].get()),
            'classifier_path': self.ml_vars['classifier_path'].get(),
            'fish_probability_threshold': str(self.ml_vars['fish_probability_threshold'].get())
        }
        
        # Parameters section
        config['Parameters'] = {}
        for key, var in self.param_vars.items():
            if isinstance(var, tk.BooleanVar):
                config['Parameters'][key] = str(var.get())
            else:
                config['Parameters'][key] = str(var.get())
        
        try:
            with open(filename, 'w') as configfile:
                config.write(configfile)
            messagebox.showinfo("Success", f"Configuration saved to:\n{filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save configuration:\n{e}")
    
    def load_config(self):
        """Load configuration from a .cfg file."""
        filename = filedialog.askopenfilename(
            title="Load Configuration",
            filetypes=[("Config files", "*.cfg"), ("All files", "*.*")]
        )
        
        if not filename:
            return
        
        config = configparser.ConfigParser()
        
        try:
            config.read(filename)
            
            # Load paths
            if 'Paths' in config:
                for key in self.path_vars:
                    if key in config['Paths']:
                        self.path_vars[key].set(config['Paths'][key])
            
            # Load ML settings
            if 'MachineLearning' in config:
                if 'use_ml_filtering' in config['MachineLearning']:
                    self.ml_vars['use_ml_filtering'].set(
                        config['MachineLearning'].getboolean('use_ml_filtering'))
                if 'classifier_path' in config['MachineLearning']:
                    self.ml_vars['classifier_path'].set(config['MachineLearning']['classifier_path'])
                if 'fish_probability_threshold' in config['MachineLearning']:
                    self.ml_vars['fish_probability_threshold'].set(
                        config['MachineLearning'].getfloat('fish_probability_threshold'))
                self.toggle_ml_fields()  # Update field states
            
            # Load parameters
            if 'Parameters' in config:
                for key, var in self.param_vars.items():
                    if key in config['Parameters']:
                        value_str = config['Parameters'][key]
                        if isinstance(var, tk.BooleanVar):
                            var.set(value_str.lower() in ('true', '1', 'yes'))
                        elif isinstance(var, tk.IntVar):
                            var.set(int(float(value_str)))  # Handle potential float strings
                        elif isinstance(var, tk.DoubleVar):
                            var.set(float(value_str))
                        else:  # StringVar
                            var.set(value_str)
                # configs saved before the run rule existed keep the old maximum rule
                if 'min_amplitude_run' in self.param_vars and 'min_amplitude_run' not in config['Parameters']:
                    self.param_vars['min_amplitude_run'].set(1)
            self.update_extraction_method_options()
            
            messagebox.showinfo("Success", f"Configuration loaded from:\n{filename}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load configuration:\n{e}")
    
    def validate_inputs(self):
        """Validate all user inputs before proceeding."""
        errors = []
        
        # Check required paths
        if not self.path_vars['input_path'].get():
            errors.append("Input folder path is required")
        elif not os.path.exists(self.path_vars['input_path'].get()):
            errors.append("Input folder does not exist")
        
        if not self.path_vars['cal_file'].get():
            errors.append("Calibration file path is required")
        elif not os.path.exists(self.path_vars['cal_file'].get()):
            errors.append("Calibration file does not exist")
        
        if not self.path_vars['output_path'].get():
            errors.append("Output folder path is required")
        
        # Check ML settings if enabled
        if self.ml_vars['use_ml_filtering'].get():
            if not self.ml_vars['classifier_path'].get():
                errors.append("Classifier file is required when ML filtering is enabled")
            elif not os.path.exists(self.ml_vars['classifier_path'].get()):
                errors.append("Classifier file does not exist")
            
            threshold = self.ml_vars['fish_probability_threshold'].get()
            if threshold < 0.1 or threshold > 0.9:
                errors.append("Fish probability threshold must be between 0.1 and 0.9")
        
        # Check numeric parameters are valid
        try:
            if self.param_vars['thresh'].get() <= 0:
                errors.append("Detection threshold must be positive")
            if self.param_vars['min_width_us'].get() >= self.param_vars['max_width_us'].get():
                errors.append("Min pulse width must be less than max pulse width")
            if self.param_vars['min_fwhm_us'].get() >= self.param_vars['max_fwhm_us'].get():
                errors.append("Min FWHM must be less than max FWHM")
            
            if self.param_vars['enable_bandpass_filter'].get():
                if self.param_vars['bandpass_low_cutoff'].get() >= self.param_vars['bandpass_high_cutoff'].get():
                    errors.append("Bandpass low cutoff must be less than high cutoff")
                if self.param_vars['bandpass_low_cutoff'].get() <= 0:
                     errors.append("Bandpass cutoff must be positive")
                     
        except tk.TclError:
            errors.append("One or more numeric parameters have invalid values")
        
        if errors:
            messagebox.showerror("Validation Error", "\n".join(errors))
            return False
        
        return True
    
    def on_ok(self):
        """Handle OK button click."""
        if not self.validate_inputs():
            return
        
        # Gather all configuration
        self.result = {
            'paths': {k: v.get() for k, v in self.path_vars.items()},
            'ml_settings': {k: v.get() for k, v in self.ml_vars.items()},
            'parameters': {}
        }
        
        # Convert parameter values to appropriate types
        for key, var in self.param_vars.items():
            self.result['parameters'][key] = var.get()

        # Automatically save config to output folder for record-keeping
        output_folder = self.path_vars['output_path'].get()
        filename = os.path.join(output_folder, "config.cfg")
        config = configparser.ConfigParser()
        config['Paths'] = {k: v.get() for k, v in self.path_vars.items()}
        config['MachineLearning'] = {
            'use_ml_filtering': str(self.ml_vars['use_ml_filtering'].get()),
            'classifier_path': self.ml_vars['classifier_path'].get(),
            'fish_probability_threshold': str(self.ml_vars['fish_probability_threshold'].get())
        }
        config['Parameters'] = {}
        for key, var in self.param_vars.items():
            if isinstance(var, tk.BooleanVar):
                config['Parameters'][key] = str(var.get())
            else:
                config['Parameters'][key] = str(var.get())
        try:
            with open(filename, 'w') as configfile:
                config.write(configfile)
            print(f"Configuration automatically saved to:\n{filename}")
        except Exception as e:
            print(f"Failed to automatically save configuration:\n{e}")
        
        self.parent.quit()
        self.parent.destroy()
    
    def on_cancel(self):
        """Handle Cancel button click."""
        self.result = None
        self.parent.quit()
        self.parent.destroy()


class ControlParameterConfigGUI:
    """
    GUI for configuring analysis parameters for control recording EOD pulse extraction.

    Paths: root input folder (with per-fish subfolders) and output folder.
    No calibration file, ML filtering, bandpass filter, or event creation.
    Adds clip_threshold and top_amplitude_percent relative to the field GUI.
    """

    def __init__(self, parent):
        self.parent = parent
        self.parent.title("EOD Control Recording - Parameter Configuration")

        main_frame = ttk.Frame(parent, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)

        canvas = tk.Canvas(main_frame, height=700, width=700)
        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        main_frame.rowconfigure(0, weight=1)

        self.param_vars = {}
        self.path_vars = {}
        current_row = 0

        # Config file management
        config_frame = ttk.LabelFrame(scrollable_frame, text="Configuration File", padding="10")
        config_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        ttk.Button(config_frame, text="Load Config", command=self.load_config).grid(row=0, column=0, padx=5)
        ttk.Button(config_frame, text="Save Config", command=self.save_config).grid(row=0, column=1, padx=5)

        # Path settings
        path_frame = ttk.LabelFrame(scrollable_frame, text="File and Folder Paths", padding="10")
        path_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        ttk.Label(path_frame, text="Input Folder (root with per-fish subfolders):").grid(
            row=0, column=0, sticky=tk.W)
        self.path_vars['input_path'] = tk.StringVar()
        ttk.Entry(path_frame, textvariable=self.path_vars['input_path'], width=60).grid(
            row=0, column=1, padx=5)
        ttk.Button(path_frame, text="Browse",
                   command=lambda: self.browse_folder('input_path')).grid(row=0, column=2)

        ttk.Label(path_frame, text="Output Folder:").grid(row=1, column=0, sticky=tk.W)
        self.path_vars['output_path'] = tk.StringVar()
        ttk.Entry(path_frame, textvariable=self.path_vars['output_path'], width=60).grid(
            row=1, column=1, padx=5)
        ttk.Button(path_frame, text="Browse",
                   command=lambda: self.browse_folder('output_path')).grid(row=1, column=2)

        ttk.Label(path_frame, text="Data Source:").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.param_vars['source'] = tk.StringVar(value='multich_linear')
        source_combo = ttk.Combobox(path_frame, textvariable=self.param_vars['source'],
                                    values=['multich_linear', '1ch_diff'], state='readonly', width=15)
        source_combo.grid(row=2, column=1, sticky=tk.W, padx=5)

        # Pulse extraction parameters
        pulse_frame = ttk.LabelFrame(scrollable_frame, text="Pulse Extraction", padding="10")
        pulse_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        detection_params = [
            ('thresh', 'Detection Threshold:', 0.1, float),
            ('min_rel_slope_diff', 'Min Relative Slope Difference:', 0.25, float),
            ('min_width_us', 'Min Pulse Width (μs):', 30, float),
            ('max_width_us', 'Max Pulse Width (μs):', 1000, float),
            ('width_fac_detection', 'Width Factor for Detection:', 7.0, float),
            ('min_distance_us', 'Min Distance Between Pulses (μs):', 2000, float),
        ]

        self.pulse_entries = {}
        for i, (key, label, default, dtype) in enumerate(detection_params):
            ttk.Label(pulse_frame, text=label).grid(row=i, column=0, sticky=tk.W, pady=2)
            self.param_vars[key] = tk.DoubleVar(value=default) if dtype == float else tk.IntVar(value=default)
            entry = ttk.Entry(pulse_frame, textvariable=self.param_vars[key], width=12)
            entry.grid(row=i, column=1, sticky=tk.W, padx=5)
            self.pulse_entries[key] = entry

        ttk.Separator(pulse_frame, orient='vertical').grid(row=0, column=2, rowspan=14, sticky='ns', padx=10)

        filter_params = [
            ('interp_factor', 'Interpolation Factor:', 1, int),
            ('amplitude_ratio_min', 'Min Amplitude Ratio:', 0.2, float),
            ('amplitude_ratio_max', 'Max Amplitude Ratio:', 4.0, float),
            ('peak_fft_freq_min', 'Min FFT Peak Frequency (Hz):', 50, float),
            ('peak_fft_freq_max', 'Max FFT Peak Frequency (Hz):', 10000, float),
            ('min_fwhm_us', 'Min Largest-Phase FWHM (μs, bi-/triphasic):', 15, float),
            ('max_fwhm_us', 'Max Largest-Phase FWHM (μs, bi-/triphasic):', 550, float),
            ('extraction_window_length_us', 'Waveform Window Length (μs):', 4000, float),
            ('extraction_window_factor', 'Waveform Window Factor:', 10.0, float),
            ('search_window', 'Search Window (samples):', 10, int),
            ('clip_threshold', 'Clip Detection Threshold:', 1.4, float),
            ('top_amplitude_percent', 'Top Amplitude % to Keep:', 50, float),
            ('target_length', 'Normalization Target Length (samples):', 300, int),
            ('crop_factor', 'Normalization Crop Factor:', 10, int),
        ]

        for i, (key, label, default, dtype) in enumerate(filter_params):
            ttk.Label(pulse_frame, text=label).grid(row=i, column=3, sticky=tk.W, pady=2)
            self.param_vars[key] = tk.DoubleVar(value=default) if dtype == float else tk.IntVar(value=default)
            entry = ttk.Entry(pulse_frame, textvariable=self.param_vars[key], width=12)
            entry.grid(row=i, column=4, sticky=tk.W, padx=5)
            self.pulse_entries[key] = entry

        next_row = max(len(detection_params), len(filter_params))

        # Extraction method dropdown (replaces the old waveform_extraction + return_diff pair)
        ttk.Label(pulse_frame, text="Extraction Method:").grid(row=next_row, column=3, sticky=tk.W, pady=2)
        self.param_vars['extraction_method'] = tk.StringVar(value='differential')
        extraction_combo = ttk.Combobox(pulse_frame, textvariable=self.param_vars['extraction_method'],
                                        values=['differential', 'single_channel', 'pca'], state='readonly', width=12)
        extraction_combo.grid(row=next_row, column=4, sticky=tk.W, padx=5)
        extraction_combo.bind('<<ComboboxSelected>>', self.update_location_method_options)

        ttk.Label(pulse_frame, text="Location Method:").grid(row=next_row + 1, column=3, sticky=tk.W, pady=2)
        self.param_vars['location_method'] = tk.StringVar(value='auto')
        self.location_method_combo = ttk.Combobox(pulse_frame, textvariable=self.param_vars['location_method'],
                                                  values=VALID_LOCATION_METHODS['differential'], state='readonly', width=12)
        self.location_method_combo.grid(row=next_row + 1, column=4, sticky=tk.W, padx=5)

        ttk.Label(pulse_frame, text="Symmetry Threshold:").grid(row=next_row + 2, column=3, sticky=tk.W, pady=2)
        self.param_vars['symmetry_threshold'] = tk.DoubleVar(value=0.3)
        ttk.Entry(pulse_frame, textvariable=self.param_vars['symmetry_threshold'], width=8).grid(
            row=next_row + 2, column=4, sticky=tk.W, padx=5)

        ttk.Label(pulse_frame, text="Extraction window:").grid(row=next_row + 3, column=3, sticky=tk.W, pady=2)
        self.param_vars['extraction_window'] = tk.StringVar(value='fixed')
        length_combo = ttk.Combobox(pulse_frame, textvariable=self.param_vars['extraction_window'],
                                    values=['fixed', 'variable'], state='readonly', width=12)
        length_combo.grid(row=next_row + 3, column=4, sticky=tk.W, padx=5)

        # Pulse mode: applies the control preset for the chosen mode (the user can still edit afterwards)
        ttk.Label(pulse_frame, text="Pulse Mode:", font=('TkDefaultFont', 9, 'bold')).grid(
            row=next_row + 4, column=3, sticky=tk.W, pady=2)
        self.param_vars['pulse_mode'] = tk.StringVar(value='biphasic')
        pulse_mode_combo = ttk.Combobox(pulse_frame, textvariable=self.param_vars['pulse_mode'],
                                        values=['biphasic', 'monophasic'], state='readonly', width=12)
        pulse_mode_combo.grid(row=next_row + 4, column=4, sticky=tk.W, padx=5)
        pulse_mode_combo.bind('<<ComboboxSelected>>', self.apply_pulse_mode_preset)

        # Case A/B search for a missed first phase (P1) / trailing phase (P3) in extract_pulse_snippets
        # (skipped for monophasic pulses; bounded search, on by default, bug 17/18)
        self.param_vars['triphasic_search'] = tk.BooleanVar(value=True)
        ttk.Checkbutton(pulse_frame, text="Triphasic P1/P3 search",
                        variable=self.param_vars['triphasic_search']).grid(
            row=next_row + 5, column=3, columnspan=2, sticky=tk.W, pady=2)
        self.update_pulse_mode_field_states()

        # Processing options
        options_frame = ttk.LabelFrame(scrollable_frame, text="Processing Options", padding="10")
        options_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        self.param_vars['save_filtered_out'] = tk.BooleanVar(value=True)
        ttk.Checkbutton(options_frame, text="Save Filtered-Out Pulses",
                        variable=self.param_vars['save_filtered_out']).grid(
            row=0, column=0, sticky=tk.W, pady=2)

        # Action buttons
        button_frame = ttk.Frame(scrollable_frame, padding="10")
        button_frame.grid(row=current_row, column=0, columnspan=3, pady=10)

        ttk.Button(button_frame, text="Start Processing", command=self.on_ok).grid(row=0, column=0, padx=5)
        ttk.Button(button_frame, text="Cancel", command=self.on_cancel).grid(row=0, column=1, padx=5)

        self.result = None

    def apply_pulse_mode_preset(self, event=None):
        """Apply the control preset for the selected pulse mode, then update the dependent field states."""
        preset = (CONTROL_BIPHASIC_PRESET if self.param_vars['pulse_mode'].get() == 'biphasic'
                  else CONTROL_MONOPHASIC_PRESET)
        for key, value in preset.items():
            if key in self.param_vars:
                self.param_vars[key].set(value)
        self.update_pulse_mode_field_states()

    def update_pulse_mode_field_states(self):
        """Biphasic detection (thunderfish) uses the slope/width-factor fields; monophasic detection uses
        the minimum pulse distance. The amplitude ratio limits and the FWHM limits of the largest phase are not
        applied for monophasic pulses (their width limits act on the FWHM of P1)."""
        monophasic = self.param_vars['pulse_mode'].get() == 'monophasic'
        for key in ('min_rel_slope_diff', 'width_fac_detection', 'amplitude_ratio_min', 'amplitude_ratio_max',
                    'min_fwhm_us', 'max_fwhm_us'):
            self.pulse_entries[key].config(state='disabled' if monophasic else 'normal')
        self.pulse_entries['min_distance_us'].config(state='normal' if monophasic else 'disabled')

    def update_location_method_options(self, event=None):
        """Restrict location_method choices to those valid for the selected extraction_method."""
        extraction_method = self.param_vars['extraction_method'].get()
        valid_options = VALID_LOCATION_METHODS.get(extraction_method, ['auto'])
        self.location_method_combo.config(values=valid_options)
        if self.param_vars['location_method'].get() not in valid_options:
            self.param_vars['location_method'].set('auto')

    def browse_folder(self, var_name):
        folder = filedialog.askdirectory(title=f"Select {var_name.replace('_', ' ').title()}")
        if folder:
            self.path_vars[var_name].set(folder)

    def save_config(self):
        filename = filedialog.asksaveasfilename(
            title="Save Configuration",
            defaultextension=".cfg",
            filetypes=[("Config files", "*.cfg"), ("All files", "*.*")]
        )
        if not filename:
            return

        config = configparser.ConfigParser()
        config['Paths'] = {k: v.get() for k, v in self.path_vars.items()}
        config['Parameters'] = {key: str(var.get()) for key, var in self.param_vars.items()}

        try:
            with open(filename, 'w') as configfile:
                config.write(configfile)
            messagebox.showinfo("Success", f"Configuration saved to:\n{filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save configuration:\n{e}")

    def load_config(self):
        filename = filedialog.askopenfilename(
            title="Load Configuration",
            filetypes=[("Config files", "*.cfg"), ("All files", "*.*")]
        )
        if not filename:
            return

        config = configparser.ConfigParser()
        try:
            config.read(filename)

            if 'Paths' in config:
                for key in self.path_vars:
                    if key in config['Paths']:
                        self.path_vars[key].set(config['Paths'][key])

            if 'Parameters' in config:
                for key, var in self.param_vars.items():
                    if key in config['Parameters']:
                        value_str = config['Parameters'][key]
                        if isinstance(var, tk.BooleanVar):
                            var.set(value_str.lower() in ('true', '1', 'yes'))
                        elif isinstance(var, tk.IntVar):
                            var.set(int(float(value_str)))
                        elif isinstance(var, tk.DoubleVar):
                            var.set(float(value_str))
                        else:
                            var.set(value_str)

            self.update_pulse_mode_field_states()
            messagebox.showinfo("Success", f"Configuration loaded from:\n{filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load configuration:\n{e}")

    def validate_inputs(self):
        errors = []

        if not self.path_vars['input_path'].get():
            errors.append("Input folder path is required")
        elif not os.path.exists(self.path_vars['input_path'].get()):
            errors.append("Input folder does not exist")

        if not self.path_vars['output_path'].get():
            errors.append("Output folder path is required")

        try:
            if self.param_vars['thresh'].get() <= 0:
                errors.append("Detection threshold must be positive")
            if self.param_vars['min_width_us'].get() >= self.param_vars['max_width_us'].get():
                errors.append("Min pulse width must be less than max pulse width")
            if self.param_vars['min_fwhm_us'].get() >= self.param_vars['max_fwhm_us'].get():
                errors.append("Min FWHM must be less than max FWHM")
            top_pct = self.param_vars['top_amplitude_percent'].get()
            if top_pct <= 0 or top_pct > 100:
                errors.append("Top amplitude percent must be between 1 and 100")
        except tk.TclError:
            errors.append("One or more numeric parameters have invalid values")

        if errors:
            messagebox.showerror("Validation Error", "\n".join(errors))
            return False

        return True

    def on_ok(self):
        if not self.validate_inputs():
            return

        self.result = {
            'paths': {k: v.get() for k, v in self.path_vars.items()},
            'parameters': {key: var.get() for key, var in self.param_vars.items()}
        }

        output_folder = self.path_vars['output_path'].get()
        if output_folder:
            os.makedirs(output_folder, exist_ok=True)
            filename = os.path.join(output_folder, "config.cfg")
            config = configparser.ConfigParser()
            config['Paths'] = {k: v.get() for k, v in self.path_vars.items()}
            config['Parameters'] = {key: str(var.get()) for key, var in self.param_vars.items()}
            try:
                with open(filename, 'w') as configfile:
                    config.write(configfile)
                print(f"Configuration automatically saved to:\n{filename}")
            except Exception as e:
                print(f"Failed to automatically save configuration:\n{e}")

        self.parent.quit()
        self.parent.destroy()

    def on_cancel(self):
        self.result = None
        self.parent.quit()
        self.parent.destroy()


class TrackingParameterConfigGUI:
    """
    GUI for configuring fish tracking parameters in 05_1_Simple_Fish_Tracking.py.

    Covers: paths, normalization, width sorting, DBSCAN shape clustering,
    Pass 1 and Pass 2 tracking, pruning, and optional species matching.
    """

    def __init__(self, parent):
        self.parent = parent
        self.parent.title("Fish Tracking - Parameter Configuration")

        main_frame = ttk.Frame(parent, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)

        canvas = tk.Canvas(main_frame, height=800, width=750)
        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        main_frame.rowconfigure(0, weight=1)

        self.param_vars = {}
        self.path_vars = {}
        current_row = 0

        # Config file management
        config_frame = ttk.LabelFrame(scrollable_frame, text="Configuration File", padding="10")
        config_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1
        ttk.Button(config_frame, text="Load Config", command=self.load_config).grid(row=0, column=0, padx=5)
        ttk.Button(config_frame, text="Save Config", command=self.save_config).grid(row=0, column=1, padx=5)

        # Path settings
        path_frame = ttk.LabelFrame(scrollable_frame, text="File and Folder Paths", padding="10")
        path_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        ttk.Label(path_frame, text="Input Folder (EOD tables + waveforms):").grid(row=0, column=0, sticky=tk.W)
        self.path_vars['input_path'] = tk.StringVar()
        ttk.Entry(path_frame, textvariable=self.path_vars['input_path'], width=55).grid(row=0, column=1, padx=5)
        ttk.Button(path_frame, text="Browse",
                   command=lambda: self.browse_folder('input_path')).grid(row=0, column=2)

        ttk.Label(path_frame, text="Output Folder:").grid(row=1, column=0, sticky=tk.W)
        self.path_vars['output_path'] = tk.StringVar()
        ttk.Entry(path_frame, textvariable=self.path_vars['output_path'], width=55).grid(row=1, column=1, padx=5)
        ttk.Button(path_frame, text="Browse",
                   command=lambda: self.browse_folder('output_path')).grid(row=1, column=2)

        # Species matching
        species_frame = ttk.LabelFrame(scrollable_frame, text="Species Matching", padding="10")
        species_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        self.param_vars['use_species_matching'] = tk.BooleanVar(value=False)
        ttk.Checkbutton(species_frame, text="Enable Species Matching (LDA + PCA against control library)",
                        variable=self.param_vars['use_species_matching'],
                        command=self._toggle_species_fields).grid(
            row=0, column=0, columnspan=3, sticky=tk.W)

        ttk.Label(species_frame, text="Control Results Folder (02_1 output):").grid(row=1, column=0, sticky=tk.W)
        self.path_vars['control_path'] = tk.StringVar()
        self._control_entry = ttk.Entry(species_frame, textvariable=self.path_vars['control_path'],
                                        width=55, state='disabled')
        self._control_entry.grid(row=1, column=1, padx=5)
        self._control_btn = ttk.Button(species_frame, text="Browse", state='disabled',
                                       command=lambda: self.browse_folder('control_path'))
        self._control_btn.grid(row=1, column=2)

        self._lda_prob_label = ttk.Label(species_frame, text="Min LDA Probability Threshold (0–1):",
                                         state='disabled')
        self._lda_prob_label.grid(row=2, column=0, sticky=tk.W, pady=2)
        self.param_vars['lda_min_probability'] = tk.DoubleVar(value=0.0)
        self._lda_prob_entry = ttk.Entry(species_frame, textvariable=self.param_vars['lda_min_probability'],
                                         width=10, state='disabled')
        self._lda_prob_entry.grid(row=2, column=1, sticky=tk.W, padx=5)

        self._lda_dist_label = ttk.Label(species_frame,
                                         text="Max LDA distance factor (× ctrl max scatter):",
                                         state='disabled')
        self._lda_dist_label.grid(row=3, column=0, sticky=tk.W, pady=2)
        self.param_vars['lda_max_dist_factor'] = tk.DoubleVar(value=1.5)
        self._lda_dist_entry = ttk.Entry(species_frame,
                                         textvariable=self.param_vars['lda_max_dist_factor'],
                                         width=10, state='disabled')
        self._lda_dist_entry.grid(row=3, column=1, sticky=tk.W, padx=5)

        # Normalization parameters
        norm_frame = ttk.LabelFrame(scrollable_frame, text="Waveform Normalization", padding="10")
        norm_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        norm_params = [
            ('waveform_target_length', 'Target Length (samples):', 300, int),
            ('crop_factor', 'Crop Factor:', 7, int),
        ]
        for i, (key, label, default, dtype) in enumerate(norm_params):
            col = (i % 2) * 3  # 0 for left column, 3 for right column
            row = i // 2
            ttk.Label(norm_frame, text=label).grid(row=row, column=col, sticky=tk.W, pady=2)
            self.param_vars[key] = tk.IntVar(value=default) if dtype == int else tk.DoubleVar(value=default)
            ttk.Entry(norm_frame, textvariable=self.param_vars[key], width=10).grid(
                row=row, column=col+1, sticky=tk.W, padx=5)

        # Width sorting + DBSCAN
        cluster_frame = ttk.LabelFrame(scrollable_frame, text="Width Sorting & Shape Clustering", padding="10")
        cluster_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        cluster_params = [
            ('width_min_separation_us', 'Min Width Peak Sep. (µs):',   13.24,   float),
            ('shape_dbscan_min_samples', 'DBSCAN Min Samples:',          5,   int),
            ('knn_percentile',           'KNN Percentile for Epsilon:', 60,   int),
            ('min_shape_eps',            'Min Epsilon Floor:',          0.218,  float),
            ('fft_artifact_threshold',   'FFT Artifact Threshold:',     0.767, float),
            ('dbscan_max_direct',        'DBSCAN Max Direct:',          30000, int),
            ('dbscan_sample_size',       'DBSCAN Sample Size:',         20000, int),
        ]
        for i, (key, label, default, dtype) in enumerate(cluster_params):
            col = (i % 2) * 3
            row = i // 2
            ttk.Label(cluster_frame, text=label).grid(row=row, column=col, sticky=tk.W, pady=2)
            self.param_vars[key] = tk.DoubleVar(value=default) if dtype == float else tk.IntVar(value=default)
            ttk.Entry(cluster_frame, textvariable=self.param_vars[key], width=10).grid(
                row=row, column=col + 1, sticky=tk.W, padx=5)

        # Pass 1 parameters — two columns
        p1_frame = ttk.LabelFrame(scrollable_frame, text="Pass 1: Sequential Assignment", padding="10")
        p1_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        p1_params = [
            ('max_track_gap_s',         'Max Track Gap (s):',       11.47,   float),
            ('location_weight',         'Location Weight:',          0.7,  float),
            ('max_location_jump_per_s', 'Max Location Jump/s:',    260.05,  float),
            ('ipi_weight',              'IPI Weight:',               0.1,  float),
            ('location_tolerance',      'Location Tolerance:',      10.19,  float),
            ('waveform_weight',         'Waveform Weight:',          0.2,  float),
            ('ipi_tolerance_fraction',  'IPI Tolerance Fraction:',   0.497,  float),
            ('n_recent_for_ipi',        'Recent IPIs for Median:',     8,  int),
            ('ipi_tolerance_min_s',     'IPI Tolerance Min (s):',   0.069,  float),
            ('pass1_new_frag_cost',     'New Fragment Cost:',        4.03,  float),
            ('min_ipi_s',               'Min IPI (s):',            0.00626,  float),
        ]
        for i, (key, label, default, dtype) in enumerate(p1_params):
            col = (i % 2) * 3
            row = i // 2
            ttk.Label(p1_frame, text=label).grid(row=row, column=col, sticky=tk.W, pady=2)
            self.param_vars[key] = tk.DoubleVar(value=default) if dtype == float else tk.IntVar(value=default)
            ttk.Entry(p1_frame, textvariable=self.param_vars[key], width=10).grid(
                row=row, column=col + 1, sticky=tk.W, padx=5)

        # Pass 2 parameters
        p2_frame = ttk.LabelFrame(scrollable_frame, text="Pass 2: Fragment Stitching", padding="10")
        p2_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        p2_params = [
            ('pass2_max_gap_s',              'Max Gap (s):',                8.79,  float),
            ('pass2_waveform_weight',        'Waveform Weight:',             0.5,  float),
            ('pass2_cost_threshold',         'Cost Threshold:',              7.61,  float),
            ('pass2_spatial_weight',         'Spatial Weight:',              0.5,  float),
            ('pass2_max_iterations',         'Max Iterations:',                10,  int),
            ('pass2_max_frags',              'Max Fragments for LAP:',      1200,  int),
            ('pass2_overlap_wf_threshold',   'Overlap Merge WF Threshold:',  0.896,  float),
            ('pass2_overlap_min_s',          'Overlap Merge Min (s):',       0.258,  float),
            ('pass2_overlap_max_iterations', 'Overlap Merge Max Iter:',        2,  int),
        ]
        for i, (key, label, default, dtype) in enumerate(p2_params):
            col = (i % 2) * 3
            row = i // 2
            ttk.Label(p2_frame, text=label).grid(row=row, column=col, sticky=tk.W, pady=2)
            self.param_vars[key] = tk.DoubleVar(value=default) if dtype == float else tk.IntVar(value=default)
            ttk.Entry(p2_frame, textvariable=self.param_vars[key], width=10).grid(
                row=row, column=col + 1, sticky=tk.W, padx=5)

        # Pruning
        prune_frame = ttk.LabelFrame(scrollable_frame, text="Track Pruning", padding="10")
        prune_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        prune_params = [
            ('min_track_pulses',     'Min Pulses per Track:',   15,  int),
            ('min_track_duration_s', 'Min Track Duration (s):', 0.5, float),
            ('min_pulse_amplitude',  'Min Pulse Amplitude (V, 0 = off):', 0.0, float),
        ]
        for i, (key, label, default, dtype) in enumerate(prune_params):
            col = (i % 2) * 3
            row = i // 2
            ttk.Label(prune_frame, text=label).grid(row=row, column=col, sticky=tk.W, pady=2)
            self.param_vars[key] = tk.IntVar(value=default) if dtype == int else tk.DoubleVar(value=default)
            ttk.Entry(prune_frame, textvariable=self.param_vars[key], width=10).grid(
                row=row, column=col + 1, sticky=tk.W, padx=5)

        # Action buttons
        button_frame = ttk.Frame(scrollable_frame, padding="10")
        button_frame.grid(row=current_row, column=0, columnspan=3, pady=10)
        ttk.Button(button_frame, text="Start Tracking", command=self.on_ok).grid(row=0, column=0, padx=5)
        ttk.Button(button_frame, text="Cancel", command=self.on_cancel).grid(row=0, column=1, padx=5)

        self.result = None
        self._toggle_species_fields()

    def _toggle_species_fields(self):
        state = 'normal' if self.param_vars['use_species_matching'].get() else 'disabled'
        self._control_entry.config(state=state)
        self._control_btn.config(state=state)
        self._lda_prob_label.config(state=state)
        self._lda_prob_entry.config(state=state)
        self._lda_dist_label.config(state=state)
        self._lda_dist_entry.config(state=state)

    def browse_folder(self, var_name):
        folder = filedialog.askdirectory(title=f"Select {var_name.replace('_', ' ').title()}")
        if folder:
            self.path_vars[var_name].set(folder)

    def save_config(self):
        filename = filedialog.asksaveasfilename(
            title="Save Configuration",
            defaultextension=".cfg",
            filetypes=[("Config files", "*.cfg"), ("All files", "*.*")]
        )
        if not filename:
            return
        config = configparser.ConfigParser()
        config['Paths'] = {k: v.get() for k, v in self.path_vars.items()}
        config['Parameters'] = {key: str(var.get()) for key, var in self.param_vars.items()}
        try:
            with open(filename, 'w') as f:
                config.write(f)
            messagebox.showinfo("Success", f"Configuration saved to:\n{filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save configuration:\n{e}")

    def load_config(self):
        filename = filedialog.askopenfilename(
            title="Load Configuration",
            filetypes=[("Config files", "*.cfg"), ("All files", "*.*")]
        )
        if not filename:
            return
        config = configparser.ConfigParser()
        try:
            config.read(filename)
            if 'Paths' in config:
                for key in self.path_vars:
                    if key in config['Paths']:
                        self.path_vars[key].set(config['Paths'][key])
            if 'Parameters' in config:
                for key, var in self.param_vars.items():
                    if key in config['Parameters']:
                        value_str = config['Parameters'][key]
                        if isinstance(var, tk.BooleanVar):
                            var.set(value_str.lower() in ('true', '1', 'yes'))
                        elif isinstance(var, tk.IntVar):
                            var.set(int(float(value_str)))
                        elif isinstance(var, tk.DoubleVar):
                            var.set(float(value_str))
                        else:
                            var.set(value_str)
            self._toggle_species_fields()
            messagebox.showinfo("Success", f"Configuration loaded from:\n{filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load configuration:\n{e}")

    def validate_inputs(self):
        errors = []
        if not self.path_vars['input_path'].get():
            errors.append("Input folder path is required")
        elif not os.path.exists(self.path_vars['input_path'].get()):
            errors.append("Input folder does not exist")
        if not self.path_vars['output_path'].get():
            errors.append("Output folder path is required")
        if self.param_vars['use_species_matching'].get():
            ctrl = self.path_vars['control_path'].get()
            if not ctrl:
                errors.append("Control results folder is required when species matching is enabled")
            elif not os.path.exists(ctrl):
                errors.append("Control results folder does not exist")
        w_loc = self.param_vars['location_weight'].get()
        w_ipi = self.param_vars['ipi_weight'].get()
        w_wf = self.param_vars['waveform_weight'].get()
        if abs(w_loc + w_ipi + w_wf - 1.0) > 0.01:
            errors.append(f"Pass 1 weights must sum to 1.0 (currently {w_loc+w_ipi+w_wf:.2f})")
        w2_wf = self.param_vars['pass2_waveform_weight'].get()
        w2_sp = self.param_vars['pass2_spatial_weight'].get()
        if abs(w2_wf + w2_sp - 1.0) > 0.01:
            errors.append(f"Pass 2 weights (waveform + spatial) must sum to 1.0 (currently {w2_wf+w2_sp:.2f})")
        if errors:
            messagebox.showerror("Validation Error", "\n".join(errors))
            return False
        return True

    def on_ok(self):
        if not self.validate_inputs():
            return
        self.result = {
            'paths': {k: v.get() for k, v in self.path_vars.items()},
            'parameters': {key: var.get() for key, var in self.param_vars.items()}
        }
        output_folder = self.path_vars['output_path'].get()
        if output_folder:
            os.makedirs(output_folder, exist_ok=True)
            cfg_path = os.path.join(output_folder, "config.cfg")
            config = configparser.ConfigParser()
            config['Paths'] = {k: v.get() for k, v in self.path_vars.items()}
            config['Parameters'] = {key: str(var.get()) for key, var in self.param_vars.items()}
            try:
                with open(cfg_path, 'w') as f:
                    config.write(f)
                print(f"Configuration automatically saved to: {cfg_path}")
            except Exception as e:
                print(f"Failed to automatically save configuration: {e}")
        self.parent.quit()
        self.parent.destroy()

    def on_cancel(self):
        self.result = None
        self.parent.quit()
        self.parent.destroy()


class ClassificationParameterConfigGUI:
    """
    GUI for configuring species reclassification parameters (standalone reclassification
    script). Reuses an already-tracked session's fish + stored mean waveforms without
    re-running tracking; only classification thresholds are user-adjustable.
    waveform_target_length/crop_factor are locked to the original tracking run's values,
    read from that session's classifier_report.json.
    """

    def __init__(self, parent):
        self.parent = parent
        self.parent.title("Species Reclassification - Parameter Configuration")

        main_frame = ttk.Frame(parent, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)

        self.param_vars = {}
        self.path_vars = {}
        current_row = 0

        # Config file management
        config_frame = ttk.LabelFrame(main_frame, text="Configuration File", padding="10")
        config_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1
        ttk.Button(config_frame, text="Load Config", command=self.load_config).grid(row=0, column=0, padx=5)
        ttk.Button(config_frame, text="Save Config", command=self.save_config).grid(row=0, column=1, padx=5)

        # Paths
        path_frame = ttk.LabelFrame(main_frame, text="File and Folder Paths", padding="10")
        path_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        ttk.Label(path_frame, text="Tracked Session Folder (04_1 output):").grid(row=0, column=0, sticky=tk.W)
        self.path_vars['input_path'] = tk.StringVar()
        ttk.Entry(path_frame, textvariable=self.path_vars['input_path'], width=55).grid(row=0, column=1, padx=5)
        ttk.Button(path_frame, text="Browse",
                   command=lambda: self.browse_folder('input_path', callback=self._load_locked_params)).grid(
            row=0, column=2)

        ttk.Label(path_frame, text="Control Reference Library Folder:").grid(row=1, column=0, sticky=tk.W)
        self.path_vars['control_path'] = tk.StringVar()
        ttk.Entry(path_frame, textvariable=self.path_vars['control_path'], width=55).grid(row=1, column=1, padx=5)
        ttk.Button(path_frame, text="Browse",
                   command=lambda: self.browse_folder('control_path')).grid(row=1, column=2)

        ttk.Label(path_frame, text="Output Folder (new/versioned, not overwritten):").grid(row=2, column=0, sticky=tk.W)
        self.path_vars['output_path'] = tk.StringVar()
        ttk.Entry(path_frame, textvariable=self.path_vars['output_path'], width=55).grid(row=2, column=1, padx=5)
        ttk.Button(path_frame, text="Browse",
                   command=lambda: self.browse_folder('output_path')).grid(row=2, column=2)

        # Locked normalization params, read-only, loaded from classifier_report.json
        locked_frame = ttk.LabelFrame(main_frame, text="Waveform Normalization (locked to original tracking run)",
                                      padding="10")
        locked_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        ttk.Label(locked_frame, text="Target Length (samples):").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.param_vars['waveform_target_length'] = tk.StringVar(value='')
        ttk.Entry(locked_frame, textvariable=self.param_vars['waveform_target_length'], width=10,
                 state='readonly').grid(row=0, column=1, sticky=tk.W, padx=5)

        ttk.Label(locked_frame, text="Crop Factor:").grid(row=0, column=2, sticky=tk.W, pady=2)
        self.param_vars['crop_factor'] = tk.StringVar(value='')
        ttk.Entry(locked_frame, textvariable=self.param_vars['crop_factor'], width=10,
                 state='readonly').grid(row=0, column=3, sticky=tk.W, padx=5)

        self._locked_status_label = ttk.Label(locked_frame, text="(select tracked session folder to load)")
        self._locked_status_label.grid(row=1, column=0, columnspan=4, sticky=tk.W, pady=2)

        # Classification thresholds
        thresh_frame = ttk.LabelFrame(main_frame, text="Classification Thresholds", padding="10")
        thresh_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        ttk.Label(thresh_frame, text="Min LDA Probability Threshold (0\u20131):").grid(
            row=0, column=0, sticky=tk.W, pady=2)
        self.param_vars['lda_min_probability'] = tk.DoubleVar(value=0.0)
        ttk.Entry(thresh_frame, textvariable=self.param_vars['lda_min_probability'], width=10).grid(
            row=0, column=1, sticky=tk.W, padx=5)

        ttk.Label(thresh_frame, text="Max LDA Distance Factor (\u00d7 ctrl max scatter):").grid(
            row=1, column=0, sticky=tk.W, pady=2)
        self.param_vars['lda_max_dist_factor'] = tk.DoubleVar(value=1.5)
        ttk.Entry(thresh_frame, textvariable=self.param_vars['lda_max_dist_factor'], width=10).grid(
            row=1, column=1, sticky=tk.W, padx=5)

        # Action buttons
        button_frame = ttk.Frame(main_frame, padding="10")
        button_frame.grid(row=current_row, column=0, columnspan=3, pady=10)
        ttk.Button(button_frame, text="Start Reclassification", command=self.on_ok).grid(row=0, column=0, padx=5)
        ttk.Button(button_frame, text="Cancel", command=self.on_cancel).grid(row=0, column=1, padx=5)

        self.result = None
        self._locked_values = {}

    def browse_folder(self, var_name, callback=None):
        folder = filedialog.askdirectory(title=f"Select {var_name.replace('_', ' ').title()}")
        if folder:
            self.path_vars[var_name].set(folder)
            if callback is not None:
                callback()

    def _load_locked_params(self):
        report_path = os.path.join(self.path_vars['input_path'].get(), 'classifier_report.json')
        if not os.path.exists(report_path):
            self._locked_status_label.config(text="\u26a0 classifier_report.json not found in this folder")
            self._locked_values = {}
            self.param_vars['waveform_target_length'].set('')
            self.param_vars['crop_factor'].set('')
            return
        try:
            with open(report_path, 'r') as f:
                report = json.load(f)
            self._locked_values = {
                'waveform_target_length': int(report['waveform_target_length']),
                'crop_factor': int(report['crop_factor']),
            }
            self.param_vars['waveform_target_length'].set(str(self._locked_values['waveform_target_length']))
            self.param_vars['crop_factor'].set(str(self._locked_values['crop_factor']))
            self._locked_status_label.config(text=f"\u2713 Loaded from {os.path.basename(report_path)}")
        except Exception as e:
            self._locked_status_label.config(text=f"\u26a0 Failed to read classifier_report.json: {e}")
            self._locked_values = {}

    def save_config(self):
        filename = filedialog.asksaveasfilename(
            title="Save Configuration",
            defaultextension=".cfg",
            filetypes=[("Config files", "*.cfg"), ("All files", "*.*")]
        )
        if not filename:
            return
        config = configparser.ConfigParser()
        config['Paths'] = {k: v.get() for k, v in self.path_vars.items()}
        config['Parameters'] = {
            'lda_min_probability': str(self.param_vars['lda_min_probability'].get()),
            'lda_max_dist_factor': str(self.param_vars['lda_max_dist_factor'].get()),
        }
        try:
            with open(filename, 'w') as f:
                config.write(f)
            messagebox.showinfo("Success", f"Configuration saved to:\n{filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save configuration:\n{e}")

    def load_config(self):
        filename = filedialog.askopenfilename(
            title="Load Configuration",
            filetypes=[("Config files", "*.cfg"), ("All files", "*.*")]
        )
        if not filename:
            return
        config = configparser.ConfigParser()
        try:
            config.read(filename)
            if 'Paths' in config:
                for key in self.path_vars:
                    if key in config['Paths']:
                        self.path_vars[key].set(config['Paths'][key])
            if 'Parameters' in config:
                if 'lda_min_probability' in config['Parameters']:
                    self.param_vars['lda_min_probability'].set(config['Parameters'].getfloat('lda_min_probability'))
                if 'lda_max_dist_factor' in config['Parameters']:
                    self.param_vars['lda_max_dist_factor'].set(config['Parameters'].getfloat('lda_max_dist_factor'))
            self._load_locked_params()
            messagebox.showinfo("Success", f"Configuration loaded from:\n{filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load configuration:\n{e}")

    def validate_inputs(self):
        errors = []
        input_path = self.path_vars['input_path'].get()
        if not input_path:
            errors.append("Tracked session folder is required")
        elif not os.path.exists(input_path):
            errors.append("Tracked session folder does not exist")
        if not self.path_vars['control_path'].get():
            errors.append("Control reference library folder is required")
        elif not os.path.exists(self.path_vars['control_path'].get()):
            errors.append("Control reference library folder does not exist")
        output_path = self.path_vars['output_path'].get()
        if not output_path:
            errors.append("Output folder is required")
        elif input_path and os.path.abspath(output_path) == os.path.abspath(input_path):
            errors.append("Output folder must differ from the tracked session folder (no overwrite in place)")
        if not self._locked_values:
            errors.append("waveform_target_length/crop_factor could not be loaded \u2014 select a valid tracked session folder")
        if errors:
            messagebox.showerror("Validation Error", "\n".join(errors))
            return False
        return True

    def on_ok(self):
        if not self.validate_inputs():
            return
        self.result = {
            'paths': {k: v.get() for k, v in self.path_vars.items()},
            'parameters': {
                'lda_min_probability': self.param_vars['lda_min_probability'].get(),
                'lda_max_dist_factor': self.param_vars['lda_max_dist_factor'].get(),
                'waveform_target_length': self._locked_values['waveform_target_length'],
                'crop_factor': self._locked_values['crop_factor'],
            }
        }
        output_folder = self.path_vars['output_path'].get()
        os.makedirs(output_folder, exist_ok=True)
        cfg_path = os.path.join(output_folder, "config.cfg")
        config = configparser.ConfigParser()
        config['Paths'] = {k: v.get() for k, v in self.path_vars.items()}
        config['Parameters'] = {key: str(val) for key, val in self.result['parameters'].items()}
        try:
            with open(cfg_path, 'w') as f:
                config.write(f)
            print(f"Configuration automatically saved to: {cfg_path}")
        except Exception as e:
            print(f"Failed to automatically save configuration: {e}")
        self.parent.quit()
        self.parent.destroy()

    def on_cancel(self):
        self.result = None
        self.parent.quit()
        self.parent.destroy()


class ShuttleboxConfigGUI:
    """
    GUI for configuring analysis parameters for shuttlebox Matlab EOD extraction.

    Output folder only (recording file and logfile are selected via in-script dialogs).
    Includes segment settings, detection/filter parameters, and processing options.
    No calibration, ML filtering, or event creation.
    """

    def __init__(self, parent):
        self.parent = parent
        self.parent.title("Shuttlebox Matlab EOD Extraction - Parameter Configuration")

        main_frame = ttk.Frame(parent, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)

        canvas = tk.Canvas(main_frame, height=700, width=700)
        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        main_frame.rowconfigure(0, weight=1)

        self.param_vars = {}
        self.path_vars = {}
        current_row = 0

        # ===== CONFIG FILE MANAGEMENT =====
        config_frame = ttk.LabelFrame(scrollable_frame, text="Configuration File", padding="10")
        config_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        ttk.Button(config_frame, text="Load Config", command=self.load_config).grid(row=0, column=0, padx=5)
        ttk.Button(config_frame, text="Save Config", command=self.save_config).grid(row=0, column=1, padx=5)

        # ===== PATH SETTINGS =====
        path_frame = ttk.LabelFrame(scrollable_frame, text="Output Folder", padding="10")
        path_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1


        ttk.Label(path_frame, text="Root Folder:").grid(row=0, column=0, sticky=tk.W)
        self.path_vars['root_folder'] = tk.StringVar()
        ttk.Entry(path_frame, textvariable=self.path_vars['root_folder'], width=60).grid(
            row=0, column=1, padx=5)
        ttk.Button(path_frame, text="Browse",
                   command=lambda: self.browse_folder('root_folder')).grid(row=0, column=2)
        
        ttk.Label(path_frame, text="Output Folder:").grid(row=1, column=0, sticky=tk.W)
        self.path_vars['output_path'] = tk.StringVar()
        ttk.Entry(path_frame, textvariable=self.path_vars['output_path'], width=60).grid(
            row=1, column=1, padx=5)
        ttk.Button(path_frame, text="Browse",
                   command=lambda: self.browse_folder('output_path')).grid(row=1, column=2)

        # ===== SEGMENT SETTINGS =====
        seg_frame = ttk.LabelFrame(scrollable_frame, text="Segment Settings", padding="10")
        seg_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        for i, (key, label, default) in enumerate([
            ('test_seg_length', 'Test Segment Length (s):', 60),
            ('seg_length_min', 'Processing Segment Length (min):', 10),
        ]):
            ttk.Label(seg_frame, text=label).grid(row=i, column=0, sticky=tk.W, pady=2)
            self.param_vars[key] = tk.IntVar(value=default)
            ttk.Entry(seg_frame, textvariable=self.param_vars[key], width=12).grid(
                row=i, column=1, sticky=tk.W, padx=5)

        # ===== PULSE EXTRACTION PARAMETERS =====
        pulse_frame = ttk.LabelFrame(scrollable_frame, text="Pulse Extraction", padding="10")
        pulse_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        # Left column — detection
        self.param_vars['enable_bp'] = tk.BooleanVar(value=True)
        ttk.Checkbutton(pulse_frame, text="Bandpass Filter",
                        variable=self.param_vars['enable_bp']).grid(
            row=0, column=0, columnspan=2, sticky=tk.W, pady=2)

        detection_params = [
            ('tuning_thresh', 'Tuning Threshold:', 0.02, float),
            ('thresh', 'Detection Threshold:', 0.005, float),
            ('bp_low_cutoff', 'BP Low Cutoff (Hz):', 500.0, float),
            ('bp_high_cutoff', 'BP High Cutoff (Hz):', 10000.0, float),
            ('min_rel_slope_diff', 'Min Relative Slope Difference:', 0.25, float),
            ('min_width_us', 'Min Pulse Width (μs):', 25.0, float),
            ('max_width_us', 'Max Pulse Width (μs):', 100.0, float),
            ('width_fac_detection', 'Width Factor for Detection:', 7.0, float),
            ('duplicate_samples', 'Duplicate Removal Samples:', 5, int),
        ]

        for i, (key, label, default, dtype) in enumerate(detection_params):
            ttk.Label(pulse_frame, text=label).grid(row=i + 1, column=0, sticky=tk.W, pady=2)
            self.param_vars[key] = tk.DoubleVar(value=default) if dtype == float else tk.IntVar(value=default)
            ttk.Entry(pulse_frame, textvariable=self.param_vars[key], width=12).grid(
                row=i + 1, column=1, sticky=tk.W, padx=5)

        ttk.Separator(pulse_frame, orient='vertical').grid(row=0, column=2, rowspan=12, sticky='ns', padx=10)

        # Right column — extraction / filter
        filter_params = [
            ('interp_factor', 'Interpolation Factor:', 3, int),
            ('amplitude_ratio_min', 'Min Amplitude Ratio:', 0.1, float),
            ('amplitude_ratio_max', 'Max Amplitude Ratio:', 1.0, float),
            ('peak_fft_freq_min', 'Min FFT Peak Frequency (Hz):', 500.0, float),
            ('peak_fft_freq_max', 'Max FFT Peak Frequency (Hz):', 10000.0, float),
            ('extraction_window_length_us', 'Waveform Window Length (μs):', 4000.0, float),
            ('extraction_window_factor', 'Waveform Window Factor:', 10.0, float),
            ('search_window', 'Search Window (samples):', 10, int),
        ]

        for i, (key, label, default, dtype) in enumerate(filter_params):
            ttk.Label(pulse_frame, text=label).grid(row=i, column=3, sticky=tk.W, pady=2)
            self.param_vars[key] = tk.DoubleVar(value=default) if dtype == float else tk.IntVar(value=default)
            ttk.Entry(pulse_frame, textvariable=self.param_vars[key], width=12).grid(
                row=i, column=4, sticky=tk.W, padx=5)

        # ===== PROCESSING OPTIONS =====
        options_frame = ttk.LabelFrame(scrollable_frame, text="Processing Options", padding="10")
        options_frame.grid(row=current_row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        current_row += 1

        for i, (key, label, default) in enumerate([
            ('create_plots', 'Create Diagnostic Plots', True),
            ('save_filtered_out', 'Save Filtered-Out Pulses', False),
        ]):
            self.param_vars[key] = tk.BooleanVar(value=default)
            ttk.Checkbutton(options_frame, text=label,
                            variable=self.param_vars[key]).grid(
                row=i, column=0, sticky=tk.W, pady=2)

        # ===== ACTION BUTTONS =====
        button_frame = ttk.Frame(scrollable_frame, padding="10")
        button_frame.grid(row=current_row, column=0, columnspan=3, pady=10)

        ttk.Button(button_frame, text="Start Processing",
                   command=self.on_ok).grid(row=0, column=0, padx=5)
        ttk.Button(button_frame, text="Cancel",
                   command=self.on_cancel).grid(row=0, column=1, padx=5)

        self.result = None

    def browse_folder(self, var_name):
        folder = filedialog.askdirectory(title=f"Select {var_name.replace('_', ' ').title()}")
        if folder:
            self.path_vars[var_name].set(folder)

    def save_config(self):
        filename = filedialog.asksaveasfilename(
            title="Save Configuration",
            defaultextension=".cfg",
            filetypes=[("Config files", "*.cfg"), ("All files", "*.*")]
        )
        if not filename:
            return
        config = configparser.ConfigParser()
        config['Paths'] = {k: v.get() for k, v in self.path_vars.items()}
        config['Parameters'] = {k: str(v.get()) for k, v in self.param_vars.items()}
        with open(filename, 'w') as f:
            config.write(f)
        messagebox.showinfo("Success", f"Configuration saved to:\n{filename}")

    def load_config(self):
        filename = filedialog.askopenfilename(
            title="Load Configuration",
            filetypes=[("Config files", "*.cfg"), ("All files", "*.*")]
        )
        if not filename:
            return
        config = configparser.ConfigParser()
        config.read(filename)
        if 'Paths' in config:
            for key in self.path_vars:
                if key in config['Paths']:
                    self.path_vars[key].set(config['Paths'][key])
        if 'Parameters' in config:
            for key, var in self.param_vars.items():
                if key in config['Parameters']:
                    val = config['Parameters'][key]
                    if isinstance(var, tk.BooleanVar):
                        var.set(val.lower() in ('true', '1', 'yes'))
                    elif isinstance(var, tk.IntVar):
                        var.set(int(float(val)))
                    elif isinstance(var, tk.DoubleVar):
                        var.set(float(val))
                    else:
                        var.set(val)
        messagebox.showinfo("Success", f"Configuration loaded from:\n{filename}")

    def on_ok(self):
        if not self.path_vars['output_path'].get():
            messagebox.showerror("Validation Error", "Output folder path is required")
            return
        self.result = {
            'root_folder': self.path_vars['root_folder'].get(),
            'output_path': self.path_vars['output_path'].get(),
            'parameters': {k: v.get() for k, v in self.param_vars.items()}
        }
        # Auto-save config to output folder
        output_folder = self.path_vars['output_path'].get()
        if output_folder and os.path.isdir(output_folder):
            cfg_path = os.path.join(output_folder, "shuttlebox_config.cfg")
            config = configparser.ConfigParser()
            config['Paths'] = {k: v.get() for k, v in self.path_vars.items()}
            config['Parameters'] = {k: str(v.get()) for k, v in self.param_vars.items()}
            try:
                with open(cfg_path, 'w') as f:
                    config.write(f)
            except Exception:
                pass
        self.parent.quit()
        self.parent.destroy()

    def on_cancel(self):
        self.result = None
        self.parent.quit()
        self.parent.destroy()
