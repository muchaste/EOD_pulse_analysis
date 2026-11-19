# EOD_pulse_analysis
Analysis pipeline for extraction and analysis of pulse-type electric organ discharges from recordings

## Installation

1. Install [Miniforge](https://conda-forge.org/download/) for your operating system
   (Windows, macOS, or Linux). It is a lightweight, open-source Conda
   distribution.
2. Open a terminal in the downloaded or cloned repository folder and create the
   environment:

   ```sh
   conda env create -f environment.yaml
   conda activate eod-pulse-analysis
   ```

3. Run a pipeline script with the environment active. For example:

   ```sh
   python Uganda_2023_eodlogger/02_3_Pulse_extraction_field.py
   ```

   Run scripts from the repository root so they can find the shared modules.
   The pipeline uses graphical dialogs, so run it in a desktop session.
   Activate the environment again in each new terminal before running scripts.

## Layout
- `pulse_functions.py`, `parameter_gui.py`: shared library and parameter GUIs (detection, extraction, events, plots, tracking helpers).
- `Uganda_2023_eodlogger/`: pipeline for weakly electric fish (multiphasic pulses, differential channels): gain correction, extraction (`02_*`), event annotation, fish tracking and tuning (`04_*`), waveform clustering (`06_*`). Master copy of the extraction scripts.
- `Suriname_2024_eodlogger/`: electric eel (monophasic, envelope detection) extraction, event subsetting and dataset README. Finished; frozen.
- `Helpers/`, `lab/`, `Pre_AI_code/`: helper tools, lab-specific scripts, legacy code.
- `.github/`: instructions and handoff notes (`.github/handoff/HANDOFF.md`); not tracked by git.
