# -*- coding: utf-8 -*-
"""
03_4_Compile_ground_truth.py

Compiles the manual annotations of 03_1_Event_Annotation.py (one complete annotation JSON per round, listed in
annotation_json_files) into a ground-truth table that is independent of the extraction run: one row per
pulse, keyed by the pulse timestamp (site, eod_channel, timestamp), not by event number or p1_idx.
A JSON holds events of several session folders; each event is resolved through the sample CSVs (03_3) to
data_root/<session> (+ /track), so the data can be moved to another drive by changing data_root. Every annotated
event must be in a sample CSV, and a stem must belong to one session folder only.

Per event the annotated fish count N decides which fish are valid: the N corrected fish ids with the most
pulses are valid, all other ids are invalid (stray pulses, split-off fragments: 'minor_fish'), pulses marked
invalid in 03_1 (fish id -2) are 'invalid', unassigned pulses stay -1. Only 'valid' pulses carry a gt_fish.
Events annotated as unclear / noise / ambiguous or without a count are listed in the event table but get
no pulse rows. Where an event appears in several JSONs, the later one in annotation_json_files wins.

Outputs (output_folder):
  ground_truth_pulses.csv  one row per pulse of every included event
  ground_truth_events.csv  one row per annotated event with status and annotation statistics
"""

import glob
import json
import os
import numpy as np
import pandas as pd

data_root = r'D:\Uganda_extractions_intermediate'   # session folders <logger>_<date>, each with a 'track' subfolder
annotation_folder = r'D:\Uganda_ground_truth\annotation_rounds'
# One complete annotation JSON per round (the other JSONs in the round folders are intermediate backups).
# A JSON holds events of several session folders; the folder of each event is taken from the sample CSVs.
annotation_json_files = [
    os.path.join(annotation_folder, 'round_1', 'annotations_round1_merged.json'),
]
sample_csv_pattern = os.path.join(annotation_folder, 'annotation_sample_round*.csv')
output_folder = r'D:\Uganda_ground_truth\compiled'
os.makedirs(output_folder, exist_ok=True)

# events whose largest invalid fish has more than this share of the smallest valid fish's pulses are flagged as a close call
minor_ratio_flag = 0.5
small_fish_pulses = 15
invalid_fish_id = -2   # pulses marked invalid in 03_1 ('i'); -1 = left unassigned by the tracker

sample_parts = [pd.read_csv(f) for f in sorted(glob.glob(sample_csv_pattern))]
sample = pd.concat(sample_parts, ignore_index=True)
sample['session_dir'] = [os.path.basename(os.path.normpath(str(p))) for p in sample['extraction_folder']]
# the annotation JSONs key events by stem only, so a stem must belong to exactly one session folder
if (sample.groupby('base_stem')['session_dir'].nunique() > 1).any():
    raise ValueError("a base_stem occurs in more than one session folder of the sample CSVs")
sample = sample.drop_duplicates('base_stem', keep='last')
sample_row = dict(zip(sample['base_stem'], sample.to_dict('records')))

# one record per event; where an event appears in several JSONs the later one in the list wins
records = {}
for json_file in annotation_json_files:
    with open(json_file) as f:
        data = json.load(f)
    for stem, category in data['annotations'].items():
        if category == 'unannotated':
            continue
        if stem not in sample_row:
            print(f"  {stem}: not in a sample CSV, skipped")
            continue
        if stem in records:
            print(f"  {stem}: annotated again in {os.path.basename(json_file)}, replacing {records[stem]['json_file']}")
        events_folder = os.path.join(data_root, sample_row[stem]['session_dir'])
        records[stem] = {
            'json_file': os.path.basename(json_file),
            'events_folder': events_folder,
            'tracking_folder': os.path.join(events_folder, 'track'),
            'category': category,
            'count': data['fish_counts'].get(stem),
            'fish_corrections': data['fish_corrections'].get(stem, {}),
            'pulse_corrections': data['pulse_corrections'].get(stem, {}),
            'flags': data['event_flags'].get(stem, {}),
        }
print(f"{len(annotation_json_files)} annotation JSON files, {len(records)} annotated events")

event_rows = []
pulse_parts = []
for stem, rec in records.items():
    row = {'base_stem': stem, 'json_file': rec['json_file'], 'category': rec['category'], 'fish_count_annotated': rec['count']}
    for col in ('round', 'system', 'split', 'site', 'session', 'date', 'stratum'):
        row[col] = sample_row[stem][col]
    row['extraction_folder'] = rec['events_folder']
    row['trail_gaps'] = bool(rec['flags'].get('trail_gaps', False))

    if rec['category'] != 'clear_fish':
        row['status'] = 'excluded_' + rec['category']
        event_rows.append(row)
        continue
    if rec['count'] is None:
        row['status'] = 'excluded_no_count'
        event_rows.append(row)
        continue
    if rec['count'] == 'unclear':
        row['status'] = 'excluded_unclear'
        event_rows.append(row)
        continue
    n_fish = int(rec['count'])

    eod_file = os.path.join(rec['events_folder'], f"{stem}_eod_table.csv")
    tracked_file = os.path.join(rec['tracking_folder'], f"{stem}_tracked.csv")
    if not os.path.exists(eod_file) or not os.path.exists(tracked_file):
        row['status'] = 'excluded_missing_table'
        event_rows.append(row)
        continue

    # same matching as 03_1 load_tracking: EOD table pulses, tracker fish_id on (p1_idx, eod_channel), -1 = unassigned
    eod_table = pd.read_csv(eod_file)
    tracked = pd.read_csv(tracked_file, usecols=['p1_idx', 'eod_channel', 'fish_id'])
    tracked = tracked.drop_duplicates(subset=['p1_idx', 'eod_channel'])
    pulses = eod_table.merge(tracked, on=['p1_idx', 'eod_channel'], how='left')
    tracker_ids = pulses['fish_id'].fillna(-1).astype(int).values

    corrected_ids = tracker_ids.copy()
    for keep, absorbed in rec['fish_corrections'].get('merge', []):
        corrected_ids[corrected_ids == absorbed] = keep
    for dropped in rec['fish_corrections'].get('drop', []):
        corrected_ids[corrected_ids == dropped] = -1
    pulse_keys = pulses['p1_idx'].astype(str) + '_' + pulses['eod_channel'].astype(str)
    for i, key in enumerate(pulse_keys.values):
        if key in rec['pulse_corrections']:
            corrected_ids[i] = int(rec['pulse_corrections'][key])

    ids, counts = np.unique(corrected_ids[corrected_ids >= 0], return_counts=True)
    order = np.argsort(-counts, kind='stable')
    ids, counts = ids[order], counts[order]
    row['n_pulses'] = len(pulses)
    row['n_ids_corrected'] = len(ids)
    row['n_ids_tracker'] = len(set(tracker_ids[tracker_ids >= 0]))
    row['n_pulse_corrections'] = len(rec['pulse_corrections'])
    row['share_pulses_changed'] = float(np.mean(corrected_ids != tracker_ids))
    if len(ids) < n_fish:
        row['status'] = 'excluded_count_exceeds_ids'
        event_rows.append(row)
        continue

    valid_ids = ids[:n_fish]
    gt_fish = np.full(len(pulses), -1)
    for rank, fish_id in enumerate(valid_ids):
        gt_fish[corrected_ids == fish_id] = rank
    pulse_status = np.where(gt_fish >= 0, 'valid', np.where(corrected_ids >= 0, 'minor_fish',
                            np.where(corrected_ids == invalid_fish_id, 'invalid', 'unassigned')))

    row['status'] = 'included'
    row['n_valid_pulses'] = int((gt_fish >= 0).sum())
    row['n_minor_pulses'] = int((pulse_status == 'minor_fish').sum())
    row['n_invalid_pulses'] = int((pulse_status == 'invalid').sum())
    row['n_unassigned_pulses'] = int((pulse_status == 'unassigned').sum())
    row['pulses_per_valid_fish'] = ';'.join(str(c) for c in counts[:n_fish])
    row['minor_to_valid_ratio'] = float(counts[n_fish] / counts[n_fish - 1]) if len(ids) > n_fish else 0.0
    row['cutoff_unclear'] = row['minor_to_valid_ratio'] > minor_ratio_flag
    row['count_differs_from_tracker'] = n_fish != row['n_ids_tracker']
    # the tracker prunes fish below min_track_pulses (15), so such a valid fish cannot be recovered by it
    row['small_valid_fish'] = bool(counts[n_fish - 1] < small_fish_pulses)
    event_rows.append(row)

    timestamps = pd.to_datetime(pulses['timestamp'])
    part = pd.DataFrame({
        'base_stem': stem,
        'extraction_folder': row['extraction_folder'],
        'system': row['system'],
        'split': row['split'],
        'session': row['session'],
        'site': row['site'],
        'date': row['date'],
        'timestamp': pulses['timestamp'],
        't_unix': timestamps.values.astype('datetime64[ns]').astype(np.int64) / 1e9,
        'eod_channel': pulses['eod_channel'],
        'p1_idx': pulses['p1_idx'],
        'eod_amplitude': pulses['eod_amplitude'],
        'pulse_location': pulses['pulse_location'] if 'pulse_location' in pulses.columns else np.nan,
        'tracker_fish_id': tracker_ids,
        'corrected_fish_id': corrected_ids,
        'gt_fish': gt_fish,
        'pulse_status': pulse_status,
        'n_fish_annotated': n_fish,
    })
    pulse_parts.append(part)

events_out = pd.DataFrame(event_rows)
events_out.to_csv(os.path.join(output_folder, 'ground_truth_events.csv'), index=False)
pulses_out = pd.concat(pulse_parts, ignore_index=True)
pulses_out.to_csv(os.path.join(output_folder, 'ground_truth_pulses.csv'), index=False)

# a pulse timestamp must be unique within a channel; duplicates would break the join to a later extraction
n_dup = pulses_out.duplicated(['site', 'eod_channel', 't_unix']).sum()
print(f"\nduplicate (site, channel, timestamp) pulses across events: {n_dup}")

print("\nevent status:")
print(events_out['status'].value_counts().to_string())
inc = events_out[events_out['status'] == 'included']
print("\nincluded events per system x annotated fish count:")
print(pd.crosstab(inc['system'], inc['fish_count_annotated']).to_string())
print(f"\nincluded events where the count differs from the tracker's id count: {int(inc['count_differs_from_tracker'].sum())}/{len(inc)}")
print(f"events with a valid fish of < {small_fish_pulses} pulses: {int(inc['small_valid_fish'].sum())}")
print(f"close-call count cut-offs (ratio > {minor_ratio_flag}): {int(inc['cutoff_unclear'].sum())}")
print(f"share of pulses changed relative to the tracker (median / mean over events): {inc['share_pulses_changed'].median():.3f} / {inc['share_pulses_changed'].mean():.3f}")
print("\npulses by status:")
print(pulses_out['pulse_status'].value_counts().to_string())
print(f"\nwritten to {output_folder}")
