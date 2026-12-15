# -*- coding: utf-8 -*-
"""
03_3_Select_annotation_sample.py

Draws the events to annotate for the fish-tracking ground truth (plan 2026-11-06, workstream A2).
Run once per annotation round.

Pool: every <session>/track/tracked_event_summary.csv under `root` (04_1 output of the 2026-11 extraction, one
folder per logger and date). Each event gets a system (JR / LN / PL / SL) and a development/test split from
`session_info`; only the splits in `splits_to_draw` are drawn. A stratum (tracker class x duration tercile, or
'hard') and the paths of the extraction and track folders are added.
Excluded: events drawn in earlier rounds (annotation_sample_round*.csv in `output_folder`; this covers every
annotated event, since only sampled events are annotated).
Within each system x stratum the quota is spread over the sessions in a round-robin over the season
(one event per session per pass, sessions in date order), so every session and both halves of the
season are represented; the RNG is seeded.

Yield report: for the previous rounds the complete annotation JSONs (`annotation_json_files`) are matched to
the sample CSVs and the
counts of verified (clear_fish with a fish count), unclear, noise and not yet annotated events are
printed per system x stratum, so the quotas / criteria of this round can be adjusted below.

Output: annotation_sample_round<k>.csv (system, site, session, date, extraction_folder, track_folder,
event_id, base_stem, stratum, tracker and event statistics). 03_1_Event_Annotation.py loads this file
("Load Sample CSV") and then shows only the sampled events of the opened folder.

Authors: Stefan Mucha with GitHub Copilot
"""

import glob
import json
import os
import re
import numpy as np
import pandas as pd

root = r'D:\Uganda_extractions_intermediate'
output_folder = r'D:\Uganda_ground_truth\annotation_rounds'
round_number = 1
seed = 20261106
# One complete annotation JSON per finished round (the other JSONs in the round folders are intermediate backups);
# used for the yield report. Same list as in 03_4_Compile_ground_truth.py.
annotation_json_files = [
    os.path.join(output_folder, 'round_1', 'annotations_round1_merged.json'),
]
splits_to_draw = ['dev']    # the test sessions stay untouched until the final evaluation

# Session folders of the 2026-11 extraction (<logger>_<date>): site, system and the development/test split
# (split by session, so that fish, electrodes and noise of a session never appear on both sides)
session_info = {
    'L5_20231011': ('Juma_L5', 'JR', 'dev'), 'L5_20231106': ('Juma_L5', 'JR', 'dev'),
    'L6_20231016': ('Juma_L6', 'JR', 'dev'), 'L6_20231125': ('Juma_L6', 'JR', 'test'),
    'L7_20231023': ('LN_L7', 'LN', 'dev'), 'L7_20231106': ('LN_L7', 'LN', 'dev'),
    'L9_20231106': ('LN_L9', 'LN', 'dev'), 'L8_20231023': ('LN_L8', 'LN', 'test'),
    'L3_20231108': ('PL_L3_ground', 'PL', 'dev'), 'L4_20231122': ('PL_L4_surface', 'PL', 'dev'),
    'L10_20231025': ('PL_L10_stream', 'PL', 'dev'), 'L9_20231018': ('PL_L9_stream', 'PL', 'test'),
    'L2_20231011': ('SL_L2_ground', 'SL', 'dev'), 'L2_20231025': ('SL_L2_ground', 'SL', 'dev'),
    'L1_20231101': ('SL_L1_surface', 'SL', 'dev'), 'L1_20231018': ('SL_L1_surface', 'SL', 'test'),
}

# criteria for the clean strata
min_pulses = 100
min_assignment_rate = 0.9
duration_edges_s = [0, 5, 30, np.inf]   # terciles: brief / medium / long
duration_labels = ['brief', 'medium', 'long']

# quota per system and stratum for this round (events with 3 or more tracked fish fall into 'hard':
# they are rarely annotatable; multi-fish events are synthesised from verified 1- and 2-fish events instead)
quota = {
    '1fish_brief': 5, '1fish_medium': 10, '1fish_long': 5,
    '2fish_brief': 8, '2fish_medium': 8, '2fish_long': 8,
    'hard': 6,
}

os.makedirs(output_folder, exist_ok=True)
rng = np.random.default_rng(seed + round_number)


def session_name(extraction_folder):
    return os.path.basename(os.path.normpath(str(extraction_folder))).lower()


def event_key(extraction_folder, stem):
    # annotation JSONs key events by stem; stems repeat between extraction runs and the data may move to another
    # drive, so an event is identified by session folder name plus stem
    return (session_name(extraction_folder), stem)


summary_files = sorted(glob.glob(os.path.join(root, '*_[0-9]*', 'track', 'tracked_event_summary.csv')))
print(f"{len(summary_files)} track folders found under {root}")
pool_parts = []
for f in summary_files:
    track_folder = os.path.dirname(f)
    extraction_folder = os.path.dirname(track_folder)
    session_dir = os.path.basename(extraction_folder)
    if session_dir not in session_info:
        print(f"  {session_dir}: not in session_info, skipped")
        continue
    site, system, split = session_info[session_dir]
    d = pd.read_csv(f)
    if len(d) == 0:
        continue
    d['site'] = site
    d['system'] = system
    d['split'] = split
    d['session'] = site + '_' + session_dir.split('_')[1]
    d['date'] = pd.to_datetime(session_dir.split('_')[1], format='%Y%m%d')
    d['extraction_folder'] = extraction_folder
    d['track_folder'] = track_folder
    pool_parts.append(d)
pool = pd.concat(pool_parts, ignore_index=True)
pool = pool[pool['split'].isin(splits_to_draw)].reset_index(drop=True)
pool['event_id'] = pool['event_id'].astype(int)
print(f"pool ({'/'.join(splits_to_draw)}): {len(pool)} events, {pool['session'].nunique()} sessions, systems {pool['system'].value_counts().to_dict()}")

# base stem of each event (file name prefix of its eod table), needed by the annotation tool;
# one directory listing per extraction folder instead of one glob per event
stem_by_folder_event = {}
for folder in pool['extraction_folder'].unique():
    for name in os.listdir(folder):
        m = re.match(r'(.*_event_(\d+))_eod_table\.csv$', name)
        if m:
            stem_by_folder_event[(folder, int(m.group(2)))] = m.group(1)
pool['base_stem'] = [stem_by_folder_event.get((f, i), '') for f, i in zip(pool['extraction_folder'], pool['event_id'])]
missing = (pool['base_stem'] == '').sum()
if missing:
    print(f"  {missing} events without an eod table in the extraction folder: dropped from the pool")
pool = pool[pool['base_stem'] != ''].reset_index(drop=True)

# strata
pool['duration_class'] = pd.cut(pool['duration_seconds'], bins=duration_edges_s, labels=duration_labels, right=False).astype(str)
clean = (pool['n_eods'] >= min_pulses) & (pool['assignment_rate'] >= min_assignment_rate)
pool['stratum'] = 'hard'
pool.loc[clean & (pool['n_fish_total'] == 1), 'stratum'] = '1fish_' + pool['duration_class']
pool.loc[clean & (pool['n_fish_total'] == 2), 'stratum'] = '2fish_' + pool['duration_class']
print("pool per system x stratum:")
print(pd.crosstab(pool['system'], pool['stratum']).to_string())

# exclusions: earlier rounds, existing annotations
drawn_before = pd.DataFrame(columns=['extraction_folder', 'event_id', 'stratum', 'system', 'base_stem', 'round'])
for f in sorted(glob.glob(os.path.join(output_folder, 'annotation_sample_round*.csv'))):
    k = int(re.search(r'round(\d+)', os.path.basename(f)).group(1))
    if k >= round_number:
        continue
    d = pd.read_csv(f)
    d['round'] = k
    drawn_before = pd.concat([drawn_before, d[drawn_before.columns]], ignore_index=True)
drawn_keys = set(zip([session_name(p) for p in drawn_before['extraction_folder']], drawn_before['event_id'].astype(int)))

annotated = {}   # (session folder, base_stem) -> (category, fish_count)
# an annotation JSON holds events of several session folders; the folder of each event comes from the sample CSVs
folder_of_stem = dict(zip(drawn_before['base_stem'], drawn_before['extraction_folder']))
for f in annotation_json_files:
    with open(f) as fh:
        data = json.load(fh)
    for stem, category in data.get('annotations', {}).items():
        if category == 'unannotated' or stem not in folder_of_stem:
            continue
        annotated[event_key(folder_of_stem[stem], stem)] = (category, data.get('fish_counts', {}).get(stem, ''))
print(f"{len(annotation_json_files)} annotation files, {len(annotated)} annotated events of earlier rounds")

# yield report of the previous rounds
if len(drawn_before):
    drawn_before['status'] = 'not annotated'
    for i, (folder, stem) in enumerate(zip(drawn_before['extraction_folder'], drawn_before['base_stem'])):
        key = event_key(folder, stem)
        if key in annotated:
            category, count = annotated[key]
            if category == 'clear_fish' and str(count) not in ('', 'unclear', 'None'):
                drawn_before.loc[i, 'status'] = f'verified_{count}fish'
            elif category == 'clear_fish':
                drawn_before.loc[i, 'status'] = 'unclear count'
            else:
                drawn_before.loc[i, 'status'] = category
    print("\nyield of the previous rounds (system x stratum x status):")
    print(pd.crosstab([drawn_before['system'], drawn_before['stratum']], drawn_before['status']).to_string())
    verified = drawn_before[drawn_before['status'].str.startswith('verified')]
    print("verified fish counts per system:")
    print(pd.crosstab(verified['system'], verified['status']).to_string())

eligible = pool[[(session_name(e), i) not in drawn_keys for e, i in zip(pool['extraction_folder'], pool['event_id'])]]
eligible = eligible[[event_key(e, s) not in annotated for e, s in zip(eligible['extraction_folder'], eligible['base_stem'])]].reset_index(drop=True)
print(f"\neligible after exclusions: {len(eligible)}")

# draw: per system x stratum, round-robin over sessions in date order
drawn = []
for system in sorted(eligible['system'].unique()):
    for stratum, n_wanted in quota.items():
        cand = eligible[(eligible['system'] == system) & (eligible['stratum'] == stratum)]
        sessions = cand.groupby('session')['date'].first().sort_values().index.tolist()
        per_session = {s: cand[cand['session'] == s].sample(frac=1, random_state=rng.integers(1e9)) for s in sessions}
        pointers = {s: 0 for s in sessions}
        picked = []
        while len(picked) < n_wanted and any(pointers[s] < len(per_session[s]) for s in sessions):
            for s in sessions:
                if len(picked) >= n_wanted:
                    break
                if pointers[s] < len(per_session[s]):
                    picked.append(per_session[s].iloc[pointers[s]])
                    pointers[s] += 1
        if len(picked) < n_wanted:
            print(f"  {system} {stratum}: only {len(picked)} of {n_wanted} available")
        drawn.extend(picked)
sample = pd.DataFrame(drawn)
sample['round'] = round_number
columns = ['round', 'system', 'split', 'site', 'session', 'date', 'extraction_folder', 'track_folder', 'event_id', 'base_stem', 'stratum',
           'n_fish_total', 'assignment_rate', 'duration_seconds', 'n_eods', 'n_channels', 'mean_ipi_seconds', 'ipi_cv', 'max_amplitude']
sample = sample[columns].sort_values(['system', 'session', 'event_id']).reset_index(drop=True)
out_file = os.path.join(output_folder, f'annotation_sample_round{round_number}.csv')
sample.to_csv(out_file, index=False)
print(f"\nround {round_number}: {len(sample)} events written to {out_file}")
print(pd.crosstab(sample['system'], sample['stratum']).to_string())
print("sessions per system:", sample.groupby('system')['session'].nunique().to_dict())
