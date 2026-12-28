# -*- coding: utf-8 -*-
"""
04_6_Evaluate_tracking.py

Scores a tracker output against the manual ground truth (03_4_Compile_ground_truth.py).

For every included ground-truth event the tracked pulses of the same session and time span are loaded from
data_root/<session>/<track_subfolder>/*_tracked.csv and matched one-to-one to the ground-truth pulses by time
(match_tolerance_s, on any channel; the same channel and a similar amplitude decide between pulses at the same
time), not by event number or channel, so re-extracted or re-tracked data can be scored against the
same ground truth. A predicted fish is (tracked event, fish_id). Only 'valid' ground-truth pulses are scored;
unassigned, minor-fish and invalid pulses are ignored, except for the predicted fish count, which counts
every predicted fish that holds a pulse of the event. A valid pulse without a tracked pulse (lost in a
re-extraction, see match_rate) counts as unassigned.

Per event:
  count_correct     predicted fish count == annotated fish count
  purity            share of the assigned valid pulses that belong to the majority true fish of their predicted fish
  completeness      share of the valid pulses that lie in the largest predicted fish of their true fish
  idf1              identity F1: true and predicted fish are paired one-to-one (maximum overlap); 2 x paired
                    pulses / (valid pulses + assigned valid pulses). 1 only without splits, mixes and unassigned pulses
  ari               adjusted Rand index on the assigned valid pulses (0 for a split single fish)
  split             a true fish is spread over >= 2 predicted fish (each with >= fragment_min_share of its pulses)
  mixed             a predicted fish (>= mixed_min_pulses) holds >= mixed_min_share pulses of a second true fish
  perfect           count_correct and idf1 >= perfect_idf1
Pulse level: a valid pulse is correct if it lies in the predicted fish paired with its true fish; reported per
amplitude tier (amplitude relative to the detection threshold of the session).

The annotation sample is stratified (2-fish events are over-represented), so the overall numbers are sample
means, not estimates for all events; unclear events have no ground truth and are not scored.

Outputs (output_folder): scores_events.csv, scores_summary.csv, scores_amplitude_tiers.csv, run_info.json
"""

import datetime as dt
import json
import os
import re
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

data_root = r'D:\Uganda_extractions_intermediate'    # session folders <logger>_<date>
ground_truth_folder = r'D:\Uganda_ground_truth\compiled'
track_subfolder = 'track'                            # tracker output inside each session folder
run_label = 'baseline_04_1'                          # name of the scored tracker run
output_folder = os.path.join(r'D:\Uganda_ground_truth\scores', run_label)
splits_to_score = ['dev']                            # 'test' only for the final evaluation

match_tolerance_s = 0.001        # a tracked pulse within this time is the same pulse
channel_tiebreak_s = 2e-4        # a different channel weighs like this time difference (two fish pulsing at the same time)
amplitude_tiebreak_s = 1e-4      # one log unit of amplitude difference weighs like this time difference
fragment_min_share = 0.05        # a predicted fish counts as a fragment of a true fish from this share of its pulses
mixed_min_share = 0.05
mixed_min_pulses = 15
perfect_idf1 = 0.99
amplitude_tier_edges = [0, 2, 4, np.inf]             # pulse amplitude / detection threshold (thresh) of the session
amplitude_tier_labels = ['weak (< 2x thresh)', 'medium (2-4x)', 'strong (> 4x)']

os.makedirs(output_folder, exist_ok=True)

gt_events = pd.read_csv(os.path.join(ground_truth_folder, 'ground_truth_events.csv'))
gt_pulses = pd.read_csv(os.path.join(ground_truth_folder, 'ground_truth_pulses.csv'))
gt_events = gt_events[(gt_events['status'] == 'included') & gt_events['split'].isin(splits_to_score)].reset_index(drop=True)
n_unclear = int((pd.read_csv(os.path.join(ground_truth_folder, 'ground_truth_events.csv'))['status'] != 'included').sum())
gt_pulses['session_dir'] = [os.path.basename(os.path.normpath(p)) for p in gt_pulses['extraction_folder']]
gt_events['session_dir'] = [os.path.basename(os.path.normpath(p)) for p in gt_events['extraction_folder']]
print(f"{len(gt_events)} ground-truth events ({'/'.join(splits_to_score)}); {n_unclear} annotated events without ground truth (unclear) are not scored")

# tracker output per session: event time spans, file stems, detection threshold
session_events = {}
session_stems = {}
session_thresh = {}
for session_dir in sorted(gt_events['session_dir'].unique()):
    track_folder = os.path.join(data_root, session_dir, track_subfolder)
    summary = pd.read_csv(os.path.join(track_folder, 'tracked_event_summary.csv'), usecols=['event_id', 'eod_start_time', 'eod_end_time'])
    summary['t_start'] = pd.to_datetime(summary['eod_start_time']).values.astype('datetime64[ns]').astype(np.int64) / 1e9
    summary['t_end'] = pd.to_datetime(summary['eod_end_time']).values.astype('datetime64[ns]').astype(np.int64) / 1e9
    session_events[session_dir] = summary
    stems = {}
    for name in os.listdir(track_folder):
        m = re.match(r'(.*_event_(\d+))_tracked\.csv$', name)
        if m:
            stems[int(m.group(2))] = m.group(1)
    session_stems[session_dir] = stems
    session_thresh[session_dir] = float(pd.read_csv(os.path.join(data_root, session_dir, 'analysis_parameters.csv'))['thresh'].iloc[0])

event_rows = []
tier_rows = []
for _, ev in gt_events.iterrows():
    session_dir = ev['session_dir']
    gt = gt_pulses[(gt_pulses['session_dir'] == session_dir) & (gt_pulses['base_stem'] == ev['base_stem'])].reset_index(drop=True)
    gt_t = gt['t_unix'].values
    gt_ch = gt['eod_channel'].values
    valid = (gt['pulse_status'] == 'valid').values
    true_fish = gt['gt_fish'].values

    # tracked events of the session that overlap the time span of this event
    summary = session_events[session_dir]
    overlap = summary[(summary['t_start'] <= gt_t.max() + match_tolerance_s) & (summary['t_end'] >= gt_t.min() - match_tolerance_s)]
    tracked_parts = []
    for event_id in overlap['event_id'].astype(int):
        if event_id not in session_stems[session_dir]:
            continue
        part = pd.read_csv(os.path.join(data_root, session_dir, track_subfolder, session_stems[session_dir][event_id] + '_tracked.csv'),
                           usecols=['timestamp', 'eod_channel', 'eod_amplitude', 'fish_id'])
        part['pred'] = np.where(part['fish_id'] >= 0, event_id * 1000 + part['fish_id'], -1)   # predicted fish = (tracked event, fish_id)
        tracked_parts.append(part)

    # match the ground-truth pulses one-to-one to tracked pulses within the time tolerance, on any channel
    # (a re-extraction can assign a pulse to another electrode pair); pairs are taken in order of time difference,
    # the same channel and a similar amplitude decide between pulses at (nearly) the same time
    matched = np.zeros(len(gt), dtype=bool)
    pred = np.full(len(gt), -1, dtype=np.int64)
    same_channel = np.zeros(len(gt), dtype=bool)
    if len(tracked_parts) > 0:
        tracked = pd.concat(tracked_parts, ignore_index=True)
        tracked['t_unix'] = pd.to_datetime(tracked['timestamp']).values.astype('datetime64[ns]').astype(np.int64) / 1e9
        tracked = tracked.sort_values('t_unix')
        tr_t = tracked['t_unix'].values
        tr_ch = tracked['eod_channel'].values
        tr_amp = tracked['eod_amplitude'].values
        tr_pred = tracked['pred'].values
        gt_amp = gt['eod_amplitude'].values
        first = np.searchsorted(tr_t, gt_t - match_tolerance_s, side='left')
        last = np.searchsorted(tr_t, gt_t + match_tolerance_s, side='right')
        pair_gt = np.repeat(np.arange(len(gt)), last - first)
        pair_tr = np.concatenate([np.arange(a, b) for a, b in zip(first, last)]) if len(pair_gt) > 0 else np.array([], dtype=int)
        cost = (np.abs(tr_t[pair_tr] - gt_t[pair_gt]) + channel_tiebreak_s * (tr_ch[pair_tr] != gt_ch[pair_gt])
                + amplitude_tiebreak_s * np.abs(np.log(tr_amp[pair_tr] / gt_amp[pair_gt])))
        tracked_used = np.zeros(len(tr_t), dtype=bool)
        for k in np.argsort(cost, kind='stable'):
            if matched[pair_gt[k]] or tracked_used[pair_tr[k]]:
                continue
            matched[pair_gt[k]] = True
            tracked_used[pair_tr[k]] = True
            pred[pair_gt[k]] = tr_pred[pair_tr[k]]
            same_channel[pair_gt[k]] = tr_ch[pair_tr[k]] == gt_ch[pair_gt[k]]

    n_true = int(ev['fish_count_annotated'])
    n_pred = len(set(pred[pred >= 0]))                 # every predicted fish that holds a pulse of the event
    n_valid = int(valid.sum())
    scored = valid & (pred >= 0)
    n_assigned = int(scored.sum())

    # contingency of true fish x predicted fish on the assigned valid pulses
    true_labels = np.arange(n_true)
    pred_labels = np.unique(pred[scored])
    contingency = np.zeros((n_true, len(pred_labels)), dtype=int)
    for i, f in enumerate(true_labels):
        for j, p in enumerate(pred_labels):
            contingency[i, j] = int(np.sum(scored & (true_fish == f) & (pred == p)))

    correct = np.zeros(len(gt), dtype=bool)
    if n_assigned > 0:
        purity = contingency.max(axis=0).sum() / n_assigned
        completeness = contingency.max(axis=1).sum() / n_valid
        pair_true, pair_pred = linear_sum_assignment(-contingency)
        paired_pulses = int(contingency[pair_true, pair_pred].sum())
        idf1 = 2 * paired_pulses / (n_valid + n_assigned)
        ari = adjusted_rand_score(true_fish[scored], pred[scored]) if n_assigned > 1 else np.nan
        for i, j in zip(pair_true, pair_pred):
            correct |= scored & (true_fish == true_labels[i]) & (pred == pred_labels[j])
        fish_sizes = contingency.sum(axis=1)
        fragments = [(contingency[i] >= max(fragment_min_share * fish_sizes[i], 1)).sum() for i in range(n_true)]
        max_fragments = int(max(fragments))
        group_sizes = contingency.sum(axis=0)
        second_fish = np.sort(contingency, axis=0)[-2] if n_true > 1 else np.zeros(len(pred_labels), dtype=int)
        mixed = bool(np.any((group_sizes >= mixed_min_pulses) & (second_fish >= mixed_min_share * group_sizes) & (second_fish > 0)))
    else:
        purity, completeness, idf1, ari, max_fragments, mixed = np.nan, 0.0, 0.0, np.nan, 0, False

    row = {
        'system': ev['system'], 'session': ev['session'], 'session_dir': session_dir, 'dataset_split': ev['split'], 'stratum': ev['stratum'],
        'base_stem': ev['base_stem'], 'n_fish_annotated': n_true, 'n_fish_predicted': n_pred, 'count_correct': n_pred == n_true,
        'n_valid_pulses': n_valid, 'match_rate': float(matched[valid].mean()), 'same_channel_rate': float(same_channel[valid].mean()), 'assigned_rate': n_assigned / n_valid,
        'purity': purity, 'completeness': completeness, 'idf1': idf1, 'ari': ari,
        'max_fragments': max_fragments, 'split': max_fragments >= 2, 'mixed': mixed,
        'pulse_accuracy': float(correct[valid].mean()), 'n_correct_pulses': int(correct[valid].sum()),
        'n_tracked_events': len(tracked_parts),
    }
    row['perfect'] = bool(row['count_correct'] and idf1 >= perfect_idf1)
    event_rows.append(row)

    amplitude_ratio = gt['eod_amplitude'].values / session_thresh[session_dir]
    tier = np.digitize(amplitude_ratio, amplitude_tier_edges[1:-1])
    for k, label in enumerate(amplitude_tier_labels):
        in_tier = valid & (tier == k)
        tier_rows.append({'system': ev['system'], 'base_stem': ev['base_stem'], 'n_fish_annotated': n_true, 'tier': label,
                          'n_valid_pulses': int(in_tier.sum()), 'n_correct_pulses': int((correct & in_tier).sum()),
                          'n_unassigned_pulses': int((in_tier & (pred < 0)).sum())})

scores = pd.DataFrame(event_rows)
scores.to_csv(os.path.join(output_folder, 'scores_events.csv'), index=False)

# summaries: sample means over events, plus the pulse-weighted accuracy
scores['fish_class'] = np.where(scores['n_fish_annotated'] >= 3, '3+ fish', scores['n_fish_annotated'].astype(str) + ' fish')
scores['all'] = 'all'
summary_parts = []
for grouping in ['all', 'system', 'fish_class', 'stratum']:
    for group, g in scores.groupby(grouping):
        summary_parts.append({
            'grouping': grouping, 'group': group, 'n_events': len(g), 'n_valid_pulses': int(g['n_valid_pulses'].sum()),
            'count_accuracy': g['count_correct'].mean(), 'perfect': g['perfect'].mean(),
            'split': g['split'].mean(), 'mixed': g['mixed'].mean(),
            'idf1_mean': g['idf1'].mean(), 'idf1_median': g['idf1'].median(),
            'purity_mean': g['purity'].mean(), 'completeness_mean': g['completeness'].mean(), 'ari_mean': g['ari'].mean(),
            'pulse_accuracy': g['n_correct_pulses'].sum() / g['n_valid_pulses'].sum(),
            'assigned_rate': (g['assigned_rate'] * g['n_valid_pulses']).sum() / g['n_valid_pulses'].sum(),
            'match_rate': (g['match_rate'] * g['n_valid_pulses']).sum() / g['n_valid_pulses'].sum(),
            'same_channel_rate': (g['same_channel_rate'] * g['n_valid_pulses']).sum() / g['n_valid_pulses'].sum(),
        })
summary = pd.DataFrame(summary_parts)
summary.to_csv(os.path.join(output_folder, 'scores_summary.csv'), index=False)

tiers = pd.DataFrame(tier_rows)
tier_parts = []
for system_label, t in [('all', tiers)] + list(tiers.groupby('system')):
    for label in amplitude_tier_labels:
        g = t[t['tier'] == label]
        n = int(g['n_valid_pulses'].sum())
        tier_parts.append({'system': system_label, 'tier': label, 'n_valid_pulses': n,
                           'pulse_accuracy': g['n_correct_pulses'].sum() / n if n > 0 else np.nan,
                           'unassigned': g['n_unassigned_pulses'].sum() / n if n > 0 else np.nan})
tier_summary = pd.DataFrame(tier_parts)
tier_summary.to_csv(os.path.join(output_folder, 'scores_amplitude_tiers.csv'), index=False)

with open(os.path.join(output_folder, 'run_info.json'), 'w') as f:
    json.dump({'run_label': run_label, 'data_root': data_root, 'track_subfolder': track_subfolder, 'ground_truth_folder': ground_truth_folder,
               'splits_to_score': splits_to_score, 'match_tolerance_s': match_tolerance_s, 'channel_tiebreak_s': channel_tiebreak_s, 'amplitude_tiebreak_s': amplitude_tiebreak_s, 'fragment_min_share': fragment_min_share,
               'mixed_min_share': mixed_min_share, 'mixed_min_pulses': mixed_min_pulses, 'perfect_idf1': perfect_idf1,
               'amplitude_tier_edges': [str(e) for e in amplitude_tier_edges], 'n_events': len(scores), 'date': dt.datetime.now().isoformat()}, f, indent=2)

pd.set_option('display.width', 250)
print(f"\nrun '{run_label}' ({track_subfolder}): {len(scores)} events, {int(scores['n_valid_pulses'].sum())} valid pulses, "
      f"pulses matched {summary.loc[0, 'match_rate']:.4f} (on the same channel {summary.loc[0, 'same_channel_rate']:.4f})")
columns = ['group', 'n_events', 'count_accuracy', 'perfect', 'split', 'mixed', 'idf1_mean', 'purity_mean', 'completeness_mean', 'pulse_accuracy', 'assigned_rate']
for grouping in ['all', 'system', 'fish_class', 'stratum']:
    print(f"\nby {grouping}:")
    print(summary[summary['grouping'] == grouping][columns].round(3).to_string(index=False))
print("\npulse accuracy by amplitude tier:")
print(tier_summary.round(3).to_string(index=False))
print("\npredicted vs annotated fish count:")
print(pd.crosstab(scores['n_fish_predicted'], scores['n_fish_annotated'], rownames=['predicted'], colnames=['annotated']).to_string())
print(f"\nwritten to {output_folder}")
