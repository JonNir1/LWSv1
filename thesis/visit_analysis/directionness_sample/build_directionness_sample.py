"""Build visit-level directionness eligibility from current MAIN samples.

Sequence and geometry rules adapted from scripts/inspect_directionness_pairs.py.
No legacy is_outlier filtering, no event deduplication, no new outlier thresholds.
The three preceding events are consecutive rows, without skipping any event.
180 degrees will mean straight continuation; 0 degrees will mean reversal.
This stage saves inputs only, without computing angles or statistical tests.
"""
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
KEYS = ['subject', 'trial', 'eye']


def main():
    targets = pd.read_csv(BASE.parent/'visit_sample_main_duration_count_amplitude_filtered.csv', float_precision='round_trip')
    dis = pd.read_csv(BASE.parent/'dis_sample'/'dis_visit_sample_main_filtered.csv', float_precision='round_trip')
    assert targets.is_valid_trial.all() and dis.is_valid_trial.all()
    assert not (targets.is_lws & targets.is_target_return).any()
    columns = KEYS + ['visit', 'first_fixation_event', 'incoming_event']
    frames = []
    for group, flag in [('LWS', 'is_lws'), ('TR', 'is_target_return')]:
        part = targets.loc[targets[flag], columns+['target']].rename(columns={'target':'object'})
        frames.append(part.assign(group=group, source='target_MAIN', overlaps_target_visit=False,
                                  included_in_sensitivity=True))
    part = dis[columns+['object', 'overlaps_target_visit']].copy()
    part['included_in_sensitivity'] = ~part.overlaps_target_visit
    frames.append(part.assign(group='DIS', source='DIS_MAIN'))
    visits = pd.concat(frames, ignore_index=True)
    visit_keys = KEYS+['source', 'object', 'visit']
    assert not visits.duplicated(visit_keys).any()
    # Keep all event types when constructing the sequence; blinks break it.
    events = pd.read_pickle(BASE.parents[1]/'data_snapshot/eye_movements.pkl')
    fields = ['event', 'event_type', 'start_time', 'end_time',
              'start_x', 'start_y', 'end_x', 'end_y', 'azimuth']
    events = events[KEYS+fields].sort_values(KEYS+['start_time', 'end_time', 'event'])
    assert not events.duplicated(KEYS+['event']).any()
    lookup = events[KEYS+fields].rename(columns={c:'first_fixation_'+c for c in fields})
    grouped = events.groupby(KEYS, sort=False, observed=True)
    for offset, prefix in [(1,'incoming'), (2,'between'), (3,'previous')]:
        shifted = grouped[fields].shift(offset)
        for field in fields:
            lookup[prefix+'_'+field] = shifted[field]
    visits = visits.rename(columns={'incoming_event':'sample_incoming_event'})
    data = visits.merge(lookup, on=KEYS+['first_fixation_event'], how='left', validate='many_to_one')
    assert len(data) == len(visits)
    assert data.incoming_event.eq(data.sample_incoming_event).all()
    data = data.drop(columns='sample_incoming_event')
    checks = [('first event is not fixation', data.first_fixation_event_type.eq('FIXATION')),
              ('incoming event is not saccade', data.incoming_event_type.eq('SACCADE')),
              ('intervening event is not fixation', data.between_event_type.eq('FIXATION')),
              ('earlier event is not saccade', data.previous_event_type.eq('SACCADE'))]
    # Full non-overlapping chronology, including incoming -> first fixation.
    times = ['previous_start_time','previous_end_time','between_start_time','between_end_time',
             'incoming_start_time','incoming_end_time','first_fixation_start_time','first_fixation_end_time']
    t = data[times].to_numpy(float)
    chronology = np.isfinite(t).all(axis=1) & (np.diff(t,axis=1)>=0).all(axis=1)
    checks.append(('missing or invalid chronology', pd.Series(chronology,index=data.index)))
    coords = [p+'_'+c for p in ['previous','incoming'] for c in ['start_x','start_y','end_x','end_y']]
    checks.append(('missing or nonfinite saccade coordinates',
                   pd.Series(np.isfinite(data[coords].to_numpy(float)).all(axis=1),index=data.index)))
    for prefix in ['previous','incoming']:
        data[prefix+'_dx'] = data[prefix+'_end_x']-data[prefix+'_start_x']
        data[prefix+'_dy'] = data[prefix+'_end_y']-data[prefix+'_start_y']
        checks.append(('zero-length '+prefix+' vector', np.hypot(data[prefix+'_dx'],data[prefix+'_dy']).gt(0)))
    data['exclusion_reason'] = 'included'
    remaining = pd.Series(True,index=data.index)
    for reason, passes in checks:
        passes = passes.fillna(False)
        data.loc[remaining & ~passes,'exclusion_reason'] = reason
        remaining &= passes
    data['included'] = remaining
    sample = data.loc[remaining].drop(columns=['included','exclusion_reason']).copy()
    assert not any('outlier' in c for c in sample)
    assert not sample.duplicated(visit_keys).any()
    sample.to_csv(BASE/'directionness_visit_sample.csv',index=False)
    audit = data[visit_keys+['group','first_fixation_event','included_in_sensitivity','included','exclusion_reason']]
    audit.to_csv(BASE/'directionness_eligibility_by_visit.csv',index=False)
    rows=[]
    for variant, mask in [('main',pd.Series(True,index=data.index)),
                          ('sensitivity_no_target_overlap',data.included_in_sensitivity)]:
        for group in ['LWS','TR','DIS']:
            part = data.loc[mask & data.group.eq(group)]
            kept = part.included.sum()
            rows.append(dict(variant=variant,group=group,n_before=len(part),n_included=kept,
                             n_excluded=len(part)-kept,percent_excluded=100*(1-kept/len(part))))
    summary=pd.DataFrame(rows)
    summary.to_csv(BASE/'directionness_eligibility_summary.csv',index=False)
    # Verify sensitivity membership against the separately saved DIS sample.
    sensitivity=pd.read_csv(BASE.parent/'dis_sample'/'dis_visit_sample_sensitivity_no_target_overlap.csv',usecols=KEYS+['object','visit'])
    expected=pd.MultiIndex.from_frame(sensitivity)
    observed=pd.MultiIndex.from_frame(dis.loc[~dis.overlaps_target_visit,KEYS+['object','visit']])
    assert set(expected)==set(observed)
    counts=sample.groupby(['subject','group']).size().unstack(fill_value=0)
    assert counts.gt(0).all().all()
    print(summary.to_string(index=False))
    print(pd.crosstab(data.exclusion_reason,data.group).to_string())
    print('Subjects with all groups:',len(counts))


if __name__=='__main__':
    main()
