"""Audit availability, without applying quality filters or removing visits.

Definitions reused from build_incoming_saccades_table, inspect_directionness_pairs,
and statistics/*/analyze_*.py. Aggregates require ALL original members' inputs:
this reports incomplete visits, not an instruction to discard them.
"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def main():
    sample = pd.read_csv(HERE / 'visit_sample.csv')
    assert sample.is_valid_trial.eq(True).all()
    assert not any('outlier' in c for c in sample)
    sample['row_id'] = np.arange(len(sample))
    # Restore typed event lists by visit key: CSV renders numpy integers as text.
    visit_keys = ['subject','trial','eye','target','visit']
    originals = pd.read_pickle(ROOT / 'data_snapshot/visits.pkl')
    sample = sample.drop(columns='event').merge(originals[visit_keys+['event']],
        on=visit_keys, how='left', validate='one_to_one')
    eyes = pd.read_pickle(ROOT / 'data_snapshot/eye_movements.pkl')
    eyes = eyes.drop(columns=['is_outlier', 'outlier_reasons'])
    icons = pd.read_pickle(ROOT / 'data_snapshot/icons.pkl')
    keys = ['subject', 'trial', 'eye']
    ordered = eyes.sort_values(keys + ['start_time', 'end_time', 'event'])
    groups = ordered.groupby(keys, sort=False, observed=True)
    lookup = ordered[keys + ['event']].rename(columns={'event':'first_fixation_event'})
    for offset, prefix in [(2, 'between'), (3, 'previous')]:
        for col in ['event_type', 'start_x', 'start_y', 'end_x', 'end_y']:
            lookup[prefix+'_'+col] = groups[col].shift(offset)
    sample = sample.merge(lookup, on=keys+['first_fixation_event'], how='left', validate='many_to_one')
    centers = icons[['subject','trial','icon','x','y']].rename(
        columns={'icon':'target', 'x':'object_x', 'y':'object_y'})
    sample = sample.merge(centers, on=['subject','trial','target'], how='left', validate='many_to_one')
    assert len(sample) == sample.row_id.nunique()
    finite = lambda frame, cols: np.isfinite(frame[cols].to_numpy(dtype=float)).all(axis=1)
    first = sample.first_fixation_event_type.eq('FIXATION').to_numpy()
    incoming = first & sample.incoming_event_type.eq('SACCADE').to_numpy()
    pair = incoming & sample.between_event_type.eq('FIXATION') & sample.previous_event_type.eq('SACCADE')
    members = sample[['row_id']+keys+['event']].explode('event').merge(
        eyes[keys+['event','event_type','x','y','duration']], on=keys+['event'], how='left', validate='many_to_one')
    members['has_fixation'] = members.event_type.eq('FIXATION')
    members['has_position'] = finite(members, ['x','y'])
    members['has_duration'] = finite(members, ['duration'])
    complete = members.groupby('row_id')[['has_fixation','has_position','has_duration']].all().reindex(sample.row_id)
    member_structure = complete.has_fixation.to_numpy() & sample.event.map(len).gt(0).to_numpy()
    center_ok = finite(sample,['object_x','object_y','px2deg'])
    definitions = {}
    def add(name, structure, values, defined=None):
        structure = np.asarray(structure, dtype=bool)
        values = np.asarray(values, dtype=bool)
        defined = np.ones(len(sample),bool) if defined is None else np.asarray(defined,dtype=bool)
        definitions[name] = np.select([~structure, ~values, ~defined],
            ['required_event_or_sequence_absent','missing_or_nonfinite_input','undefined_geometry'], default='available')
    for label, col in [('Incoming amplitude','amplitude'),('Incoming duration','duration'),('Incoming azimuth','azimuth')]:
        add(label, incoming, finite(sample,['incoming_'+col]))
    coordinates = [p+'_'+c for p in ['incoming','previous'] for c in ['start_x','start_y','end_x','end_y']]
    nonzero = np.ones(len(sample),bool)
    for p in ['incoming','previous']:
        nonzero &= np.hypot(sample[p+'_end_x']-sample[p+'_start_x'], sample[p+'_end_y']-sample[p+'_start_y']).gt(0)
    add('Incoming directionness',pair,finite(sample,coordinates),nonzero)
    add('Landing error',first,center_ok & finite(sample,['first_fixation_x','first_fixation_y']))
    for name in ['Minimum object distance','RMS object distance']:
        add(name,member_structure,center_ok & complete.has_position.to_numpy())
    add('Visit duration',np.ones(len(sample),bool),finite(sample,['duration']))
    for name in ['Total fixation time','Mean fixation duration']:
        add(name,member_structure,complete.has_duration.to_numpy())
    add('Fixation count',np.ones(len(sample),bool),finite(sample,['num_fixations']))
    add('First fixation duration',first,finite(sample,['first_fixation_duration']))
    rows=[]
    for group, mask in [('All visits',np.ones(len(sample),bool)),('LWS',sample.is_lws.eq(True)),('TR',sample.is_target_return.eq(True))]:
        for name,status in definitions.items():
            counts=pd.Series(status[np.asarray(mask)]).value_counts()
            n=int(np.sum(mask)); unavailable=n-int(counts.get('available',0))
            rows.append(dict(group=group,feature=name,n_visits=n,
                missing_or_nonfinite_input=int(counts.get('missing_or_nonfinite_input',0)),
                required_event_or_sequence_absent=int(counts.get('required_event_or_sequence_absent',0)),
                undefined_geometry=int(counts.get('undefined_geometry',0)),
                unavailable_total=unavailable,percent_unavailable=100*unavailable/n))
        unavailable=np.column_stack([v!='available' for v in definitions.values()]).any(axis=1)
        rows.append(dict(group=group,feature='Any listed feature',n_visits=int(np.sum(mask)),
                         unavailable_total=int(unavailable[np.asarray(mask)].sum()),
                         percent_unavailable=100*unavailable[np.asarray(mask)].mean()))
        # Directionness will have its own later eligibility check, not a shared filter.
        unavailable_without_directionness = np.column_stack([
            status != 'available' for name, status in definitions.items()
            if name != 'Incoming directionness'
        ]).any(axis=1)
        rows.append(dict(group=group, feature='Any listed feature except directionness',
                         n_visits=int(np.sum(mask)),
                         unavailable_total=int(unavailable_without_directionness[np.asarray(mask)].sum()),
                         percent_unavailable=100*unavailable_without_directionness[np.asarray(mask)].mean()))
    summary=pd.DataFrame(rows)
    summary.to_csv(HERE/'feature_availability_summary.csv',index=False,encoding='utf-8-sig')
    details=sample[keys+['target','visit','is_lws','is_target_return','is_identification']].copy()
    for name,status in definitions.items():
        details[name]=status
    details.to_csv(HERE/'feature_availability_by_visit.csv',index=False,encoding='utf-8-sig')
    print(summary.to_string(index=False))
    print('Fixation-count/list-length mismatches:', int(sample.num_fixations.ne(sample.event.map(len)).sum()))
    print('Visits with nonpositive px2deg:', int(sample.px2deg.le(0).sum()))
    print('Incoming event types:',sample.incoming_event_type.value_counts(dropna=False).to_dict())


if __name__=='__main__':
    main()
