"""Read-only source audit of response timing; no sample exclusions or feature tests."""
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
KEY = ['subject', 'trial', 'eye', 'target', 'visit']
EYE = ['subject', 'trial', 'eye']

def source_timing_data():
    """Reconstruct timing directly from frozen sources, not the retired candidate table."""
    original=pd.read_pickle(ROOT/'data_snapshot/visits.pkl')
    data=original.loc[original.is_identification,KEY+['event','start_time','end_time','duration','num_fixations']].copy()
    data=data.rename(columns={'start_time':'visit_start_time_ms','end_time':'visit_end_time_ms','duration':'visit_duration_ms'})
    data['first_fixation_event']=data.pop('event').str[0]
    metadata=pd.read_pickle(ROOT/'data_snapshot/metadata.pkl')
    data=data.merge(metadata[['subject','trial','is_valid_trial']],on=['subject','trial'],validate='many_to_one')
    main=pd.read_csv(BASE/'identification_visits_main.csv')
    data['in_existing_main']=pd.MultiIndex.from_frame(data[KEY]).isin(pd.MultiIndex.from_frame(main[KEY]))
    eyes=pd.read_pickle(ROOT/'data_snapshot/eye_movements.pkl').sort_values(EYE+['start_time','end_time','event'])
    fields=['event','event_type','start_time','end_time','start_x','start_y','end_x','end_y']
    lookup=eyes[EYE+fields].rename(columns={c:'first_fixation_'+c for c in fields})
    grouped=eyes.groupby(EYE,sort=False,observed=True)
    for offset,prefix in [(1,'incoming'),(2,'between'),(3,'previous')]:
        for c in fields:lookup[prefix+'_'+c]=grouped[c].shift(offset)
    data=data.merge(lookup,on=EYE+['first_fixation_event'],validate='many_to_one')
    responses=pd.read_pickle(ROOT/'data_snapshot/identifications.pkl')
    responses=responses.loc[np.isfinite(responses.time)]
    hits=responses.loc[responses.identification_category.eq('hit'),['subject','trial','target','time']].rename(columns={'time':'hit_time_ms'})
    data=data.merge(hits,on=['subject','trial','target'],validate='many_to_one')
    times=[p+'_'+b+'_time' for p in ['previous','between','incoming','first_fixation'] for b in ['start','end']]
    t=data[times].to_numpy(float)
    eligible=(data.previous_event_type.eq('SACCADE')&data.between_event_type.eq('FIXATION')&data.incoming_event_type.eq('SACCADE')&np.isfinite(t).all(axis=1)&(np.diff(t,axis=1)>=0).all(axis=1))
    for prefix in ['previous','incoming']:
        coords=data[[prefix+'_'+c for c in ['start_x','start_y','end_x','end_y']]].to_numpy(float)
        eligible &= np.isfinite(coords).all(axis=1)&(np.hypot(coords[:,2]-coords[:,0],coords[:,3]-coords[:,1])>0)
    # Only availability is used by this timing audit; no angle is calculated.
    data['incoming_directionness_deg']=np.where(eligible,0.,np.nan)
    response_groups=dict(tuple(responses.groupby(['subject','trial'])))
    data['other_response_times_ms']=''
    for prefix in ['incoming','first_fixation']:
        data['hit_overlaps_'+prefix]=data.hit_time_ms.between(data[prefix+'_start_time'],data[prefix+'_end_time'])
        data['other_response_overlaps_'+prefix]=False
    for row in data.itertuples():
        r=response_groups[(row.subject,row.trial)]
        other=r.loc[~(r.target.eq(row.target)&r.identification_category.eq('hit'))]
        data.at[row.Index,'other_response_times_ms']=';'.join(other.time.map(str))
        for prefix in ['incoming','first_fixation']:
            data.at[row.Index,'other_response_overlaps_'+prefix]=other.time.between(getattr(row,prefix+'_start_time'),getattr(row,prefix+'_end_time')).any()
    return data.sort_values(KEY).reset_index(drop=True)

def main():
    data = source_timing_data()
    original = pd.read_pickle(ROOT/'data_snapshot/visits.pkl')
    eyes = pd.read_pickle(ROOT/'data_snapshot/eye_movements.pkl')
    responses = pd.read_pickle(ROOT/'data_snapshot/identifications.pkl')
    metadata = pd.read_pickle(ROOT/'data_snapshot/metadata.pkl')
    main_sample = pd.read_csv(BASE.parent/'visit_sample_main_duration_count_amplitude_filtered.csv')
    assert not data.duplicated(KEY).any()
    assert len(data) == int(original.is_identification.sum())
    main_keys = pd.MultiIndex.from_frame(main_sample.loc[main_sample.is_identification, KEY])
    assert np.array_equal(pd.MultiIndex.from_frame(data[KEY]).isin(main_keys), data.in_existing_main)
    hits = responses.loc[responses.identification_category.eq('hit'), ['subject','trial','target','time']]
    checked = data.merge(hits, on=['subject','trial','target'], validate='many_to_one')
    np.testing.assert_allclose(checked.hit_time_ms, checked.time)
    # Independently confirm the common clock using the trial end anchor.
    clock = eyes.merge(metadata[['subject','trial','duration']], on=['subject','trial'], suffixes=('','_trial'), validate='many_to_one')
    np.testing.assert_allclose(clock.end_time+clock.to_trial_end, clock.duration_trial, atol=1e-6, rtol=0)
    r = responses.loc[np.isfinite(responses.time)].merge(metadata[['subject','trial','duration']], on=['subject','trial'], validate='many_to_one')
    np.testing.assert_allclose(r.time+r.to_trial_end, r.duration, atol=1e-6, rtol=0)
    members = original.loc[original.is_identification, KEY+['event']].explode('event')
    members = members.merge(eyes[EYE+['event','event_type','start_time','end_time']], on=EYE+['event'], validate='many_to_one')
    assert members.event_type.eq('FIXATION').all()
    members = members.sort_values(KEY+['start_time','end_time','event'])
    members['fixation_number'] = members.groupby(KEY).cumcount()+1
    groups = {key: frame for key, frame in members.groupby(KEY)}
    rows = []
    for row in data.itertuples(index=False):
        f = groups[tuple(getattr(row,k) for k in KEY)]
        t = row.hit_time_ms
        assert f.iloc[0].event == row.first_fixation_event
        np.testing.assert_allclose([f.start_time.min(),f.end_time.max()], [row.visit_start_time_ms,row.visit_end_time_ms])
        assert row.visit_start_time_ms <= t <= row.visit_end_time_ms
        overlaps = f.loc[(f.start_time<=t)&(t<=f.end_time)]
        number = int(overlaps.fixation_number.iloc[0]) if len(overlaps) else 0
        stage = 'first_fixation' if number==1 else ('later_fixation' if number>1 else 'between_member_fixations')
        out = {k:getattr(row,k) for k in KEY}
        out.update(in_existing_main=row.in_existing_main,is_valid_trial=row.is_valid_trial,
                   num_fixations=row.num_fixations,hit_time_ms=t,response_stage=stage,
                   fixation_number_at_hit=number,n_member_fixations_overlapping_hit=len(overlaps),
                   hit_at_fixation_boundary=bool(((f.start_time==t)|(f.end_time==t)).any()),
                   hit_fraction_of_visit=(t-row.visit_start_time_ms)/row.visit_duration_ms,
                   hit_after_visit_start_ms=t-row.visit_start_time_ms,
                   visit_time_after_hit_ms=row.visit_end_time_ms-t,
                   hit_after_first_fixation_end_ms=t-row.first_fixation_end_time,
                   hit_after_incoming_end_ms=t-row.incoming_end_time,
                   own_hit_overlaps_first_fixation=row.hit_overlaps_first_fixation,
                   own_hit_overlaps_incoming=row.hit_overlaps_incoming,
                   other_response_overlaps_first_fixation=row.other_response_overlaps_first_fixation,
                   other_response_overlaps_incoming=row.other_response_overlaps_incoming,
                   any_response_overlaps_first_fixation=row.hit_overlaps_first_fixation or row.other_response_overlaps_first_fixation,
                   any_response_overlaps_incoming=row.hit_overlaps_incoming or row.other_response_overlaps_incoming,
                   directionness_available=np.isfinite(row.incoming_directionness_deg))
        if number:
            fix = overlaps.iloc[0]
            out['hit_fraction_of_containing_fixation']=(t-fix.start_time)/(fix.end_time-fix.start_time)
        else:
            out['hit_fraction_of_containing_fixation']=np.nan
        times = [t]+[float(x) for x in str(row.other_response_times_ms).split(';') if x and x!='nan']
        out['any_response_in_directionness_saccades']=any(
            start<=response<=end for response in times
            for start,end in [(row.previous_start_time,row.previous_end_time),(row.incoming_start_time,row.incoming_end_time)])
        rows.append(out)
    audit = pd.DataFrame(rows)
    assert audit.own_hit_overlaps_first_fixation.eq(audit.response_stage.eq('first_fixation')).all()
    summaries=[]
    for name, sample in [('all_snapshot',audit),('valid_trials',audit.loc[audit.is_valid_trial]),('MAIN',audit.loc[audit.in_existing_main])]:
        for stage in ['first_fixation','later_fixation','between_member_fixations']:
            n=int(sample.response_stage.eq(stage).sum())
            summaries.append(dict(sample=name,measure=stage,n=n,denominator=len(sample),percent=100*n/len(sample)))
        for col in ['own_hit_overlaps_incoming','any_response_overlaps_first_fixation','other_response_overlaps_first_fixation','any_response_overlaps_incoming','hit_at_fixation_boundary']:
            n=int(sample[col].sum())
            summaries.append(dict(sample=name,measure=col,n=n,denominator=len(sample),percent=100*n/len(sample)))
        eligible=sample.loc[sample.directionness_available]
        n=int(eligible.any_response_in_directionness_saccades.sum())
        summaries.append(dict(sample=name,measure='any_response_in_directionness_saccades',n=n,denominator=len(eligible),percent=100*n/len(eligible)))
    summary=pd.DataFrame(summaries)
    subject=audit.loc[audit.in_existing_main].groupby('subject').agg(n_visits=('visit','size'),first_fixation_overlap=('any_response_overlaps_first_fixation','sum'))
    subject['first_fixation_overlap_percent']=100*subject.first_fixation_overlap/subject.n_visits
    for filename, frame in [('identification_response_timing_by_visit.csv',audit),('identification_response_timing_summary.csv',summary),('identification_response_timing_by_subject.csv',subject.reset_index())]:
        path=BASE/'helper_tables'/filename
        if path.exists():
            pd.testing.assert_frame_equal(pd.read_csv(path), frame.reset_index(drop=True), check_dtype=False)
        else:
            frame.to_csv(path,index=False)
        assert len(pd.read_csv(path))==len(frame)
    print(summary.to_string(index=False))
    main=audit.loc[audit.in_existing_main]
    print('MAIN fixation number at response:',main.fixation_number_at_hit.value_counts().sort_index().to_dict())
    print('MAIN timing quartiles:',main[['hit_after_visit_start_ms','visit_time_after_hit_ms','hit_fraction_of_visit','hit_fraction_of_containing_fixation']].quantile([.25,.5,.75]).to_string())
    clean=main.loc[~main.any_response_overlaps_first_fixation]
    print('First fixation without any response:',len(clean),'subjects:',clean.subject.nunique(),'per subject range:',clean.groupby('subject').size().agg(['min','max']).to_dict())
    print('Response after clean first fixation quartiles:',clean.hit_after_first_fixation_end_ms.quantile([.25,.5,.75]).to_dict())
    print('Single fixation MAIN:',int(main.num_fixations.eq(1).sum()))
    print('Checks passed: membership, hit linkage, clock, member boundaries, overlap classification, saved row counts.')

if __name__=='__main__':
    main()
