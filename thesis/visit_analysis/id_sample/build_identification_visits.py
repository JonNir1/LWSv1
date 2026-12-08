"""Select identification visits directly from MAIN and audit directionness eligibility.
No new thresholds, response exclusions, legacy quality filters or deduplication.
"""
from pathlib import Path
import numpy as np
import pandas as pd
BASE = Path(__file__).resolve().parent
EYE = ['subject', 'trial', 'eye']
KEY = EYE + ['target', 'visit']

def save_or_verify(frame, path):
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path, float_precision='round_trip'), frame.reset_index(drop=True), check_dtype=False, check_categorical=False)
    else:
        frame.to_csv(path, index=False)
    assert len(pd.read_csv(path)) == len(frame)

def main():
    main = pd.read_csv(BASE.parent/'visit_sample_main_duration_count_amplitude_filtered.csv', float_precision='round_trip')
    visits = main.loc[main.is_identification].reset_index(drop=True)
    assert visits.is_valid_trial.all() and not visits.duplicated(KEY).any()
    save_or_verify(visits, BASE/'identification_visits_main.csv')
    fields = ['event','event_type','start_time','end_time','start_x','start_y','end_x','end_y','azimuth']
    events = pd.read_pickle(BASE.parents[1]/'data_snapshot/eye_movements.pkl')[EYE+fields]
    events = events.sort_values(EYE+['start_time','end_time','event'])
    assert not events.duplicated(EYE+['event']).any()
    lookup = events[EYE+fields].rename(columns={c:'first_fixation_'+c for c in fields})
    grouped = events.groupby(EYE,sort=False,observed=True)
    for offset,prefix in [(1,'incoming'),(2,'between'),(3,'previous')]:
        shifted = grouped[fields].shift(offset)
        for field in fields:
            lookup[prefix+'_'+field] = shifted[field]
    data = visits[KEY+['first_fixation_event','incoming_event']].rename(columns={'incoming_event':'sample_incoming_event'}).merge(lookup,on=EYE+['first_fixation_event'],how='left',validate='many_to_one')
    assert data.incoming_event.eq(data.sample_incoming_event).all()
    checks = [('first event is not fixation',data.first_fixation_event_type.eq('FIXATION')),
              ('incoming event is not saccade',data.incoming_event_type.eq('SACCADE')),
              ('intervening event is not fixation',data.between_event_type.eq('FIXATION')),
              ('earlier event is not saccade',data.previous_event_type.eq('SACCADE'))]
    times = [p+'_'+b+'_time' for p in ['previous','between','incoming','first_fixation'] for b in ['start','end']]
    t=data[times].to_numpy(float)
    checks.append(('missing or invalid chronology',pd.Series(np.isfinite(t).all(axis=1)&(np.diff(t,axis=1)>=0).all(axis=1))))
    coords=[p+'_'+c for p in ['previous','incoming'] for c in ['start_x','start_y','end_x','end_y']]
    checks.append(('missing or nonfinite saccade coordinates',pd.Series(np.isfinite(data[coords]).all(axis=1))))
    for prefix in ['previous','incoming']:
        data[prefix+'_dx']=data[prefix+'_end_x']-data[prefix+'_start_x']
        data[prefix+'_dy']=data[prefix+'_end_y']-data[prefix+'_start_y']
        checks.append(('zero-length '+prefix+' vector',np.hypot(data[prefix+'_dx'],data[prefix+'_dy']).gt(0)))
    remaining=pd.Series(True,index=data.index)
    data['exclusion_reason']='included'
    for reason,passes in checks:
        passes=passes.fillna(False)
        data.loc[remaining & ~passes,'exclusion_reason']=reason
        remaining &= passes
    data['included']=remaining
    audit=data[KEY+['included','exclusion_reason']]
    save_or_verify(audit,BASE/'helper_tables/identification_directionness_eligibility.csv')
    # Retain all MAIN columns, adding the preceding sequence and vector inputs.
    additions=[c for c in data if c not in visits and c not in ['sample_incoming_event','included','exclusion_reason']]
    selected=visits.merge(data.loc[remaining,KEY+additions],on=KEY,how='inner',validate='one_to_one')
    assert len(selected)==remaining.sum()
    assert selected.subject.nunique()==visits.subject.nunique()
    # Explicitly retain the previously identified response-overlap case.
    case=(selected.subject.eq(44)&selected.trial.eq(48)&selected.target.eq('icon21')&selected.visit.eq(1))
    assert case.sum()==1
    save_or_verify(selected,BASE/'identification_visits_main_directionness.csv')
    print('MAIN identification:',len(visits),'subjects:',visits.subject.nunique())
    print('Directionness:',len(selected),'removed:',len(visits)-len(selected),'percent:',100*(1-len(selected)/len(visits)))
    print(audit.exclusion_reason.value_counts().to_string())
    print('Directionness per subject min/max:',selected.groupby('subject').size().agg(['min','max']).to_dict())
    print('Response-overlap case retained; MAIN selection and output readback verified.')

if __name__=='__main__':
    main()
