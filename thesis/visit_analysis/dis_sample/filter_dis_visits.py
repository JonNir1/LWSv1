"""Availability excluding directionness, then simultaneous DIS-specific 3-SD limits.

Supervisor decision: estimate each upper threshold once on available DIS visits,
not target visits; keep one-to-many assignments. No old quality flags are used.
Include target-overlapping DIS in threshold estimation. The sensitivity sample
removes whole overlapping visits AFTER filtering, without recomputing thresholds.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
ROOT = ANALYSIS.parent
KEYS = ['subject','trial','eye']
VISIT = KEYS+['object','visit']


def main():
    d = pd.read_csv(HERE/'dis_visits_candidate.csv',float_precision='round_trip')
    members = pd.read_csv(HERE/'dis_visit_fixations.csv',float_precision='round_trip')
    eyes = pd.read_pickle(ROOT/'data_snapshot/eye_movements.pkl').drop(columns=['is_outlier','outlier_reasons'])
    metadata = pd.read_pickle(ROOT/'data_snapshot/metadata.pkl')
    icons = pd.read_pickle(ROOT/'data_snapshot/icons.pkl')
    assert not d.duplicated(VISIT).any()
    assert d.overlaps_target_visit.eq(d.n_target_shared_fixations.gt(0)).all()
    assert not members.duplicated(VISIT+['event']).any()
    ordered = eyes.sort_values(KEYS+['start_time','end_time','event'])
    fields = [c for c in eyes if c not in KEYS]
    lookup = ordered[KEYS+fields].rename(columns={c:'first_fixation_'+c for c in fields})
    groups = ordered.groupby(KEYS,sort=False,observed=True)
    for col in fields:
        lookup['incoming_'+col] = groups[col].shift(1)
    d = d.merge(lookup,on=KEYS+['first_fixation_event'],how='left',validate='many_to_one')
    d = d.merge(metadata[['subject','trial','px2deg','trial_category']],
                on=['subject','trial'],how='left',validate='many_to_one')
    centers = icons[['subject','trial','icon','x','y']].rename(
        columns={'icon':'object','x':'object_x','y':'object_y'})
    d = d.merge(centers,on=['subject','trial','object'],how='left',validate='many_to_one')
    members = members.merge(eyes[KEYS+['event','event_type']],on=KEYS+['event'],
                            how='left',validate='many_to_one')
    members['complete'] = members.event_type.eq('FIXATION') & np.isfinite(
        members[['x','y','duration','distance_DVA']]).all(axis=1)
    members['distance_squared'] = members.distance_DVA**2
    totals = members.groupby(VISIT,sort=False).agg(
        members_complete=('complete','all'),member_count=('event','size'),
        total_fixation_time_ms=('duration',lambda x:x.sum(skipna=False)),
        mean_fixation_duration_ms=('duration',lambda x:x.mean(skipna=False)),
        mean_squared_distance=('distance_squared',lambda x:x.mean(skipna=False))).reset_index()
    d = d.merge(totals,on=VISIT,how='left',validate='one_to_one')
    assert d.num_fixations.eq(d.member_count).all()
    assert d.event.map(lambda x:len(json.loads(x))).eq(d.num_fixations).all()
    d['rms_object_distance_DVA'] = np.sqrt(d.mean_squared_distance)
    d['landing_error_DVA'] = np.hypot(d.first_fixation_x-d.object_x,
                                     d.first_fixation_y-d.object_y)*d.px2deg
    numeric = ['duration','num_fixations','px2deg','object_x','object_y',
               'first_fixation_x','first_fixation_y','first_fixation_duration',
               'incoming_amplitude','incoming_duration','incoming_azimuth']
    structure = d.first_fixation_event_type.eq('FIXATION') & d.incoming_event_type.eq('SACCADE')
    available = structure & d.members_complete.eq(True) & np.isfinite(d[numeric]).all(axis=1)
    features = ['duration','num_fixations','incoming_amplitude']
    base = d.loc[available]
    thresholds = base[features].mean()+3*base[features].std(ddof=1)
    exceeds = d[features].gt(thresholds)
    keep = available & ~exceeds.any(axis=1)
    final = d.loc[keep].drop(columns=['members_complete','member_count','mean_squared_distance']).reset_index(drop=True)
    assert final.is_valid_trial.eq(True).all()
    assert not any('outlier' in col for col in final)
    assert final[features].le(thresholds).all().all()
    sensitivity = final.loc[~final.overlaps_target_visit].reset_index(drop=True)
    assert not sensitivity.overlaps_target_visit.any()
    assert sensitivity.n_target_shared_fixations.eq(0).all()
    audit = d[VISIT+features+['overlaps_target_visit','n_target_shared_fixations']].copy()
    audit['available'] = available
    for col in features:
        audit[col+'_above_DIS_threshold'] = exceeds[col]
    audit['retained'] = keep
    audit['retained_sensitivity'] = keep & ~d.overlaps_target_visit
    rows = [dict(stage='Candidate visits',n=len(d)),
            dict(stage='No incoming saccade/first fixation',n=int((~structure).sum())),
            dict(stage='Missing inputs with required events',n=int((structure&~available).sum())),
            dict(stage='Available visits (threshold reference)',n=len(base))]
    for col in features:
        n = int((available&exceeds[col]).sum())
        rows.append(dict(stage='Above '+col,threshold=thresholds[col],n=n,
                         percent_of_available=100*n/len(base)))
    removed=int((available&~keep).sum())
    rows += [dict(stage='Above any threshold',n=removed,percent_of_available=100*removed/len(base)),
             dict(stage='Final retained visits (MAIN including overlap)',n=len(final)),
             dict(stage='Target-overlapping visits removed for sensitivity',n=int(final.overlaps_target_visit.sum())),
             dict(stage='Sensitivity retained visits (no target overlap)',n=len(sensitivity))]
    # Validate shared-event labels independently against original target memberships.
    original_targets=pd.read_pickle(ROOT/'data_snapshot/visits.pkl')
    target_events=original_targets[KEYS+['event']].explode('event').drop_duplicates()
    sensitivity_members=members.merge(sensitivity[VISIT],on=VISIT,how='inner',validate='many_to_one')
    assert sensitivity_members.merge(target_events,on=KEYS+['event'],how='inner').empty
    assert len(final)==len(sensitivity)+int(final.overlaps_target_visit.sum())
    outputs={'dis_visit_sample_main_filtered.csv':final,
             'dis_visit_sample_sensitivity_no_target_overlap.csv':sensitivity}
    for name, table in outputs.items():
        output=HERE/name
        if not output.exists():
            table.to_csv(output,index=False,encoding='utf-8-sig')
        pd.testing.assert_frame_equal(pd.read_csv(output,float_precision='round_trip'),
                                      table,check_dtype=False,check_categorical=False)
        print('Saved and verified:',output)
    pd.DataFrame({'feature':features,'n_reference':len(base),
                  'mean':base[features].mean().to_numpy(),
                  'sample_sd':base[features].std(ddof=1).to_numpy(),
                  'threshold_mean_plus_3sd':thresholds.to_numpy()}).to_csv(HERE/'dis_thresholds.csv',index=False)
    audit.to_csv(HERE/'dis_filter_by_visit.csv',index=False)
    pd.DataFrame(rows).to_csv(HERE/'dis_filter_summary.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print('Subjects:',final.subject.nunique())
    print('Sensitivity subjects:',sensitivity.subject.nunique())


if __name__=='__main__':
    main()
