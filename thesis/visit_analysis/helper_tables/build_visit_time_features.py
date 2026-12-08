"""Original visit elapsed time and summed member-fixation durations on MAIN.

Run before plot_visit_duration.py and plot_total_fixation_time.py.
All original members and object assignments retained; no legacy quality flags.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

VISIT_DIR = Path(__file__).resolve().parents[1]
KEYS=['subject','trial','eye']
VISIT=KEYS+['object','visit']


def main(input_dir, snapshot_dir, dis_members_path, output):
    if output.exists():
        raise FileExistsError(output)
    targets=pd.read_csv(input_dir/'visit_sample_main_duration_count_amplitude_filtered.csv',float_precision='round_trip')
    targets=targets.loc[targets.is_lws | targets.is_target_return].copy()
    targets['group']=np.where(targets.is_lws,'LWS','TR')
    targets=targets.rename(columns={'target':'object'})
    dis=pd.read_csv(input_dir/'dis_visit_sample_main_filtered.csv',float_precision='round_trip')
    dis['group']='DIS'
    originals=pd.read_pickle(snapshot_dir/'visits.pkl').rename(columns={'target':'object'})
    eyes=pd.read_pickle(snapshot_dir/'eye_movements.pkl')[KEYS+['event','event_type','duration','start_time','end_time']]
    target_members=targets[VISIT].merge(originals[VISIT+['event']],on=VISIT,validate='one_to_one').explode('event')
    dis_members=pd.read_csv(dis_members_path,usecols=VISIT+['event'])
    dis_members=dis_members.merge(dis[VISIT],on=VISIT,how='inner',validate='many_to_one')
    outputs=[]
    for visits,members,source in [(targets,target_members,'target_MAIN'),(dis,dis_members,'DIS_MAIN')]:
        assert not members.duplicated(VISIT+['event']).any()
        members=members.merge(eyes,on=KEYS+['event'],how='left',validate='many_to_one')
        assert members.event_type.eq('FIXATION').all()
        assert np.isfinite(members[['duration','start_time','end_time']]).all().all()
        assert members.duration.gt(0).all()
        np.testing.assert_allclose(members.duration,members.end_time-members.start_time,atol=1e-6,rtol=0)
        members=members.sort_values(VISIT+['start_time','end_time','event'])
        members['gap']=members.start_time-members.groupby(VISIT).end_time.shift()
        assert members.gap.dropna().ge(0).all()
        sums=members.groupby(VISIT).agg(total_fixation_time_ms=('duration','sum'),
            n_fixations=('event','size'),first_start=('start_time','min'),last_end=('end_time','max'),
            between_fixations_ms=('gap','sum')).reset_index()
        values=visits[VISIT+['group','first_fixation_event','num_fixations','duration','start_time','end_time']].merge(sums,on=VISIT,validate='one_to_one')
        assert len(values)==len(visits) and values.num_fixations.eq(values.n_fixations).all()
        values=values.rename(columns={'duration':'visit_duration_ms'})
        np.testing.assert_allclose(values.start_time,values.first_start)
        np.testing.assert_allclose(values.end_time,values.last_end)
        np.testing.assert_allclose(values.visit_duration_ms,values.end_time-values.start_time)
        np.testing.assert_allclose(values.visit_duration_ms,values.total_fixation_time_ms+values.between_fixations_ms)
        single=values.n_fixations.eq(1)
        np.testing.assert_allclose(values.loc[single,'visit_duration_ms'],values.loc[single,'total_fixation_time_ms'])
        check=values.merge(visits,on=VISIT,suffixes=('','_saved'),validate='one_to_one')
        if source=='DIS_MAIN':
            np.testing.assert_allclose(check.total_fixation_time_ms,check.total_fixation_time_ms_saved,atol=1e-9,rtol=0)
            values['included_in_sensitivity']=~check.overlaps_target_visit
        else:
            values['included_in_sensitivity']=True
        values['source']=source
        outputs.append(values.drop(columns=['num_fixations','start_time','end_time','first_start','last_end']))
    data=pd.concat(outputs,ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output,index=False)
    print(data.groupby('group').agg(n_visits=('visit','size'),n_fixations=('n_fixations','sum'),
          mean_gap_ms=('between_fixations_ms','mean')).to_string())
    print('Verified boundaries; duration = fixation sum + gaps; stored DIS sums; single-fixation equality.')


if __name__=='__main__':
    parser = ArgumentParser(description="Build the visit-level timing and fixation count table.")
    parser.add_argument("--input-dir", type=Path, default=VISIT_DIR,
                        help="Directory containing the target and DIS main visit samples.")
    parser.add_argument("--snapshot-dir", type=Path, default=VISIT_DIR.parent / "data_snapshot")
    parser.add_argument("--dis-members-path", type=Path, required=True,
                        help="Path to dis_visit_fixations.csv from the DIS sample builder.")
    parser.add_argument("--output", type=Path, default=VISIT_DIR / "results/visit_time_features.csv")
    main(**vars(parser.parse_args()))
