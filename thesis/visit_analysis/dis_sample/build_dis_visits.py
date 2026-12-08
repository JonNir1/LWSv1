"""Candidate DIS visits: all non-target icons within 1.75 DVA (one-to-many).

Valid trials only; INCLUDE events belonging to original target visits and flag
their membership (all target classifications, not only filtered MAIN LWS/TR).
Preserve the previous exclusion of the exemplar strip.
Merge per subject/trial/eye/icon if the gap from the preceding assigned
fixation's end to the next start is <=100 ms. No saccade requirement.
This rule reproduces all 5,657 valid-trial target visits by membership.
No outlier annotations, feature-availability filters, or upper-tail filters.
"""
from pathlib import Path
import json
import pandas as pd
from check_target_visit_reconstruction import load, assign, group_members

HERE=Path(__file__).resolve().parent
EVENT_KEYS=['subject','trial','eye','event']


def main():
    fix,icons,targets=load()
    target_events=targets[EVENT_KEYS].explode('event').drop_duplicates()
    target_events['target_member']=True
    fix=fix.merge(target_events,on=EVENT_KEYS,how='left',validate='one_to_one')
    fix['target_member']=fix.target_member.eq(True)
    # Missing strip annotation cannot establish that a fixation is outside it.
    outside=fix.num_fixs_to_strip.notna() & fix.num_fixs_to_strip.ne(0)
    eligible=fix.loc[outside].copy()
    members=assign(eligible,icons.loc[icons.is_target.eq(False)])
    members=group_members(members,consecutive=False)
    keys=['subject','trial','eye','object','visit']
    grouped=members.groupby(keys,sort=False)
    visits=grouped.agg(event=('event',list),start_time=('start_time','first'),
                       end_time=('end_time','last'),num_fixations=('event','size'),
                       first_fixation_event=('event','first'),
                       min_distance_DVA=('distance_DVA','min'),
                       max_distance_DVA=('distance_DVA','max'),
                       n_target_shared_fixations=('target_member','sum'),
                       overlaps_target_visit=('target_member','any')).reset_index()
    visits['duration']=visits.end_time-visits.start_time
    visits['visit_category']='DIS'
    visits['is_valid_trial']=True
    assert not visits.duplicated(keys).any()
    assert not members.duplicated(keys+['event']).any()
    assert members.distance_DVA.le(1.75).all()
    overlap=members.loc[members.target_member,EVENT_KEYS].merge(target_events,on=EVENT_KEYS,how='inner')
    assert len(overlap)==int(members.target_member.sum())
    assert visits.overlaps_target_visit.eq(visits.n_target_shared_fixations.gt(0)).all()
    assert visits.num_fixations.sum()==len(members)
    assert visits.event.map(len).eq(visits.num_fixations).all()
    # JSON lists are unambiguous when reopening the CSV.
    visits['event']=visits.event.map(lambda events:json.dumps([int(e) for e in events]))
    paths=[HERE/'dis_visits_candidate.csv',HERE/'dis_visit_fixations.csv']
    if any(p.exists() for p in paths):
        raise FileExistsError('Candidate outputs exist; review before replacing.')
    visits.to_csv(paths[0],index=False,encoding='utf-8-sig')
    members[keys+['event','start_time','end_time','duration','x','y','distance_DVA','target_member']].to_csv(
        paths[1],index=False,encoding='utf-8-sig')
    saved=pd.read_csv(paths[0])
    assert saved.num_fixations.sum()==len(pd.read_csv(paths[1]))
    assignments=members.groupby(EVENT_KEYS).object.nunique()
    print('Valid-trial fixations:',len(fix))
    print('Excluded strip/unknown-strip fixations:',int((~outside).sum()))
    print('DIS visits overlapping target visits:',int(visits.overlaps_target_visit.sum()))
    print('Assigned unique DIS fixations:',len(assignments),'memberships:',len(members))
    print('Fixations assigned to multiple distractors:',int(assignments.gt(1).sum()))
    print('DIS visits:',len(visits),'subjects:',visits.subject.nunique())
    print('Visits with >=2 fixations:',int(visits.num_fixations.ge(2).sum()),
          'percent:',100*visits.num_fixations.ge(2).mean())
    print('Max fixation count:',visits.num_fixations.max())
    print('Saved:',*[str(p) for p in paths])


if __name__=='__main__':
    main()
