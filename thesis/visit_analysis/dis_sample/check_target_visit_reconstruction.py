"""Check candidate merging definitions against the stored original target visits."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def load():
    eyes, icons, metadata, visits = [pd.read_pickle(ROOT/'data_snapshot'/f'{n}.pkl')
                                   for n in ['eye_movements','icons','metadata','visits']]
    trials = metadata.loc[metadata.is_valid_trial.eq(True),['subject','trial','px2deg']]
    fix = eyes.loc[eyes.event_type.eq('FIXATION')].drop(columns=['is_outlier','outlier_reasons'])
    fix = fix.merge(trials,on=['subject','trial'],validate='many_to_one')
    fix = fix.sort_values(['subject','trial','eye','start_time','end_time','event'])
    fix['sequence'] = fix.groupby(['subject','trial','eye']).cumcount()
    return fix, icons, visits.merge(trials,on=['subject','trial'],validate='many_to_one')


def assign(fix, icons):
    chunks=[]
    icon_groups = dict(tuple(icons.groupby(['subject','trial'])))
    for key, f in fix.groupby(['subject','trial'],sort=False):
        objects = icon_groups.get(key)
        if objects is None or objects.empty:
            continue
        distances = np.linalg.norm(f[['x','y']].to_numpy(float)[:,None,:]-
                                   objects[['x','y']].to_numpy(float)[None,:,:],axis=2)*f.px2deg.iloc[0]
        a,b = np.where(distances<=1.75)
        part=f.iloc[a].copy()
        part['object']=objects.icon.to_numpy()[b]
        part['distance_DVA']=distances[a,b]
        chunks.append(part)
    return pd.concat(chunks,ignore_index=True)


def group_members(m, consecutive):
    m=m.sort_values(['subject','trial','eye','object','start_time','end_time','event']).copy()
    keys=['subject','trial','eye','object']
    g=m.groupby(keys,sort=False)
    gap=m.start_time-g.end_time.shift()
    new=gap.isna()|gap.gt(100)
    if consecutive:
        new |= m.sequence.sub(g.sequence.shift()).ne(1)
    m['visit']=new.groupby([m[k] for k in keys]).cumsum().astype(int)
    return m


def main():
    fix,icons,visits=load()
    m=assign(fix,icons.loc[icons.is_target.eq(True)])
    original={(r.subject,r.trial,r.eye,r.target,tuple(r.event)) for r in visits.itertuples()}
    for consecutive in [False,True]:
        grouped=group_members(m,consecutive).groupby(['subject','trial','eye','object','visit']).event.agg(tuple)
        rebuilt={(s,t,e,o,events) for (s,t,e,o,v),events in grouped.items()}
        print('consecutive:',consecutive,'original:',len(original),'rebuilt:',len(rebuilt),
              'exact matches:',len(original&rebuilt),'missing:',len(original-rebuilt),'extra:',len(rebuilt-original))


if __name__=='__main__':
    main()
