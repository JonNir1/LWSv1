"""Updated directionness A/B + statistics; ONE figure from the current MAIN samples.

Adapted from scripts/inspect_directionness_pairs.py (geometry and 10-degree bins),
plot_duration.py (Friedman and exact conditional signed-rank + Holm),
and scripts/plot_feature_presentations.py (large statistical footer).
Visit assignments retained, including shared incoming events; no extra filtering.
"""
from pathlib import Path
from plot_directionness import parse_paths
import numpy as np
import pandas as pd
import scipy
from scipy.stats import friedmanchisquare, wilcoxon, rankdata, skew
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FEATURE_DIR = Path(__file__).resolve().parent
GROUPS = ['DIS','LWS','TR','ID']
COLORS = {'DIS':'#35964f','LWS':'#2866b8','TR':'#ec851b','ID':'#9654a3'}


def angle(previous, incoming):
    previous=np.asarray(previous,float); incoming=np.asarray(incoming,float)
    assert np.isfinite(previous).all() and np.isfinite(incoming).all()
    lp=np.linalg.norm(previous,axis=1); li=np.linalg.norm(incoming,axis=1)
    assert (lp>0).all() and (li>0).all()
    cosine=np.sum((previous/lp[:,None])*(incoming/li[:,None]),axis=1)
    return 180-np.degrees(np.arccos(np.clip(cosine,-1,1)))


def main(sensitivity=False, *, input_dir=FEATURE_DIR.parents[1], output_dir=FEATURE_DIR):
    assert not sensitivity
    feature='Directionness (with identification)'
    stem='directionness_with_identification'
    output=output_dir/'graphs'/f'{stem}.png'
    if output.exists():
        raise FileExistsError(output)
    data=pd.read_csv(input_dir/'directionness_visit_sample.csv',float_precision='round_trip')
    identification=pd.read_csv(input_dir/'identification_visits_main_directionness.csv',float_precision='round_trip')
    keys=['subject','trial','eye','target','visit']
    main_id=pd.read_csv(input_dir/'identification_visits_main.csv',float_precision='round_trip')
    audit=pd.read_csv(input_dir/'helper_tables/identification_directionness_eligibility.csv')
    assert not identification.duplicated(keys).any()
    assert set(pd.MultiIndex.from_frame(identification[keys])) == set(pd.MultiIndex.from_frame(audit.loc[audit.included,keys]))
    check=identification[keys].merge(main_id,on=keys,validate='one_to_one')
    assert len(check)==len(identification) and check.is_identification.all()
    times=[p+'_'+b+'_time' for p in ['previous','between','incoming','first_fixation'] for b in ['start','end']]
    t=identification[times].to_numpy(float)
    assert np.isfinite(t).all() and (np.diff(t,axis=1)>=0).all()
    for prefix,kind in [('previous','SACCADE'),('between','FIXATION'),('incoming','SACCADE'),('first_fixation','FIXATION')]:
        assert identification[prefix+'_event_type'].eq(kind).all()
    identification=identification.rename(columns={'target':'object'}).assign(group='ID',source='target_MAIN',included_in_sensitivity=True,overlaps_target_visit=False)
    data=pd.concat([data,identification],ignore_index=True)
    assert not data.duplicated(['subject','trial','eye','source','object','visit']).any()
    if sensitivity:
        data=data.loc[data.included_in_sensitivity].copy()
        assert not data.loc[data.group.eq('DIS'),'overlaps_target_visit'].any()
    np.testing.assert_allclose(angle([[1,0]]*3,[[1,0],[0,1],[-1,0]]),[180,90,0])
    data['incoming_directionness']=angle(data[['previous_dx','previous_dy']],data[['incoming_dx','incoming_dy']])
    assert data.incoming_directionness.between(0,180).all()
    available=np.isfinite(data[['previous_azimuth','incoming_azimuth']]).all(axis=1)
    delta=(data.loc[available,'incoming_azimuth']-data.loc[available,'previous_azimuth']+180)%360-180
    np.testing.assert_allclose(data.loc[available,'incoming_directionness'],180-abs(delta),atol=1e-6,rtol=0)
    print('Angles validated against azimuth:',int(available.sum()),'of',len(data))
    medians=data.groupby(['subject','group']).incoming_directionness.median().unstack().reindex(columns=GROUPS)
    counts=data.groupby(['subject','group']).size().unstack().reindex(columns=GROUPS)
    assert medians.notna().all().all(), 'Review missing subject/group before testing'
    assert counts.gt(0).all().all()
    summary=pd.DataFrame(index=medians.index)
    for group in GROUPS:
        summary[group+'_median_deg']=medians[group]
        summary[group+'_n_visits']=counts[group]
        summary[group+'_rank']=medians.rank(axis=1,method='average')[group]
    results_folder=output_dir/'results'
    results_folder.mkdir(parents=True,exist_ok=True)
    summary_name=stem+'_subject_medians.csv'
    summary.to_csv(results_folder/summary_name)
    f=friedmanchisquare(*(medians[g].to_numpy() for g in GROUPS))
    # Independent Friedman formula including tie correction.
    ranks=np.array([rankdata(row) for row in medians.to_numpy()])
    n=len(medians); k=4
    tie_sum=sum(sum(c**3-c for c in np.unique(row,return_counts=True)[1]) for row in medians.to_numpy())
    q=(12/(n*k*(k+1))*(ranks.sum(axis=0)**2).sum()-3*n*(k+1))/(1-tie_sum/(n*(k**3-k)))
    np.testing.assert_allclose(f.statistic,q)
    notes=('Current directionness-eligible MAIN visits; shared event assignments retained. '
           '180 degrees=straight continuation; 0=reversal. Panel A: normalized 10-degree bins. '
           'DIS-specific trimming differs from target trimming; no legacy is_outlier filter. '
           'Exploratory; no correction across features; no causal or classification inference.')
    notes+=' ID uses dedicated directionness-eligible MAIN sample; response-overlap case retained. Holm across three LWS comparisons.'
    if sensitivity:
        notes+=' Sensitivity removes whole target-overlapping DIS visits; same thresholds; LWS/TR unchanged.'
    common=dict(feature=feature,summary_measure='Subject median directionness (degrees)',n_subjects=n,
                input_table='results/'+summary_name,
                software=f'SciPy {scipy.__version__}; statsmodels Holm',notes=notes,
                dis_input_table='directionness_visit_sample.csv',target_input_table='directionness_visit_sample.csv',
                n_DIS=int(data.group.eq('DIS').sum()),n_LWS=int(data.group.eq('LWS').sum()),n_TR=int(data.group.eq('TR').sum()),
                n_ID=len(identification), id_input_table='identification_visits_main_directionness.csv',analysis_variant='main_with_identification')
    rows=[dict(common,test='Friedman',comparison='DIS / LWS / TR / ID',n_groups=4,
               statistic_name='Q',statistic_value=float(f.statistic),df=3,p_value=float(f.pvalue),
               p_method='Asymptotic chi-square',status='Exploratory')]
    if f.pvalue<.05:
        for other in ['TR','DIS','ID']:
            diff=(medians.LWS-medians[other]).to_numpy()
            nonzero=diff[diff!=0]
            r=rankdata(abs(nonzero))
            w_stat=min(r[nonzero>0].sum(),r[nonzero<0].sum())
            integer_ranks=np.rint(2*r).astype(int)
            ways=np.zeros(integer_ranks.sum()+1,dtype=np.int64); ways[0]=1
            for rank in integer_ranks:
                ways[rank:]+=ways[:-rank].copy()
            p_exact=min(1.,2*ways[:int(round(2*w_stat))+1].sum()/2**len(nonzero))
            if len(nonzero)==len(diff) and len(np.unique(abs(diff)))==len(diff):
                np.testing.assert_allclose(p_exact,wilcoxon(diff,alternative='two-sided',method='exact').pvalue)
            from types import SimpleNamespace
            w=SimpleNamespace(statistic=w_stat,pvalue=p_exact)
            rows.append(dict(common,test='Wilcoxon signed-rank',comparison=f'LWS / {other}',n_groups=2,
                statistic_name='W',statistic_value=float(w.statistic),p_value=float(w.pvalue),
                p_method='Exact conditional two-sided sign enumeration; average tied ranks; zeros omitted',
                median_difference_deg=float(np.median(diff)),n_positive=int((diff>0).sum()),
                n_negative=int((diff<0).sum()),n_zero=int((diff==0).sum()),
                difference_skewness=float(skew(diff,bias=False)),status='Conditional on signed-rank symmetry',
                correction='Holm',correction_family=feature+': three LWS comparisons',
                difference_direction=f'LWS minus {other}'))
        raw=np.array([r['p_value'] for r in rows[1:]])
        adjusted=multipletests(raw,method='holm')[1]
        order=np.argsort(raw)
        np.testing.assert_allclose(adjusted[order],np.minimum(1,np.maximum.accumulate(raw[order]*[3,2,1])))
        for row,p in zip(rows[1:],adjusted):
            row['p_adjusted']=p
            row['reject_at_0_05']=bool(p<.05)
    path=output_dir/'results_summary.csv'
    results=pd.DataFrame(rows)
    if path.exists():
        previous=pd.read_csv(path,float_precision='round_trip')
        assert not previous.feature.eq(feature).any(), 'Review before replacing existing analysis'
        retained=previous.copy()
        results=pd.concat([retained,results],ignore_index=True)
    results.to_csv(path,index=False)
    saved=pd.read_csv(path,float_precision='round_trip')
    pd.testing.assert_frame_equal(saved.iloc[:len(previous)][previous.columns].reset_index(drop=True),previous.reset_index(drop=True),check_dtype=False)
    assert len(saved)==len(previous)+len(rows)
    plt.rcParams.update({'font.size':13,'axes.titlesize':15})
    fig,(a,b)=plt.subplots(1,2,figsize=(19,11),gridspec_kw={'width_ratios':[1.4,1]})
    for group in ['LWS','TR','DIS','ID']:
        values=data.loc[data.group.eq(group),'incoming_directionness']
        a.axvline(values.median(),color=COLORS[group],ls='--',lw=1.3)
        a.hist(values,bins=np.arange(0,181,10),density=True,histtype='step',color=COLORS[group],lw=2.6,
               label=f'{group + (" (no target overlap)" if sensitivity and group=="DIS" else "")} (n={len(values):,}; median={values.median():.2f} deg)')
    a.set(title='A. Overall group comparison\nIncoming saccade directionness',
          xlabel='Directionness (degrees): 0 = reversal; 180 = straight',ylabel='Density (per degree)',xlim=(0,180))
    a.legend(frameon=False,fontsize=10 if sensitivity else 11)
    for row in medians.to_numpy():
        b.plot(range(4),row,color='.78',lw=1,zorder=1)
    for i,group in enumerate(GROUPS):
        b.scatter(np.full(n,i),medians[group],color=COLORS[group],s=30,zorder=3)
    b.plot(range(4),medians.median(),'ko-',lw=3,label='Median across subjects',zorder=4)
    b.set(xticks=range(4),xticklabels=GROUPS,ylabel='Median directionness (degrees)',
          title='B. Within-subject comparison\nMedian incoming saccade directionness',xlim=(-.3,3.3),ylim=(0,180))
    b.legend(frameon=False,fontsize=11)
    for ax in [a,b]:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.15)
    status=lambda p:'significant' if p<.05 else 'not significant'
    footer=[f'Friedman: Q(3) = {f.statistic:.3f}; p = {f.pvalue:.4g} ({status(f.pvalue)}); {n} subjects.']
    for row in rows[1:]:
        footer.append(f"Wilcoxon {row['comparison'].replace(' / ',' vs ')} (two-sided): W = {row['statistic_value']:g}; "
                      f"p (Holm) = {row['p_adjusted']:.4g} ({status(row['p_adjusted'])}).")
        footer.append(f"Median paired difference (LWS minus comparison) = {row['median_difference_deg']:+.3f} degrees.")
    if len(rows)==1:
        footer.append('No post-hoc comparisons performed.')
    footer.append('Holm: three LWS comparisons; no correction across features. Signed-rank inference assumes symmetric differences.')
    fig.text(.5,.035,'\n'.join(footer),ha='center',va='bottom',fontsize=14,linespacing=1.4)
    fig.tight_layout(rect=[0,.34,1,1],w_pad=3)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('wb') as handle:
        fig.savefig(handle,format='png',dpi=180)
    plt.close(fig)
    print(pd.DataFrame(rows).drop(columns=['notes','software','input_table']).to_string(index=False))
    print('Counts:',data.groupby('group').size().to_dict())
    print('Repeated first-event assignments:',data.groupby('group').apply(
        lambda x:int(x.duplicated(['subject','trial','eye','first_fixation_event']).sum())).to_dict())
    print('Saved:',output)


if __name__=='__main__':
    main(**vars(parse_paths()))
