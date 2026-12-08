"""Four-group incoming duration analysis, including identification visits from MAIN.

Adapted from scripts/build_incoming_saccades_table.py (Gaussian KDE),
statistics/duration/posthoc_duration.py (paired exact Wilcoxon + Holm),
and scripts/plot_feature_presentations.py (large statistical footer).
Visit assignments retained, including shared incoming events; no extra filtering.
"""
from pathlib import Path
from plot_duration import parse_paths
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


def gaussian_density(values, grid, bandwidth):
    """Original shared-bandwidth Gaussian KDE, computed in small chunks."""
    values = np.asarray(values,float)
    result = np.empty(len(grid))
    for start in range(0,len(grid),25):
        z=(grid[start:start+25,None]-values[None,:])/bandwidth
        result[start:start+25]=np.exp(-.5*z*z).mean(axis=1)
    return result/(bandwidth*np.sqrt(2*np.pi))


def main(sensitivity=False, *, input_dir=FEATURE_DIR.parents[1], output_dir=FEATURE_DIR):
    assert not sensitivity
    feature='Duration (with identification)'
    stem='duration_with_identification'
    output=output_dir/'graphs'/f'{stem}.png'
    summary_path=output_dir/'results'/f'{stem}_subject_medians.csv'
    if output.exists() or summary_path.exists():
        raise FileExistsError('Review existing duration-with-ID outputs before replacing')
    target_path=input_dir/'visit_sample_main_duration_count_amplitude_filtered.csv'
    dis_path=input_dir/('dis_visit_sample_sensitivity_no_target_overlap.csv' if sensitivity
                   else 'dis_visit_sample_main_filtered.csv')
    targets=pd.read_csv(target_path,float_precision='round_trip')
    dis=pd.read_csv(dis_path,float_precision='round_trip')
    if sensitivity:
        assert not dis.overlaps_target_visit.any()
    else:
        assert dis.overlaps_target_visit.any()
    assert not targets.duplicated(['subject','trial','eye','target','visit']).any()
    assert not dis.duplicated(['subject','trial','eye','object','visit']).any()
    assert not (targets.is_lws & targets.is_target_return).any()
    columns=['subject','trial','eye','first_fixation_event','incoming_duration']
    frames=[dis[columns].assign(group='DIS')]
    for group,flag in [('LWS','is_lws'),('TR','is_target_return')]:
        frames.append(targets.loc[targets[flag],columns].assign(group=group))
    identification=pd.read_csv(input_dir/'identification_visits_main.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(identification, targets.loc[targets.is_identification].reset_index(drop=True))
    frames.append(identification[columns].assign(group='ID'))
    data=pd.concat(frames,ignore_index=True)
    assert np.isfinite(data.incoming_duration).all()
    assert data.incoming_duration.ge(0).all()
    medians=data.groupby(['subject','group']).incoming_duration.median().unstack().reindex(columns=GROUPS)
    counts=data.groupby(['subject','group']).size().unstack().reindex(columns=GROUPS)
    assert medians.notna().all().all(), 'Review missing subject/group before testing'
    assert counts.gt(0).all().all()
    summary=pd.DataFrame(index=medians.index)
    for group in GROUPS:
        summary[group+'_median_ms']=medians[group]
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
    pooled=data.loc[data.group.isin(['LWS','TR']),'incoming_duration'].to_numpy()
    bandwidth=.9*min(pooled.std(ddof=1),np.subtract(*np.percentile(pooled,[75,25]))/1.349)*len(pooled)**(-.2)
    notes=(f'Current MAIN target and DIS samples; visit assignments retained; Gaussian KDE bandwidth={bandwidth:.8g} ms. '
           'DIS-specific trimming differs from target trimming; shared events may contribute to multiple visits. '
           'Exploratory; no correction across features; no causal or classification inference.')
    notes+=' Four groups; ID from MAIN, no response-overlap exclusion; bandwidth estimated from LWS/TR. Holm across three LWS comparisons.'
    if sensitivity:
        notes+=' Sensitivity removes whole target-overlapping DIS visits; same thresholds; LWS/TR unchanged.'
    common=dict(feature=feature,summary_measure='Subject median duration (ms)',n_subjects=n,
                input_table='results/'+summary_name,
                software=f'SciPy {scipy.__version__}; statsmodels Holm',notes=notes,
                dis_input_table=dis_path.name,target_input_table=target_path.name,
                n_DIS=len(dis),n_LWS=int(targets.is_lws.sum()),n_TR=int(targets.is_target_return.sum()),
                n_ID=len(identification),id_input_table='identification_visits_main.csv',analysis_variant='main_with_identification')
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
            from types import SimpleNamespace
            w=SimpleNamespace(statistic=w_stat,pvalue=p_exact)
            rows.append(dict(common,test='Wilcoxon signed-rank',comparison=f'LWS / {other}',n_groups=2,
                statistic_name='W',statistic_value=float(w.statistic),p_value=float(w.pvalue),
                p_method='Exact conditional two-sided sign enumeration; average tied ranks; zeros omitted',
                median_difference_ms=float(np.median(diff)),n_positive=int((diff>0).sum()),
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
        assert not previous.feature.eq(feature).any()
        retained=previous.copy()
        results=pd.concat([retained,results],ignore_index=True)
    results.to_csv(path,index=False)
    saved=pd.read_csv(path,float_precision='round_trip')
    pd.testing.assert_frame_equal(saved.iloc[:len(previous)][previous.columns].reset_index(drop=True),previous,check_dtype=False)
    assert len(saved)==len(previous)+len(rows)
    plt.rcParams.update({'font.size':13,'axes.titlesize':15})
    fig,(a,b)=plt.subplots(1,2,figsize=(19,11),gridspec_kw={'width_ratios':[1.4,1]})
    grid=np.linspace(0,data.incoming_duration.max(),500)
    for group in ['LWS','TR','DIS','ID']:
        values=data.loc[data.group.eq(group),'incoming_duration']
        a.plot(grid,gaussian_density(values,grid,bandwidth),color=COLORS[group],lw=2.6,
               label=f'{group + (" (no target overlap)" if sensitivity and group=="DIS" else "")} (n={len(values):,})')
    a.set(title='A. Overall group comparison\nIncoming saccade duration',
          xlabel='Incoming saccade duration (ms)',ylabel='Density',xlim=(0,200))
    a.legend(frameon=False,fontsize=11 if sensitivity else 13)
    for row in medians.to_numpy():
        b.plot(range(4),row,color='.78',lw=1,zorder=1)
    for i,group in enumerate(GROUPS):
        b.scatter(np.full(n,i),medians[group],color=COLORS[group],s=30,zorder=3)
    b.plot(range(4),medians.median(),'ko-',lw=3,label='Median across subjects',zorder=4)
    b.set(xticks=range(4),xticklabels=GROUPS,ylabel='Median duration (ms)',
          title='B. Within-subject comparison\nMedian incoming saccade duration',xlim=(-.3,3.3),ylim=(0,None))
    b.legend(frameon=False,fontsize=11)
    for ax in [a,b]:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.15)
    status=lambda p:'significant' if p<.05 else 'not significant'
    footer=[f'Friedman: Q(3) = {f.statistic:.3f}; p = {f.pvalue:.4g} ({status(f.pvalue)}); {n} subjects.']
    for row in rows[1:]:
        footer.append(f"Wilcoxon {row['comparison'].replace(' / ',' vs ')} (two-sided): W = {row['statistic_value']:g}; "
                      f"p (Holm) = {row['p_adjusted']:.4g} ({status(row['p_adjusted'])}).")
        footer.append(f"Median paired difference (LWS minus comparison) = {row['median_difference_ms']:+.3f} ms.")
    if len(rows)==1:
        footer.append('No post-hoc comparisons performed.')
    if len(rows)>1:
        footer.append('Holm: three LWS comparisons; signed-rank inference assumes symmetric differences.')
    footer.append('Exploratory analysis; no correction across features.')
    fig.text(.5,.035,'\n'.join(footer),ha='center',va='bottom',fontsize=14,linespacing=1.4)
    fig.tight_layout(rect=[0,.34 if len(rows)>1 else .18,1,1],w_pad=3)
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
