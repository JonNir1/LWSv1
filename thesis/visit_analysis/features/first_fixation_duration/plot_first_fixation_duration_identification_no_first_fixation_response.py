"""Updated first_fixation_duration A/B + statistics; ONE figure from the current MAIN samples.

Definition and histogram adapted from statistics/first_fixation_duration/analyze_first_fixation_duration.py;
statistics/first_fixation_duration/analyze_first_fixation_duration.py (paired exact Wilcoxon + Holm),
and scripts/plot_feature_presentations.py (large statistical footer).
ID sensitivity excludes visits with a response during the first fixation; other groups unchanged.
"""
from pathlib import Path
from plot_first_fixation_duration import parse_paths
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


def main(sensitivity=False, *, input_dir=FEATURE_DIR.parents[1], output_dir=FEATURE_DIR, snapshot_dir=FEATURE_DIR.parents[2] / "data_snapshot"):
    assert not sensitivity
    feature='First fixation duration (ID response-overlap sensitivity)'
    stem='first_fixation_duration_identification_no_first_fixation_response'
    output=output_dir/'graphs'/f'{stem}.png'
    if output.exists():
        raise FileExistsError(output)
    target_path=input_dir/'visit_sample_main_duration_count_amplitude_filtered.csv'
    dis_path=input_dir/('dis_visit_sample_sensitivity_no_target_overlap.csv' if sensitivity
                   else 'dis_visit_sample_main_filtered.csv')
    data=pd.read_csv(input_dir/'results/visit_time_features.csv',float_precision='round_trip')
    identification=pd.read_csv(input_dir/'identification_visits_main_no_first_fixation_response.csv',float_precision='round_trip')
    targets=pd.read_csv(target_path,float_precision='round_trip')
    key=['subject','trial','eye','target','visit']
    original_id=targets.loc[targets.is_identification].reset_index(drop=True)
    selected=pd.MultiIndex.from_frame(original_id[key]).isin(pd.MultiIndex.from_frame(identification[key]))
    pd.testing.assert_frame_equal(identification,original_id.loc[selected].reset_index(drop=True))
    assert len(identification)==1601 and identification.subject.nunique()==28
    id_data=identification.rename(columns={'target':'object'})
    id_data=id_data[['subject','trial','eye','object','visit','first_fixation_event']].assign(group='ID',source='target_MAIN',included_in_sensitivity=True)
    data=pd.concat([data,id_data],ignore_index=True)
    assert not data.duplicated(['subject','trial','eye','source','object','visit']).any()
    if sensitivity:
        data=data.loc[data.included_in_sensitivity].copy()
    eyes=pd.read_pickle(snapshot_dir/'eye_movements.pkl')
    fields=['subject','trial','eye','event','event_type','duration']
    first=eyes[fields].rename(columns={'event':'first_fixation_event','duration':'incoming_first_fixation_duration'})
    n_before=len(data)
    data=data.merge(first,on=['subject','trial','eye','first_fixation_event'],how='left',validate='many_to_one')
    assert len(data)==n_before and data.event_type.eq('FIXATION').all()
    assert np.isfinite(data.incoming_first_fixation_duration).all() and data.incoming_first_fixation_duration.gt(0).all()
    medians=data.groupby(['subject','group']).incoming_first_fixation_duration.median().unstack().reindex(columns=GROUPS)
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
    notes=('Original first-fixation duration per visit; subject medians; shared fixation assignments retained per visit. '
           'Current MAIN samples; no legacy quality filtering; DIS-specific trimming; '
           'signed-rank inference conditional on symmetry; no correction across features; not causal or predictive.')
    notes+=' ID selected directly from MAIN; excluded 447 visits with any response during the first fixation (inclusive boundaries); 1601 retained. LWS/TR/DIS unchanged; no duration truncation or additional outlier filter. Holm across three LWS comparisons.'
    if sensitivity:
        notes+=' Sensitivity removes whole target-overlapping DIS visits; same thresholds; LWS/TR unchanged.'
    common=dict(feature=feature,summary_measure='Subject median first fixation duration (ms)',n_subjects=n,
                input_table='results/'+summary_name,
                software=f'SciPy {scipy.__version__}; statsmodels Holm',notes=notes,
                dis_input_table=dis_path.name,target_input_table=target_path.name,
                n_DIS=int(data.group.eq('DIS').sum()),n_LWS=int(data.group.eq('LWS').sum()),n_TR=int(data.group.eq('TR').sum()),
                n_ID=len(identification),id_input_table='identification_visits_main_no_first_fixation_response.csv',analysis_variant='identification_no_first_fixation_response')
    rows=[dict(common,test='Friedman',comparison='DIS / LWS / TR / ID',n_groups=4,
               statistic_name='Q',statistic_value=float(f.statistic),df=3,p_value=float(f.pvalue),
               p_method='Asymptotic chi-square',status='Exploratory')]
    if f.pvalue<.05:
        for other in ['TR','DIS','ID']:
            diff=(medians.LWS-medians[other]).to_numpy()
            nonzero=diff[diff!=0]
            r=rankdata(abs(nonzero))
            alternative='two-sided'
            positive=r[nonzero>0].sum()
            w_stat=min(positive,r[nonzero<0].sum())
            integer_ranks=np.rint(2*r).astype(int)
            ways=np.zeros(integer_ranks.sum()+1,dtype=np.int64); ways[0]=1
            for rank in integer_ranks:
                ways[rank:]+=ways[:-rank].copy()
            p_exact=(ways[int(round(2*positive)):].sum()/2**len(nonzero) if alternative=="greater" else min(1.,2*ways[:int(round(2*w_stat))+1].sum()/2**len(nonzero)))
            assert ways.sum()==2**len(nonzero)
            halves=[]
            for half in np.array_split(integer_ranks,2):
                subset=np.array([0])
                for value in half:
                    subset=np.concatenate([subset,subset+value])
                halves.append(np.sort(subset))
            tail=np.searchsorted(halves[1],int(round(2*w_stat))-halves[0],side='right').sum()
            np.testing.assert_allclose(p_exact,min(1.,2*tail/2**len(nonzero)))
            if len(nonzero)==len(diff) and len(np.unique(abs(diff)))==len(diff):
                np.testing.assert_allclose(p_exact,wilcoxon(diff,alternative=alternative,method="exact").pvalue)
            from types import SimpleNamespace
            w=SimpleNamespace(statistic=w_stat,pvalue=p_exact)
            rows.append(dict(common,test='Wilcoxon signed-rank',comparison=f'LWS / {other}',n_groups=2,
                statistic_name='W',statistic_value=float(w.statistic),p_value=float(w.pvalue),
                p_method=f'Exact conditional sign enumeration; {alternative}; average tied ranks; zeros omitted',
                alternative=alternative,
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
        assert not previous.feature.eq(feature).any(), 'Review before replacing'
        retained=previous.copy()
        results=pd.concat([retained,results],ignore_index=True)
    results.to_csv(path,index=False)
    saved=pd.read_csv(path,float_precision='round_trip')
    pd.testing.assert_frame_equal(saved.iloc[:len(previous)][previous.columns].reset_index(drop=True),previous.reset_index(drop=True),check_dtype=False)
    assert len(saved)==len(previous)+len(rows)
    plt.rcParams.update({'font.size':13,'axes.titlesize':15})
    fig,(a,b)=plt.subplots(1,2,figsize=(19,11),gridspec_kw={'width_ratios':[1.4,1]})
    plot_max=max(25.,25*np.ceil(data.incoming_first_fixation_duration.max()/25))
    for group in ['LWS','TR','DIS','ID']:
        values=data.loc[data.group.eq(group),'incoming_first_fixation_duration']
        a.hist(values,bins=np.arange(0,plot_max+25,25),density=True,histtype='step',color=COLORS[group],lw=2.6,
               label=f'{group + (" (no target overlap)" if sensitivity and group=="DIS" else "")} (n={len(values):,})')
    a.set(title='A. Overall group comparison\nFirst fixation duration',
          xlabel='First fixation duration (ms)',ylabel='Density (per ms)',xlim=(0,plot_max))
    a.legend(frameon=False,fontsize=11 if sensitivity else 13)
    for row in medians.to_numpy():
        b.plot(range(4),row,color='.78',lw=1,zorder=1)
    for i,group in enumerate(GROUPS):
        b.scatter(np.full(n,i),medians[group],color=COLORS[group],s=30,zorder=3)
    b.plot(range(4),medians.median(),'ko-',lw=3,label='Median across subjects',zorder=4)
    b.set(xticks=range(4),xticklabels=GROUPS,ylabel='Median first fixation duration (ms)',
          title='B. Within-subject comparison\nMedian first fixation duration',xlim=(-.3,3.3),ylim=(0,None))
    b.legend(frameon=False,fontsize=11)
    for ax in [a,b]:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.15)
    status=lambda p:'significant' if p<.05 else 'not significant'
    footer=[f'Friedman: Q(3) = {f.statistic:.3f}; p = {f.pvalue:.4g} ({status(f.pvalue)}); {n} subjects.']
    for row in rows[1:]:
        footer.append(f"Wilcoxon {row['comparison'].replace(' / ',' vs ')} ({'one-sided, LWS > TR' if row['alternative']=='greater' else 'two-sided'}): {row['statistic_name']} = {row['statistic_value']:g}; "
                      f"p (Holm) = {row['p_adjusted']:.4g} ({status(row['p_adjusted'])}).")
        footer.append(f"Median paired difference (LWS minus comparison) = {row['median_difference_ms']:+.3f} ms.")
    if len(rows)==1:
        footer.append('No post-hoc comparisons performed.')
    footer.append('Holm: three LWS comparisons; no correction across features. Signed-rank inference assumes symmetric differences.')
    footer.append('Sensitivity: ID excludes response during first fixation (447/2,048 removed); LWS/TR/DIS unchanged.')
    fig.text(.5,.025,'\n'.join(footer),ha='center',va='bottom',fontsize=13,linespacing=1.4)
    fig.tight_layout(rect=[0,.36,1,1],w_pad=3)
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
