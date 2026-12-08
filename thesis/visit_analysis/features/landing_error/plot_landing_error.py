"""Updated landing_error A/B + statistics; ONE figure from the current MAIN samples.

Definition and histogram adapted from statistics/landing_error/analyze_landing_error.py;
statistics/landing_error/analyze_landing_error.py (paired exact Wilcoxon + Holm),
and scripts/plot_feature_presentations.py (large statistical footer).
Visit assignments retained, including shared incoming events; no extra filtering.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import friedmanchisquare, wilcoxon, rankdata, skew
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FEATURE_DIR = Path(__file__).resolve().parent
GROUPS = ['DIS','LWS','TR']
COLORS = {'DIS':'#35964f','LWS':'#2866b8','TR':'#ec851b'}


def parse_paths():
    parser = ArgumentParser(description="Generate landing error figures and tables.")
    parser.add_argument("--input-dir", type=Path, default=FEATURE_DIR.parents[1])
    parser.add_argument("--output-dir", type=Path, default=FEATURE_DIR)
    parser.add_argument("--snapshot-dir", type=Path,
                        default=FEATURE_DIR.parents[2] / "data_snapshot")
    return parser.parse_args()


def main(sensitivity=False, *, input_dir=FEATURE_DIR.parents[1], output_dir=FEATURE_DIR, snapshot_dir=FEATURE_DIR.parents[2] / "data_snapshot"):
    feature='Landing error (sensitivity: no target overlap)' if sensitivity else 'Landing error'
    stem='landing_error_sensitivity' if sensitivity else 'landing_error'
    output=output_dir/'graphs'/f'{stem}.png'
    if output.exists():
        raise FileExistsError(output)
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
    icons=pd.read_pickle(snapshot_dir/'icons.pkl')
    centers=icons[['subject','trial','icon','x','y']].rename(columns={'icon':'target','x':'object_x','y':'object_y'})
    targets=targets.merge(centers,on=['subject','trial','target'],how='left',validate='many_to_one')
    for frame in [targets,dis]:
        coords=['first_fixation_x','first_fixation_y','object_x','object_y','px2deg']
        assert np.isfinite(frame[coords]).all().all() and frame.px2deg.gt(0).all()
        distance=np.hypot(frame.first_fixation_x-frame.object_x,frame.first_fixation_y-frame.object_y)*frame.px2deg
        if 'landing_error_DVA' in frame:
            np.testing.assert_allclose(distance,frame.landing_error_DVA)
        frame['incoming_landing_error']=distance
        assert distance.between(0,1.75+1e-9).all()
    columns=['subject','trial','eye','first_fixation_event','incoming_landing_error']
    frames=[dis[columns].assign(group='DIS')]
    for group,flag in [('LWS','is_lws'),('TR','is_target_return')]:
        frames.append(targets.loc[targets[flag],columns].assign(group=group))
    data=pd.concat(frames,ignore_index=True)
    medians=data.groupby(['subject','group']).incoming_landing_error.median().unstack().reindex(columns=GROUPS)
    counts=data.groupby(['subject','group']).size().unstack().reindex(columns=GROUPS)
    assert medians.notna().all().all(), 'Review missing subject/group before testing'
    assert counts.gt(0).all().all()
    summary=pd.DataFrame(index=medians.index)
    for group in GROUPS:
        summary[group+'_median_DVA']=medians[group]
        summary[group+'_n_visits']=counts[group]
        summary[group+'_rank']=medians.rank(axis=1,method='average')[group]
    results_folder=output_dir/'results'
    results_folder.mkdir(parents=True,exist_ok=True)
    summary_name=stem+'_subject_medians.csv'
    summary.to_csv(results_folder/summary_name)
    f=friedmanchisquare(*(medians[g].to_numpy() for g in GROUPS))
    # Independent Friedman formula including tie correction.
    ranks=np.array([rankdata(row) for row in medians.to_numpy()])
    n=len(medians); k=3
    tie_sum=sum(sum(c**3-c for c in np.unique(row,return_counts=True)[1]) for row in medians.to_numpy())
    q=(12/(n*k*(k+1))*(ranks.sum(axis=0)**2).sum()-3*n*(k+1))/(1-tie_sum/(n*(k**3-k)))
    np.testing.assert_allclose(f.statistic,q)
    notes=('First fixation position to associated object center, in DVA; current MAIN visits, '
           'all object assignments retained, including shared first fixations. No legacy feature-specific exclusions. '
           'DIS uses each assigned object, not the nearest object only. Panel A: 0.05-DVA bins. '
           'DIS-specific trimming; negative-skew paired differences, signed-rank symmetry uncertain; no correction across features; not causal or classification inference.')
    notes+=' Updated 2026-10-22: main DIS includes target-overlapping visits.'
    if sensitivity:
        notes+=' Sensitivity removes whole target-overlapping DIS visits; same thresholds; LWS/TR unchanged.'
    common=dict(feature=feature,summary_measure='Subject median landing error (DVA)',n_subjects=n,
                input_table='results/'+summary_name,
                software=f'SciPy {scipy.__version__}; statsmodels Holm',notes=notes,
                dis_input_table=dis_path.name,target_input_table=target_path.name,
                n_DIS=len(dis),n_LWS=int(targets.is_lws.sum()),n_TR=int(targets.is_target_return.sum()),
                analysis_variant='sensitivity_no_target_overlap' if sensitivity else 'main')
    rows=[dict(common,test='Friedman',comparison='DIS / LWS / TR',n_groups=3,
               statistic_name='Q',statistic_value=float(f.statistic),df=2,p_value=float(f.pvalue),
               p_method='Asymptotic chi-square',status='Exploratory')]
    if f.pvalue<.05:
        for other in ['TR','DIS']:
            diff=(medians.LWS-medians[other]).to_numpy()
            nonzero=diff[diff!=0]
            r=rankdata(abs(nonzero))
            alternative='greater' if other=='TR' else 'two-sided'
            positive=r[nonzero>0].sum()
            w_stat=positive if other=='TR' else min(positive,r[nonzero<0].sum())
            integer_ranks=np.rint(2*r).astype(int)
            ways=np.zeros(integer_ranks.sum()+1,dtype=np.int64); ways[0]=1
            for rank in integer_ranks:
                ways[rank:]+=ways[:-rank].copy()
            p_exact=(ways[int(round(2*positive)):].sum()/2**len(nonzero) if other=="TR" else min(1.,2*ways[:int(round(2*w_stat))+1].sum()/2**len(nonzero)))
            if len(nonzero)==len(diff) and len(np.unique(abs(diff)))==len(diff):
                np.testing.assert_allclose(p_exact,wilcoxon(diff,alternative=alternative,method="exact").pvalue)
            from types import SimpleNamespace
            w=SimpleNamespace(statistic=w_stat,pvalue=p_exact)
            rows.append(dict(common,test='Wilcoxon signed-rank',comparison=f'LWS / {other}',n_groups=2,
                statistic_name='W+' if other=='TR' else 'W',statistic_value=float(w.statistic),p_value=float(w.pvalue),
                p_method=f'Exact conditional sign enumeration; {alternative}; average tied ranks; zeros omitted',
                alternative=alternative,
                median_difference_DVA=float(np.median(diff)),n_positive=int((diff>0).sum()),
                n_negative=int((diff<0).sum()),n_zero=int((diff==0).sum()),
                difference_skewness=float(skew(diff,bias=False)),status='Conditional on signed-rank symmetry',
                correction='Holm',correction_family=feature+': two LWS comparisons',
                difference_direction=f'LWS minus {other}'))
        raw=np.array([r['p_value'] for r in rows[1:]])
        adjusted=multipletests(raw,method='holm')[1]
        order=np.argsort(raw)
        np.testing.assert_allclose(adjusted[order],np.minimum(1,np.maximum.accumulate(raw[order]*[2,1])))
        for row,p in zip(rows[1:],adjusted):
            row['p_adjusted']=p
            row['reject_at_0_05']=bool(p<.05)
    path=output_dir/'results_summary.csv'
    results=pd.DataFrame(rows)
    if path.exists():
        previous=pd.read_csv(path,float_precision='round_trip')
        retained=previous.loc[previous.feature.ne(feature)&previous.feature.ne('Landing error (reduced DIS)')]
        results=pd.concat([retained,results],ignore_index=True)
    results.to_csv(path,index=False)
    plt.rcParams.update({'font.size':13,'axes.titlesize':15})
    fig,(a,b)=plt.subplots(1,2,figsize=(18,9),gridspec_kw={'width_ratios':[1.4,1]})
    for group in ['LWS','TR','DIS']:
        values=data.loc[data.group.eq(group),'incoming_landing_error']
        a.hist(values,bins=np.linspace(0,1.75,36),density=True,histtype='step',color=COLORS[group],lw=2.6,
               label=f'{group + (" (no target overlap)" if sensitivity and group=="DIS" else "")} (n={len(values):,})')
    a.set(title='A. Overall group comparison\nLanding error',
          xlabel='First fixation distance from object center (DVA)',ylabel='Density (per DVA)',xlim=(0,1.75))
    a.legend(frameon=False,fontsize=11 if sensitivity else 13)
    for row in medians.to_numpy():
        b.plot(range(3),row,color='.78',lw=1,zorder=1)
    for i,group in enumerate(GROUPS):
        b.scatter(np.full(n,i),medians[group],color=COLORS[group],s=30,zorder=3)
    b.plot(range(3),medians.median(),'ko-',lw=3,label='Median across subjects',zorder=4)
    b.set(xticks=range(3),xticklabels=GROUPS,ylabel='Median landing error (DVA)',
          title='B. Within-subject comparison\nMedian landing error',xlim=(-.3,2.3),ylim=(0,None))
    b.legend(frameon=False,fontsize=11)
    for ax in [a,b]:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.15)
    status=lambda p:'significant' if p<.05 else 'not significant'
    footer=[f'Friedman: Q(2) = {f.statistic:.3f}; p = {f.pvalue:.4g} ({status(f.pvalue)}); {n} subjects.']
    for row in rows[1:]:
        footer.append(f"Wilcoxon {row['comparison'].replace(' / ',' vs ')} ({'one-sided, LWS > TR' if row['alternative']=='greater' else 'two-sided'}): {row['statistic_name']} = {row['statistic_value']:g}; "
                      f"p (Holm) = {row['p_adjusted']:.4g} ({status(row['p_adjusted'])}).")
        footer.append(f"Median paired difference (LWS minus comparison) = {row['median_difference_DVA']:+.3f} DVA.")
    if len(rows)==1:
        footer.append('No post-hoc comparisons performed.')
    fig.text(.5,.24,'\n'.join(footer),ha='center',va='top',fontsize=16,linespacing=1.5)
    fig.tight_layout(rect=[0,.28,1,1],w_pad=3)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('wb') as handle:
        fig.savefig(handle,format='png',dpi=180)
    plt.close(fig)
    print(pd.DataFrame(rows).drop(columns=['notes','software','input_table']).to_string(index=False))
    print('Counts:',data.groupby('group').size().to_dict())
    print('Repeated first-event assignments:',data.groupby('group').apply(
        lambda x:int(x.duplicated(['subject','trial','eye','first_fixation_event']).sum())).to_dict())
    print('Saved:',output)


if __name__=='__main__':
    paths = vars(parse_paths())
    main(**paths)
    main(sensitivity=True, **paths)
