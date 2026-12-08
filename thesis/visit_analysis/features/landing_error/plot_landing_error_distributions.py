"""Additional percentage-bar A/B figures; read existing results, never rewrite them.

Each visit assignment has equal weight in A. Percentages sum to 100 within
each group. B and statistical text reuse the existing subject/results tables.
"""
from plot_landing_error import parse_paths
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GROUPS = ['DIS', 'LWS', 'TR']
COLORS = {'DIS': '#35964f', 'LWS': '#2866b8', 'TR': '#ec851b'}
def gaussian_density(values, grid, bandwidth):
    """Original shared-bandwidth Gaussian KDE, computed in small chunks."""
    values = np.asarray(values,float)
    result = np.empty(len(grid))
    for start in range(0,len(grid),25):
        z=(grid[start:start+25,None]-values[None,:])/bandwidth
        result[start:start+25]=np.exp(-.5*z*z).mean(axis=1)
    return result/(bandwidth*np.sqrt(2*np.pi))


def landing_data(sensitivity, input_dir, snapshot_dir):
    target = pd.read_csv(input_dir/'visit_sample_main_duration_count_amplitude_filtered.csv', float_precision='round_trip')
    dis_name = 'dis_visit_sample_sensitivity_no_target_overlap.csv' if sensitivity else 'dis_visit_sample_main_filtered.csv'
    dis = pd.read_csv(input_dir/dis_name, float_precision='round_trip')
    icons = pd.read_pickle(snapshot_dir/'icons.pkl')
    centers = icons[['subject','trial','icon','x','y']].rename(columns={'icon':'target','x':'object_x','y':'object_y'})
    target = target.merge(centers, on=['subject','trial','target'], how='left', validate='many_to_one')
    frames = [dis.assign(group='DIS')]
    frames += [target.loc[target[flag]].assign(group=group)
               for group, flag in [('LWS','is_lws'),('TR','is_target_return')]]
    data = pd.concat(frames, ignore_index=True)
    data['value'] = np.hypot(data.first_fixation_x-data.object_x,
                             data.first_fixation_y-data.object_y)*data.px2deg
    return data[['subject','group','value']]


def plot_feature(sensitivity, results, input_dir, snapshot_dir, output_dir, smoothed=False):
    stem = 'landing_error'
    name = 'Landing error'
    suffix = '_sensitivity' if sensitivity else ''
    style = 'smoothed' if smoothed else 'percentages'
    output = output_dir/'graphs'/f'{stem}{suffix}_{style}.png'
    if output.exists():
        raise FileExistsError(output)
    data = landing_data(sensitivity, input_dir, snapshot_dir)
    assert np.isfinite(data.value).all() and data.value.between(0,1.75).all()
    subject = pd.read_csv(output_dir/'results'/f'{stem}{suffix}_subject_medians.csv', index_col='subject', float_precision='round_trip')
    medians = subject[[g+'_median_DVA' for g in GROUPS]].copy()
    medians.columns = GROUPS
    computed = data.groupby(['subject','group']).value.median().unstack().reindex(index=medians.index, columns=GROUPS)
    np.testing.assert_allclose(computed, medians, rtol=1e-12, atol=1e-12)
    feature = name + (' (sensitivity: no target overlap)' if sensitivity else '')
    rows = results.loc[results.feature.eq(feature)]
    assert len(rows) == 3
    title = name
    xlabel = 'First fixation distance from object center (DVA)'
    plt.rcParams.update({'font.size':13, 'axes.titlesize':15})
    fig, (a,b) = plt.subplots(1,2,figsize=(18,9),gridspec_kw={'width_ratios':[1.4,1]})
    edges = np.linspace(0,1.75,8)
    if smoothed:
        # Same bandwidth rule as amplitude, pooled LWS/TR, shared by groups.
        pooled = data.loc[data.group.isin(['LWS','TR']),'value'].to_numpy()
        bandwidth = .9*min(pooled.std(ddof=1),np.subtract(*np.percentile(pooled,[75,25]))/1.349)*len(pooled)**(-.2)
        assert 0 < bandwidth < .3
        grid = np.linspace(0,1.75,501)
    for i, group in enumerate(['LWS','TR','DIS']):
        values = data.loc[data.group.eq(group),'value']
        counts, _ = np.histogram(values, bins=edges)
        assert counts.sum() == len(values)
        assert len(values) == subject[group+'_n_visits'].sum()
        assert len(values) == int(rows.iloc[0]['n_'+group])
        percentages = counts / len(values) * 100
        np.testing.assert_allclose(percentages.sum(),100)
        label = group + (' (no target overlap)' if sensitivity and group=='DIS' else '')
        if smoothed:
            # Reflect kernels at both bounds; do not extend the plotted support.
            density = (gaussian_density(values,grid,bandwidth)
                       + gaussian_density(values,-grid,bandwidth)
                       + gaussian_density(values,3.5-grid,bandwidth))
            area = np.trapezoid(density,grid)
            np.testing.assert_allclose(area,1,atol=1e-5)
            density /= area
            assert np.isfinite(density).all() and (density>=0).all()
            a.plot(grid,density,color=COLORS[group],lw=2.6,label=f'{label} (n={len(values):,})')
        else:
            a.bar(np.arange(7)+(i-1)*.26, percentages, width=.25,
                  color=COLORS[group], label=f'{label} (n={len(values):,})')
    a.set(title='A. Overall group comparison\n'+title, xlabel=xlabel)
    if smoothed:
        a.set(ylabel='Visit probability density (1/DVA)',xlim=(0,1.75),ylim=(0,None))
        a.text(.02,.98,f'Gaussian KDE; reflected boundaries; bandwidth = {bandwidth:.3f} DVA\nArea under each curve = 1',
               transform=a.transAxes,va='top',fontsize=10)
        print(stem, 'shared bandwidth (DVA):', bandwidth)
    else:
        a.set(ylabel='Visits within each group (%)', xticks=np.arange(7),
              xticklabels=[f'{lo:.2f}–{hi:.2f}' for lo,hi in zip(edges[:-1],edges[1:])])
    a.tick_params(axis='x',labelsize=11)
    a.legend(frameon=False,fontsize=11 if sensitivity else 13,
             loc='upper left',bbox_to_anchor=(0,.86) if smoothed else (0,1))
    for row in medians.to_numpy():
        b.plot(range(3),row,color='.78',lw=1,zorder=1)
    for i,group in enumerate(GROUPS):
        b.scatter(np.full(len(medians),i),medians[group],color=COLORS[group],s=30,zorder=3)
    b.plot(range(3),medians.median(),'ko-',lw=3,label='Median across subjects',zorder=4)
    b.set(xticks=range(3),xticklabels=GROUPS,ylabel=f'Median {name.lower()} (DVA)',
          title='B. Within-subject comparison\nMedian '+title.lower(),xlim=(-.3,2.3),ylim=(0,None))
    b.legend(frameon=False,fontsize=11)
    for ax in [a,b]:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.15)
        ax.set_axisbelow(True)
    status = lambda p: 'significant' if p<.05 else 'not significant'
    f = rows.loc[rows.test.eq('Friedman')].iloc[0]
    footer = [f'Friedman: Q(2) = {f.statistic_value:.3f}; p = {f.p_value:.4g} ({status(f.p_value)}); {int(f.n_subjects)} subjects.']
    for _, row in rows.loc[rows.test.eq('Wilcoxon signed-rank')].iterrows():
        alternative = 'one-sided, LWS > TR' if row.alternative=='greater' else 'two-sided'
        footer.append(f"Wilcoxon {row.comparison.replace(' / ',' vs ')} ({alternative}): {row.statistic_name} = {row.statistic_value:g}; p (Holm) = {row.p_adjusted:.4g} ({status(row.p_adjusted)}).")
        footer.append(f'Median paired difference (LWS minus comparison) = {row.median_difference_DVA:+.3f} DVA.')
    fig.text(.5,.24,'\n'.join(footer),ha='center',va='top',fontsize=16,linespacing=1.5)
    fig.tight_layout(rect=[0,.28,1,1],w_pad=3)
    fig.savefig(output,dpi=180)
    plt.close(fig)
    print('Verified percentages, subject medians and counts; saved:', output.name)


if __name__ == '__main__':
    paths = parse_paths()
    output_dir = paths.output_dir
    summary = output_dir / 'results_summary.csv'
    protected = list((output_dir / 'graphs').glob('*.png'))
    protected += list((output_dir / 'results').glob('*.csv')) + [summary]
    before = {path: hashlib.sha256(path.read_bytes()).digest() for path in protected}
    results = pd.read_csv(summary, float_precision='round_trip')
    for smoothed in (False, True):
        plot_feature(False, results, paths.input_dir, paths.snapshot_dir, output_dir, smoothed=smoothed)
    assert all(hashlib.sha256(path.read_bytes()).digest() == digest for path, digest in before.items())
