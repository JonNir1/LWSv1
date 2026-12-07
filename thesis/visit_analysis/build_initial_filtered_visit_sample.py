"""Keep visits with all audited feature inputs, except directionness.

Uses the availability audit only; no quality/outlier filtering.
Preserves the original visit_sample.csv.
"""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
KEYS = ['subject', 'trial', 'eye', 'target', 'visit']
FEATURES = [
    'Incoming amplitude', 'Incoming duration', 'Incoming azimuth',
    'Landing error', 'Minimum object distance', 'RMS object distance',
    'Visit duration', 'Total fixation time', 'Mean fixation duration',
    'Fixation count', 'First fixation duration',
]


def main():
    sample = pd.read_csv(HERE / 'helper_tables/visit_sample.csv', float_precision='round_trip')
    audit = pd.read_csv(HERE / 'helper_tables/feature_availability_by_visit.csv')
    assert not sample.duplicated(KEYS).any()
    assert not audit.duplicated(KEYS).any()
    assert len(sample) == len(audit)
    matched = sample[KEYS].merge(audit[KEYS + FEATURES], on=KEYS,
                                how='left', validate='one_to_one', indicator=True)
    assert matched['_merge'].eq('both').all()
    assert matched[KEYS].equals(sample[KEYS])
    keep = matched[FEATURES].eq('available').all(axis=1)
    complete = sample.loc[keep].copy()
    assert complete.is_valid_trial.eq(True).all()
    assert not any('outlier' in col for col in complete)
    output = HERE / 'helper_tables/visit_sample_initial_filtered.csv'
    if output.exists():
        raise FileExistsError(f'Review before replacing {output}')
    complete.to_csv(output, index=False, encoding='utf-8-sig')
    saved = pd.read_csv(output, float_precision='round_trip')
    pd.testing.assert_frame_equal(saved, complete.reset_index(drop=True))
    print(f'Before: {len(sample)}; removed: {int((~keep).sum())}; retained: {len(complete)}')
    print('Retained classification flags:', complete[['is_lws','is_target_return','is_identification']].sum().to_dict())
    print('Saved and verified:', output)


if __name__ == '__main__':
    main()
