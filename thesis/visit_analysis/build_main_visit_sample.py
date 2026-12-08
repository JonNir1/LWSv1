"""Build MAIN using three simultaneous upper thresholds from the initial sample."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    d = pd.read_csv(HERE/'helper_tables/visit_sample_initial_filtered.csv',float_precision='round_trip')
    columns = ['duration','num_fixations','incoming_amplitude']
    assert np.isfinite(d[columns]).all().all()
    thresholds = d[columns].mean()+3*d[columns].std(ddof=1)
    final = d.loc[~d[columns].gt(thresholds).any(axis=1)].reset_index(drop=True)
    output = HERE/'visit_sample_main_duration_count_amplitude_filtered.csv'
    if not output.exists():
        final.to_csv(output,index=False,encoding='utf-8-sig')
    pd.testing.assert_frame_equal(pd.read_csv(output,float_precision='round_trip'),final)
    print('MAIN verified:',len(final),'visits; thresholds:',thresholds.to_dict())


if __name__ == '__main__':
    main()
