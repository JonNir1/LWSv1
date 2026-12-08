"""Select MAIN identification visits with no response during the first fixation.
Inclusive overlap boundaries; retain whole visits and all original MAIN columns.
"""
from pathlib import Path
import pandas as pd
BASE = Path(__file__).resolve().parents[1]
KEY = ['subject','trial','eye','target','visit']
def main():
    original = pd.read_csv(BASE/'identification_visits_main.csv',float_precision='round_trip')
    audit = pd.read_csv(BASE/'helper_tables/identification_response_timing_by_visit.csv')
    assert not original.duplicated(KEY).any() and not audit.duplicated(KEY).any()
    joined = original[KEY].merge(audit,on=KEY,how='left',validate='one_to_one')
    assert joined.in_existing_main.eq(True).all()
    assert joined.any_response_overlaps_first_fixation.notna().all()
    assert joined.any_response_overlaps_first_fixation.eq(joined.own_hit_overlaps_first_fixation).all()
    clean = original.loc[~joined.any_response_overlaps_first_fixation.to_numpy()].reset_index(drop=True)
    assert len(original)==2048 and len(clean)==1601
    assert set(clean.subject)==set(original.subject)
    output=BASE/'identification_visits_main_no_first_fixation_response.csv'
    if output.exists():
        pd.testing.assert_frame_equal(pd.read_csv(output,float_precision='round_trip'),clean)
    else:
        clean.to_csv(output,index=False)
    pd.testing.assert_frame_equal(pd.read_csv(output,float_precision='round_trip'),clean)
    print('Retained:',len(clean),'Removed:',len(original)-len(clean),'Subjects:',clean.subject.nunique())
    print('ID visits per subject:',clean.groupby('subject').size().to_dict())
if __name__=='__main__':
    main()
