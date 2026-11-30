from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_interface_profile_and_no_retained_predictions():
    a=AppTest.from_file(Path(__file__).resolve().parents[1]/'app.py',default_timeout=30).run()
    assert not a.exception and len(a.metric)==2
    before=a.metric[0].value
    a.slider[0].set_value(60)
    a.slider[1].set_value(8).run()
    assert not a.exception and a.metric[0].value!=before
    a.slider[4].set_value(1.).run()
    assert not a.exception and len(a.dataframe)==2
    table=a.dataframe[0].value
    assert (table['retained']==0).all()
    assert table['retained_error'].isna().all()
