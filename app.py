import numpy as np
import pandas as pd
import streamlit as st
from model import setup, summarize, reliability, FEATURES

st.set_page_config(page_title='BuildCal ML', page_icon='🎯', layout='wide')
st.title('BuildCal ML')
st.caption('A probability-calibration lab on original fictional CI builds · runs locally')
st.info('A predicted 80% failure probability is useful only if comparable builds fail about 80% of the time. Compare a trained forest with a separately fitted sigmoid calibrator. No real build systems are connected.')

@st.cache_resource
def trained():
    return setup()

models,train,calibration,test=trained()
left,right=st.columns([1,2])
with left:
    st.subheader('Fictional build profile')
    files=st.slider('Changed files',0,60,20)
    deps=st.slider('Dependency updates',0,8,2)
    failures=st.slider('Failures in previous five builds',0,5,1)
    coverage=st.slider('Previous test coverage (%)',20,100,75)
    profile=pd.DataFrame([[files,deps,failures,coverage]],columns=FEATURES)
    p=models.predict(profile).iloc[0]
    st.metric('Raw failure probability',f'{p.iloc[0]:.1%}')
    st.metric('Calibrated failure probability',f'{p.iloc[1]:.1%}')
    st.caption('Estimates learned from synthetic builds; not an individual guarantee or an operational recommendation.')
with right:
    st.subheader('Untouched test partition')
    cutoff=st.slider('Confidence cutoff for retaining a prediction',.5,1.,.8,.05)
    predictions=models.predict(test)
    summary=summarize(test,predictions,cutoff)
    st.dataframe(summary.round(4))
    st.caption('Brier / log loss / ECE: lower is better. Retain when max(p,1−p) ≥ cutoff. Retained error is undefined when no rows remain. The cutoff is an exploration control, not a validated release policy.')
    parts=[]
    for name in predictions:
        table,_=reliability(test.failed,predictions[name])
        parts.append(table.assign(model=name))
    bins=pd.concat(parts,ignore_index=True)
    reference=pd.DataFrame({'mean_probability':np.linspace(0,1,11),'observed_rate':np.linspace(0,1,11),'model':'Ideal reference'})
    st.subheader('Reliability by ten equal-width bins')
    st.scatter_chart(pd.concat([bins,reference],ignore_index=True).dropna(subset=['mean_probability','observed_rate']),x='mean_probability',y='observed_rate',color='model')
    st.caption('Points near the ideal diagonal indicate agreement at this binning. Small bin counts are noisy; this is a descriptive diagnostic, not proof of calibration.')
    st.dataframe(bins.round(4))
    st.download_button('Download comparison JSON',summary.reset_index().to_json(orient='records',indent=2),'buildcal-comparison.json','application/json')
with st.expander('Protocol and limitations'):
    st.write('4,000 train rows (seed 17), 1,500 calibration rows (23), 1,500 test rows (31). The forest is fitted only on train; FrozenEstimator prevents refitting it on calibration. No test labels fit either component. No parameters were selected by searching test metrics.')
    st.write('Ten-bin ECE depends on the binning and sample. Calibration can worsen metrics; it cannot fix missing features, distribution shift or noisy outcomes. Exploring cutoffs on this test set makes it a validation set; assess a final choice on fresh data. No significance test, calibration guarantee, uncertainty interval or real CI validation is provided.')
