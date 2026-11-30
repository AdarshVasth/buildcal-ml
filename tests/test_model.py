import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from model import simulate,features,fit,reliability,selective,summarize,setup,FEATURES


def test_generator_repeatable_and_separate_ids():
    a=simulate(100,17)
    pd.testing.assert_frame_equal(a,simulate(100,17))
    assert set(a)==set(FEATURES+['failed'])
    assert set(a.index).isdisjoint(simulate(100,23).index)
    assert set(a.failed)=={0,1}


@pytest.mark.parametrize('bad',[pd.DataFrame(),pd.DataFrame([[61,0,0,50]],columns=FEATURES),pd.DataFrame([[1.5,0,0,50]],columns=FEATURES),pd.DataFrame([[np.nan,0,0,50]],columns=FEATURES)])
def test_invalid_features(bad):
    with pytest.raises(ValueError): features(bad)


def test_reliability_hand_calculation_and_edges():
    table,ece=reliability([0,1],[.2,.8],2)
    assert ece==pytest.approx(.2)
    assert table['count'].tolist()==[1,1]
    edges,_=reliability([0,0,0,1,1],[0,.1,.2,.999,1],10)
    assert edges['count'].sum()==5
    assert edges.loc[9,'count']==2
    assert edges.loc[0,'count']==1
    assert edges.loc[3,'count']==0 and np.isnan(edges.loc[3,'observed_rate'])


def test_selective_hand_calculation_and_empty_case():
    r=selective([0,1,1,0],[.1,.8,.4,.6],.8)
    assert r=={'retained':2,'coverage':.5,'retained_error':0.}
    r=selective([0,1],[.3,.7],1.)
    assert r['retained']==0 and r['retained_error'] is None
    assert selective([0,1],[0,1],1.)['retained']==2


def test_score_validation():
    for y,p in [([],[]),([0],[np.nan]),([0],[1.1]),([2],[.4]),([0,1],[.2])]:
        with pytest.raises(ValueError): reliability(y,p)
    with pytest.raises(ValueError): selective([0],[.5],.4)
    with pytest.raises(ValueError): reliability([0],[.5],1)


def test_probability_metrics_match_hand_values():
    test=pd.DataFrame({'failed':[0,1]},index=['a','b'])
    pred=pd.DataFrame({'Known':[.2,.8]},index=test.index)
    r=summarize(test,pred).iloc[0]
    assert r.brier==pytest.approx(.04)
    assert r.log_loss==pytest.approx(-np.log(.8))
    assert r.accuracy==1
    with pytest.raises(ValueError): summarize(test,pred.iloc[::-1])


def test_calibration_does_not_refit_base_and_test_never_fits(monkeypatch):
    original=RandomForestClassifier.fit
    calls=[]
    def counted(self,x,y,*args,**kwargs):
        calls.append(len(x))
        return original(self,x,y,*args,**kwargs)
    monkeypatch.setattr(RandomForestClassifier,'fit',counted)
    import model as module
    original_fit=module.fit
    def checked(train,cal):
        assert all(str(i).startswith('s17-') for i in train.index)
        assert all(str(i).startswith('s23-') for i in cal.index)
        return original_fit(train,cal)
    monkeypatch.setattr(module,'fit',checked)
    m,train,cal,test=setup()
    assert calls==[4000]
    assert set(train.index).isdisjoint(cal.index)
    assert set(test.index).isdisjoint(set(train.index)|set(cal.index))
    trees=[t.tree_.threshold.copy() for t in m.raw.estimators_]
    pred=m.predict(test)
    assert calls==[4000]
    assert all(np.array_equal(a,t.tree_.threshold) for a,t in zip(trees,m.raw.estimators_))
    assert np.isfinite(pred).all().all() and ((pred>=0)&(pred<=1)).all().all()
    assert np.mean(np.abs(pred.iloc[:,0]-pred.iloc[:,1]))>.001
    assert m.raw.n_features_in_==4


def test_outcomes_affect_learning_and_reject_overlap():
    train,cal,test=simulate(300,17),simulate(200,23),simulate(100,31)
    m=fit(train,cal)
    changed=fit(train.assign(failed=1-train.failed),cal.assign(failed=1-cal.failed))
    assert np.mean(np.abs(m.predict(test).iloc[:,0]-changed.predict(test).iloc[:,0]))>.05
    with pytest.raises(ValueError): fit(train,train)
    with pytest.raises(ValueError): fit(train.assign(failed=0),cal)
