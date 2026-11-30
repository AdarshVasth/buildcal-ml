"""A three-way, train/calibration/test probability-calibration demonstration."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, log_loss, accuracy_score

FEATURES = ['changed_files', 'dependency_updates', 'recent_failures', 'coverage_percent']
BOUNDS = np.array([[0,60], [0,8], [0,5], [20,100]])


def features(frame):
    if not isinstance(frame, pd.DataFrame) or not set(FEATURES) <= set(frame.columns):
        raise ValueError('Expected four documented CI features')
    x = frame[FEATURES].to_numpy(dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Features must be nonempty and finite')
    if ((x < BOUNDS[:,0]) | (x > BOUNDS[:,1]) | (x != np.floor(x))).any():
        raise ValueError('Features must be integers inside documented bounds')
    return x


def labels(frame):
    if 'failed' not in frame or not frame.failed.isin([0,1]).all() or frame.failed.nunique() != 2:
        raise ValueError('Each fitting partition needs both binary outcome classes')
    return frame.failed.to_numpy(dtype=int)


def simulate(n=4000, seed=17):
    if not isinstance(n, int) or n < 20:
        raise ValueError('n must be an integer >=20')
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({'changed_files': rng.integers(0,61,n),
        'dependency_updates': rng.integers(0,9,n),
        'recent_failures': rng.integers(0,6,n),
        'coverage_percent': rng.integers(20,101,n)}, index=[f's{seed}-{i}' for i in range(n)])
    x = features(data)
    # Original illustrative probability rule, not a real CI failure model.
    logit = -2.5 + .035*x[:,0] + .22*x[:,1] + .45*x[:,2] - .025*(x[:,3]-50)
    logit += .7*((x[:,0] > 35) & (x[:,1] >= 4))
    p = 1/(1+np.exp(-logit))
    data['failed'] = rng.binomial(1,p)
    return data


@dataclass
class CalibratedBuilds:
    raw: RandomForestClassifier
    calibrated: CalibratedClassifierCV

    def predict(self, frame):
        x = features(frame)
        return pd.DataFrame({'Raw forest': self.raw.predict_proba(x)[:,1],
                             'Sigmoid calibrated': self.calibrated.predict_proba(x)[:,1]}, index=frame.index)


def fit(train, calibration):
    if not train.index.is_unique or not calibration.index.is_unique or set(train.index) & set(calibration.index):
        raise ValueError('Train and calibration row IDs must be unique and disjoint')
    x, y = features(train), labels(train)
    xc, yc = features(calibration), labels(calibration)
    if min(len(train),len(calibration)) < 50:
        raise ValueError('Need at least 50 rows in each fitting partition')
    raw = RandomForestClassifier(n_estimators=100, max_depth=7, min_samples_leaf=3,
                                 random_state=7, n_jobs=1)
    raw.fit(x,y)
    # FrozenEstimator ensures fit(calibration) does not refit the forest.
    calibrated = CalibratedClassifierCV(FrozenEstimator(raw), method='sigmoid')
    calibrated.fit(xc,yc)
    return CalibratedBuilds(raw,calibrated)


def validate_scores(y, p):
    y, p = np.asarray(y), np.asarray(p,dtype=float)
    if y.ndim != 1 or p.shape != y.shape or len(y)==0 or not np.isin(y,[0,1]).all():
        raise ValueError('Need equally sized nonempty binary labels and probability vector')
    if not np.isfinite(p).all() or ((p<0) | (p>1)).any():
        raise ValueError('Probabilities must be finite in [0,1]')
    return y.astype(int), p


def reliability(y, p, bins=10):
    y,p = validate_scores(y,p)
    if not isinstance(bins,int) or bins<2 or bins>20:
        raise ValueError('Use 2–20 equal-width bins')
    ids = np.minimum((p*bins).astype(int), bins-1)  # probability 1 goes in last bin
    rows=[]
    for b in range(bins):
        chosen=ids==b
        rows.append({'bin':b, 'left':b/bins, 'right':(b+1)/bins, 'count':int(chosen.sum()),
            'mean_probability':float(p[chosen].mean()) if chosen.any() else np.nan,
            'observed_rate':float(y[chosen].mean()) if chosen.any() else np.nan})
    table=pd.DataFrame(rows)
    nonempty=table['count']>0
    ece=float(np.sum(table.loc[nonempty,'count']/len(y)*np.abs(table.loc[nonempty,'mean_probability']-table.loc[nonempty,'observed_rate'])))
    return table,ece


def selective(y,p,cutoff=.8):
    y,p=validate_scores(y,p)
    if not .5<=cutoff<=1:
        raise ValueError('Confidence cutoff must be in [0.5,1]')
    keep=np.maximum(p,1-p)>=cutoff
    predicted=(p>=.5).astype(int)
    return {'retained':int(keep.sum()), 'coverage':float(keep.mean()),
            'retained_error':float(np.mean(predicted[keep]!=y[keep])) if keep.any() else None}


def summarize(test,predictions,cutoff=.8):
    if not test.index.equals(predictions.index):
        raise ValueError('Ordered test and prediction row IDs must match')
    y=labels(test)
    rows=[]
    for name in predictions:
        p=predictions[name].to_numpy()
        _,ece=reliability(y,p)
        rows.append({'model':name, 'brier':float(brier_score_loss(y,p,scale_by_half=True)),
            'log_loss':float(log_loss(y,p,labels=[0,1])),
            'accuracy':float(accuracy_score(y,p>=.5)), 'ece_10_bins':ece,
            **selective(y,p,cutoff)})
    return pd.DataFrame(rows).set_index('model')


def setup():
    train,calibration,test=simulate(4000,17),simulate(1500,23),simulate(1500,31)
    return fit(train,calibration),train,calibration,test
