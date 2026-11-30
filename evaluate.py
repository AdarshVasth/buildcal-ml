import json
from pathlib import Path
from model import setup,summarize,reliability

if __name__=='__main__':
    m,train,cal,test=setup()
    predictions=m.predict(test)
    summary=summarize(test,predictions)
    metrics={'train_rows':len(train),'calibration_rows':len(cal),'test_rows':len(test),
             'confidence_cutoff':.8,'metrics':summary.reset_index().to_dict('records')}
    out=Path(__file__).resolve().parent/'data';out.mkdir(exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    train.head(100).to_csv(out/'sample_train.csv',index_label='synthetic_row')
    test.join(predictions).head(100).to_csv(out/'sample_test_predictions.csv',index_label='synthetic_row',float_format='%.6f')
    tables=[]
    for name in predictions:
        table,_=reliability(test.failed,predictions[name]);tables.append(table.assign(model=name))
    import pandas as pd
    pd.concat(tables,ignore_index=True).to_csv(out/'reliability_bins.csv',index=False,float_format='%.6f')
    print(json.dumps(metrics,indent=2,allow_nan=False))
