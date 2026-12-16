"""Frozen candidate E5_03 evaluation only; does not change Registry or production."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from pipeline.lifecycle import tracking, config
from pipeline.evaluate import assess
from pipeline.validate import gate
from pipeline.evaluate_embeddings import check_holdout
from app.input_validation import validate_input
from app.embedding_features import MODEL_ID, REVISION
from app.fragment_features import FragmentFeatures

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    cfg = config()
    p = {k: ROOT / v for k,v in cfg['data'].items()}
    s = pd.read_csv(p['scenarios_path'])
    v1 = p['eval_path']; v2 = ROOT/'eval/eval_v2.csv'; v3 = ROOT/'eval/eval_v3.csv'
    read = lambda path: pd.read_csv(path, keep_default_na=False)
    cases = read(v3)
    others = [read(p['train_path']), read(p['validation_path']), read(v1), read(v2)]
    extra = ROOT/'data/train_e4_paraphrases.csv'
    if extra.exists(): others.append(read(extra))
    check_holdout(cases, others, s)
    if cases.label.value_counts().to_dict() != {'correct':30,'partial':30,'incorrect':30,'invalid':10}:
        raise ValueError('Unexpected v3 class counts')
    for r in cases.itertuples():
        if bool(validate_input(r.scenario_id,r.answer,s.scenario_id.tolist())) != (r.label=='invalid'):
            raise ValueError(f'Input/label mismatch: {r.id}')
    mlflow=tracking()
    from mlflow import sklearn as mlflow_sklearn
    run=mlflow.get_run(args.run_id)
    if run.info.status!='FINISHED' or run.data.tags.get('mlflow.runName')!='embedding_v2_e5_03':
        raise ValueError('Expected finished frozen E5_03 run')
    for key,path in p.items():
        if run.data.tags.get(key.replace('_path','_hash')) != sha(path):
            raise ValueError(f'Data hash mismatch: {path}')
    expected={'C':5,'reference_weight':.25,'semantic_weight':.25,'fragment_weight':.25}
    for key,value in expected.items():
        if float(run.data.params[key])!=value: raise ValueError(f'Parameter mismatch: {key}')
    if run.data.params.get('embedding_model')!=MODEL_ID or run.data.params.get('embedding_revision')!=REVISION:
        raise ValueError('Encoder mismatch')
    model=mlflow_sklearn.load_model(f'runs:/{args.run_id}/model')
    threshold=float(cfg['quality_gate']['min_macro_f1'])
    out=ROOT/'artifacts/e5_final_eval'; out.mkdir(parents=True,exist_ok=True)
    (out/'decision.json').unlink(missing_ok=True)
    rows=[]
    for name,path in [('regression_v1',v1),('regression_v2',v2),('holdout_v3_synthetic',v3)]:
        metrics,pred,matrix=assess(model,read(path),s,True)
        checks,passed=gate(metrics,threshold)
        pred_path=out/f'{name}_predictions.csv'; matrix_path=out/f'{name}_confusion_matrix.csv'
        pred.to_csv(pred_path,index=False); matrix.to_csv(matrix_path)
        with mlflow.start_run(run_name=f'e5_03_{name}') as ev:
            mlflow.set_tags({'source_run_id':args.run_id,'eval_hash':sha(path),'eval_set':name,'evaluation_only':'true'})
            mlflow.log_param('min_macro_f1',threshold)
            mlflow.log_metrics({**metrics,'gate_passed':int(passed)})
            for f in [path,pred_path,matrix_path,Path(__file__)]: mlflow.log_artifact(str(f))
            rows.append({'eval_set':name,'eval_hash':sha(path),'eval_run_id':ev.info.run_id,**metrics,'passed':bool(passed),'checks':checks})
    passed=all(r['passed'] for r in rows)
    result={'candidate_run_id':args.run_id,'threshold':threshold,'results':rows,'passed':passed,'expert_reviewed_v3':False,'evaluation_only':True}
    (out/'decision.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    table=pd.DataFrame(rows).drop(columns=['checks','eval_hash','eval_run_id'])
    table.to_csv(out/'metrics.csv',index=False)
    print(table.to_string(index=False)); print('EXPERIMENTAL GATE:', 'PASS' if passed else 'BLOCKED')
    raise SystemExit(0 if passed else 1)

if __name__=='__main__': main()
