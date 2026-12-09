from pathlib import Path
import json
import pandas as pd
from decision_lab.cli import main

ROOT=Path(__file__).resolve().parents[1]


def test_cli_smoke_and_report(tmp_path):
    out=tmp_path/'smoke'
    main(['run','--root',str(ROOT),'--config',str(ROOT/'configs/reference.json'),'--out',str(out),'--smoke'])
    m=json.loads((out/'metadata.json').read_text())
    assert m['test_weeks']==2 and m['policy_evaluations']==16
    assert len(pd.read_csv(out/'allocations.csv'))==224
    w=pd.read_csv(out/'weekly.csv')
    assert (w.regret>=0).all() and (w[w.policy=='oracle'].regret==0).all()
    assert len(list(out.glob('*.png')))==6
    assert '<img alt=' in (out/'report.html').read_text()
    main(['report','--out',str(out)])


def test_invalid_calibration_history(tmp_path):
    import pytest
    from decision_lab.experiment import run
    c=json.loads((ROOT/'configs/reference.json').read_text());c['test_start']=21
    with pytest.raises(ValueError):run(c,tmp_path,ROOT)
