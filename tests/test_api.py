import pytest
pytest.importorskip('fastapi');pytest.importorskip('httpx')
from fastapi.testclient import TestClient
from decision_lab.api import app

client=TestClient(app)
PAYLOAD={'budget':5,'daily_caps':[4,3],'lower':[0]*4,'upper':[4]*4,'shortage':[2,5,2,5],'excess':[.7]*4,'booking':[.25]*4,'scenarios':[[1,3,2,4],[2,2,1,3]]}

def test_health():assert client.get('/health').json()=={'status':'ok'}

@pytest.mark.parametrize('risk',[0.,.35])
def test_plan(risk):
    r=client.post('/plan',json={**PAYLOAD,'risk_weight':risk});assert r.status_code==200,r.text
    x=r.json()['allocation'];assert sum(x)<=5 and sum(x[:2])<=4 and sum(x[2:])<=3

@pytest.mark.parametrize('patch',[{'budget':-1},{'scenarios':[[1,2]]},{'lower':[2]*4},{'upper':[10001]*4},{'scenarios':[[-1,1,1,1]]}])
def test_reject_bad_input(patch):assert client.post('/plan',json={**PAYLOAD,**patch}).status_code==422
