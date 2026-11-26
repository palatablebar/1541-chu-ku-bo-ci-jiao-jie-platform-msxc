import pytest
from math import isfinite
from waveclerk.entry import app
from waveclerk.pipeline import execute, open_fixture, preview

ROUTE = '/api/waveclerk'


def test_preset_workbench_has_real_business_rows():
    output = app.test_client().get(ROUTE+'/overview').get_json()
    assert len(output['metrics']) == 5 and len(output['sections']) == 8
    assert len(output['rows']) >= 10
    assert output['model'] == 'Huber 稳健时长回归'


def test_scenario_reallocates_business_capacity():
    test_client = app.test_client()
    tight = test_client.post(ROUTE+'/run',json={'capacity':1}).get_json()
    wide = test_client.post(ROUTE+'/run',json={'capacity':60,'strategy':'focus'}).get_json()
    assert tight['feature_stamp'] == wide['feature_stamp']
    assert tight['rows'] != wide['rows']
    assert tight['run_id'] != wide['run_id']


def test_windows_refuse_bad_document():
    response = app.test_client().post(ROUTE+'/run',json={'records':[{}]})
    assert response.status_code == 422 and response.get_json()['code'] == 'INVALID_BATCH'


def test_exact_health_and_template_match():
    test_client = app.test_client()
    assert test_client.get('/health').get_json() == {'status':'ok','service':'waveclerk'}
    assert '出库波次交接台' in test_client.get('/').get_data(as_text=True)
    assert test_client.get('/static/desk.js').status_code == 200


def test_entered_data_matches_preset_when_identical():
    result = app.test_client().post(ROUTE+'/run',json=open_fixture())
    assert result.status_code == 200
    assert result.get_json()['run_id'] == preview()['run_id']


def test_input_order_cannot_change_disposition():
    dataset = open_fixture()
    forward = execute(dataset['records'])
    backward = execute(list(reversed(dataset['records'])))
    assert forward['run_id'] == backward['run_id']
    assert forward['rows'] == backward['rows']


def test_held_waves_preserve_order_independent_disposition():
    dataset = open_fixture()
    held = {'WAV-1246', 'WAV-1247', 'WAV-1250'}
    records = [({**row, 'observed': False} if row['key'] in held else dict(row)) for row in dataset['records']]
    forward = execute(records)
    backward = execute(list(reversed(records)))
    assert forward['run_id'] == backward['run_id']
    assert forward['rows'] == backward['rows']
    assert forward['sections'][3]['records'] == backward['sections'][3]['records']
    assert forward['sections'][4]['records'] == backward['sections'][4]['records']


def test_workbench_shows_estimates_and_held_replay_without_counting_them():
    dataset = open_fixture()
    held = {'WAV-1246', 'WAV-1247', 'WAV-1250'}
    records = [({**row, 'observed': False} if row['key'] in held else dict(row)) for row in dataset['records']]
    output = execute(records)
    estimates = {row['key']: row['estimate'] for row in output['rows']}
    assert set(held) & estimates.keys() == set()  # 留架单在回放段，不在当班。
    replay = output['sections'][4]['records']
    held_rows = [row for row in replay if '回放判定' in row]
    assert {row['留架单'] for row in held_rows} == held
    assert all(row['回放判定'] in {'迟到', '待定'} and row['是否计入平均误差'] is False for row in held_rows)
    summary = next(row for row in replay if row.get('核验') == '留架单')
    assert summary['迟到'] + summary['待定'] == len(held)
    assert all(isfinite(row['estimate']) for row in output['rows'])


def test_changed_profile_fetches_matching_stage():
    web = app.test_client()
    run = web.post(ROUTE+'/run',json={'capacity':6, 'strategy':'focus'}).get_json()
    found = web.get(ROUTE+'/stages/'+run['sections'][6]['key']+'?capacity=6&strategy=focus')
    assert found.status_code == 200
    assert found.get_json() == {**run['sections'][6],'run_id':run['run_id']}


@pytest.mark.parametrize('capacity',[0,True,61,None,'8',3.5])
def test_capacity_type_check(capacity):
    response = app.test_client().post(ROUTE+'/run',json={'capacity':capacity})
    assert response.status_code == 422
