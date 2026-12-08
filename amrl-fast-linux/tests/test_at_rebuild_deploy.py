import torch
from amrl_fast.at_rebuild_deploy import ReconstructedGatePath
from amrl_fast.rebuilt_lstm import public_manual_lstm_cell


def tensors():
    torch.manual_seed(13)
    return (torch.randn(1,5), torch.randn(1,8), torch.randn(1,8),
            torch.randn(32,5), torch.randn(32,8), torch.randn(32))


def test_forced_never_rolls_back_on_violation():
    data=tensors()
    path=ReconstructedGatePath(lambda x,w: x @ w + 10,mode='forced',admitted=False)
    for _ in range(2): path(*data)
    a=path.audit()
    assert a['candidate_calls']==2 and a['standard_calls']==0 and a['violations']==2


def test_rejected_guard_executes_standard():
    data=tensors()
    def forbidden(*args): raise AssertionError('rejected candidate executed')
    path=ReconstructedGatePath(forbidden,mode='guarded',admitted=False)
    result=path(*data); expected=public_manual_lstm_cell(*data)
    assert all(torch.equal(a,b) for a,b in zip(result,expected))
    assert path.audit()['candidate_calls']==0 and path.audit()['guarded_fallback_calls']==1
    assert path.audit()['max_relative_l2_error'] is None


def test_runtime_violation_replaces_current_and_future_output():
    data=tensors()
    path=ReconstructedGatePath(lambda x,w: x @ w + 10,mode='guarded',admitted=True)
    expected=public_manual_lstm_cell(*data)
    for _ in range(2):
        result=path(*data)
        assert all(torch.equal(a,b) for a,b in zip(result,expected))
    a=path.audit()
    assert a['candidate_calls']==1 and a['violations']==1 and a['guarded_fallback_calls']==2


def test_nonfinite_violation_is_json_serializable():
    import json
    data=tensors()
    path=ReconstructedGatePath(lambda x,w: torch.full((x.shape[0],w.shape[1]),float('nan')),
                               mode='guarded',admitted=True)
    path(*data)
    assert path.audit()['nonfinite']==1 and path.audit()['max_abs_error'] is None
    json.dumps(path.audit(),allow_nan=False)
