from pathlib import Path

import pytest
import torch

from amrl_fast.at_rebuild_reference import AnalyticBackwardAlphaTensor, SingleRowAlphaTensorReference


FACTORS = Path(__file__).resolve().parents[1] / 'artifacts' / 'at_public_screen' / 'AT-GPU-49.npz'
pytestmark = pytest.mark.skipif(not FACTORS.is_file(), reason='Run CPU public factor screening first')


def test_factorized_forward_and_reference_autograd():
    torch.manual_seed(17)
    backend = SingleRowAlphaTensorReference(FACTORS).double()
    left = torch.randn(1, 8, dtype=torch.double, requires_grad=True)
    right = torch.randn(8, 12, dtype=torch.double, requires_grad=True)
    actual = backend(left, right)
    torch.testing.assert_close(actual, left @ right, rtol=1e-12, atol=1e-12)
    assert torch.autograd.gradcheck(backend, (left, right))


def test_analytic_backward_and_second_order():
    torch.manual_seed(18)
    backend = SingleRowAlphaTensorReference(FACTORS).double()
    left = torch.randn(1, 4, dtype=torch.double, requires_grad=True)
    right = torch.randn(4, 4, dtype=torch.double, requires_grad=True)
    fn = lambda a, b: AnalyticBackwardAlphaTensor.apply(a, b, backend)
    assert torch.autograd.gradcheck(fn, (left, right))
    assert torch.autograd.gradgradcheck(fn, (left, right))


def test_recurrent_shape_and_reject_unsupported_inputs():
    torch.manual_seed(19)
    backend = SingleRowAlphaTensorReference(FACTORS).float()
    left, right = torch.randn(1, 256), torch.randn(256, 1024)
    torch.testing.assert_close(backend(left, right), left @ right, rtol=1e-4, atol=2e-4)
    with pytest.raises(ValueError):
        backend(torch.randn(2, 256), right)
