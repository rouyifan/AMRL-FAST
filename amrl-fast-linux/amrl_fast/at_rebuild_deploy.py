"""Auditable experimental recurrent replacement; not historical AT-v1/v2."""
import torch
from .rebuilt_lstm import _gate_update


class ReconstructedGatePath:
    """Replace only hidden @ weight_hh.T; observe every candidate call.

    `forced` never falls back; errors propagate. `guarded` executes candidate
    only after external admission and permanently falls back after a violation.
    Monitoring synchronizes and adds cost, so timings include instrumentation.
    """
    def __init__(self, candidate, *, mode, admitted, relative_limit=5e-3, absolute_limit=0.1):
        if mode not in ('forced', 'guarded'):
            raise ValueError('mode must be forced or guarded')
        self.candidate = candidate
        self.mode = mode
        self.admitted = bool(admitted)
        self.active = self.admitted
        self.relative_limit = relative_limit
        self.absolute_limit = absolute_limit
        self.counts = dict(total_calls=0, candidate_calls=0, standard_calls=0,
                           guarded_fallback_calls=0, violations=0, nonfinite=0,
                           max_abs_error=0.0, max_relative_l2_error=0.0)

    def __call__(self, inputs, hidden, cell, weight_ih, weight_hh, bias):
        c = self.counts
        c['total_calls'] += 1
        if self.mode == 'guarded' and not self.active:
            c['standard_calls'] += 1
            c['guarded_fallback_calls'] += 1
            recurrent = hidden @ weight_hh.t()
        else:
            # No exception handler: a forced run must never silently fall back.
            recurrent = self.candidate(hidden, weight_hh.t())
            c['candidate_calls'] += 1
            with torch.no_grad():
                reference = hidden.detach() @ weight_hh.detach().t()
                error = recurrent.detach() - reference
                finite = bool(torch.isfinite(recurrent).all().item() and
                              torch.isfinite(reference).all().item() and
                              torch.isfinite(error).all().item())
                absolute = float(error.abs().max().item())
                relative = float((torch.linalg.vector_norm(error) /
                                  torch.linalg.vector_norm(reference).clamp_min(1e-12)).item())
                violation = not finite or not (absolute <= self.absolute_limit and relative <= self.relative_limit)
                c['nonfinite'] += int(not finite)
                if finite:
                    c['max_abs_error'] = max(c['max_abs_error'], absolute)
                    c['max_relative_l2_error'] = max(c['max_relative_l2_error'], relative)
                if violation:
                    c['violations'] += 1
                    if self.mode == 'guarded':
                        # Guarded mode applies the safe value for this call.
                        self.active = False
                        c['standard_calls'] += 1
                        c['guarded_fallback_calls'] += 1
                        recurrent = hidden @ weight_hh.t()
        gates = inputs @ weight_ih.t()
        gates = gates + recurrent
        gates = gates + bias
        return _gate_update(gates, cell)

    def audit(self):
        return {**self.counts, 'mode': self.mode, 'admitted': self.admitted,
                'max_abs_error': None if self.counts['nonfinite'] or not self.counts['candidate_calls'] else self.counts['max_abs_error'],
                'max_relative_l2_error': None if self.counts['nonfinite'] or not self.counts['candidate_calls'] else self.counts['max_relative_l2_error'],
                'active_at_end': self.mode == 'forced' or self.active,
                'guard_active_at_end': self.active if self.mode == 'guarded' else None,
                'relative_limit': self.relative_limit,
                'absolute_limit': self.absolute_limit,
                'violation_rate_among_candidate_calls': (self.counts['violations'] /
                    self.counts['candidate_calls'] if self.counts['candidate_calls'] else None)}
