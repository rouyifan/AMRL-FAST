#!/usr/bin/env python3
"""Development-only original-AMRL compiler/graph comparison, no AT backend.

Compilation timing is the inclusive latency of the first call for each observed
input signature, not pure compiler CPU time. The initial screen does not claim
to compile every dynamic part of SB3, nor to reproduce missing AT kernels.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import amrl_fast.experiment as experiment
import amrl_fast.rebuilt_lstm as recurrent
from amrl_fast.agent import AMRLAgent
from amrl_fast.base_agent_backend import CudaGraphPolicyBodyBackend


def signature(args):
    return (torch.is_grad_enabled(), tuple((tuple(x.shape), str(x.dtype), x.requires_grad)
            for x in args if isinstance(x, torch.Tensor)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['baseline', 'compile', 'cuda-graph'], required=True)
    parser.add_argument('--environment', default='CartPole-v1')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--interval', type=int, default=10000)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(1)
    # Several independently compiled modules share Dynamo's underlying wrapper
    # code object. Its small default cache can otherwise cause eager fallback.
    torch._dynamo.config.cache_size_limit = 64
    setup = {'mode': args.mode, 'compile_first_call_seconds_inclusive': 0.0,
             'compile_first_call_count': 0, 'capture_seconds': 0.0,
             'compiled_paths': [], 'captured_paths': [],
             'initialization_including_capture_seconds': 0.0,
             'first_calls': [], 'ppo_training_chunks': [], 'evaluations': [],
             'inductor_cache_dir': os.environ.get('TORCHINDUCTOR_CACHE_DIR'),
             'triton_cache_dir': os.environ.get('TRITON_CACHE_DIR')}
    graph_backend = []
    phase = ['other']

    def install_compiled(obj, name, label):
        original = getattr(obj, name)
        compiled = torch.compile(original, mode='default', fullgraph=False, dynamic=False)
        seen = set()
        def wrapped(*values, **kwargs):
            key = signature(values)
            first = key not in seen
            if first:
                torch.cuda.synchronize()
                start = time.perf_counter()
            result = compiled(*values, **kwargs)
            if first:
                torch.cuda.synchronize()
                setup['compile_first_call_seconds_inclusive'] += time.perf_counter() - start
                setup['compile_first_call_count'] += 1
                setup['first_calls'].append({'path': label, 'phase': phase[0],
                    'inclusive_seconds': time.perf_counter() - start})
                seen.add(key)
            return result
        setattr(obj, name, wrapped)
        setup['compiled_paths'].append(label)

    def factory(*values, **kwargs):
        torch.cuda.synchronize()
        init_start = time.perf_counter()
        agent = AMRLAgent(*values, **kwargs)
        if args.mode == 'compile':
            p = agent.base.model.policy
            for obj, label in [(p.mlp_extractor.policy_net, 'ppo.actor_mlp'),
                               (p.mlp_extractor.value_net, 'ppo.critic_mlp'),
                               (p.action_net, 'ppo.action_head'), (p.value_net, 'ppo.value_head'),
                               (agent.controller.trunk, 'controller.trunk'),
                               (agent.controller.action_mean, 'controller.action_head'),
                               (agent.controller.value_head, 'controller.value_head')]:
                install_compiled(obj, 'forward', label)
            install_compiled(recurrent, 'public_manual_lstm_cell', 'controller.manual_lstm_cell')
        elif args.mode == 'cuda-graph':
            backend = CudaGraphPolicyBodyBackend(agent.base.model, device=agent.device)
            torch.cuda.synchronize()
            start = time.perf_counter()
            backend._capture()
            torch.cuda.synchronize()
            setup['capture_seconds'] = time.perf_counter() - start
            backend.install()
            agent.base.rollout_backend = backend
            graph_backend.append(backend)
            setup['captured_paths'].append('ppo.no_grad_policy_body_batch1')
        torch.cuda.synchronize()
        setup['initialization_including_capture_seconds'] = time.perf_counter() - init_start

        original_step = agent.base.train_step
        def measured_step(*values, **kwargs):
            phase[0] = 'ppo_train'
            before = setup['compile_first_call_count']
            torch.cuda.synchronize()
            started = time.perf_counter()
            try:
                return original_step(*values, **kwargs)
            finally:
                torch.cuda.synchronize()
                setup['ppo_training_chunks'].append({'seconds': time.perf_counter() - started,
                    'first_signature_calls': setup['compile_first_call_count'] - before})
                phase[0] = 'other'
        agent.base.train_step = measured_step

        original_evaluate = agent.evaluate
        def measured_evaluate(*values, **kwargs):
            phase[0] = 'evaluation'
            before = setup['compile_first_call_count']
            torch.cuda.synchronize()
            started = time.perf_counter()
            try:
                return original_evaluate(*values, **kwargs)
            finally:
                torch.cuda.synchronize()
                setup['evaluations'].append({'seconds': time.perf_counter() - started,
                    'first_signature_calls': setup['compile_first_call_count'] - before})
                phase[0] = 'other'
        agent.evaluate = measured_evaluate
        return agent

    experiment.AMRLAgent = factory
    config = experiment.ExperimentConfig(environment=args.environment, seeds=[args.seed],
        total_timesteps=args.steps, adaptation_interval=args.interval, warmup_steps=args.interval,
        transition_steps=args.interval, checkpoint_interval=args.interval, controller_start_after_steps=0,
        controller_hidden_size=256, controller_batched_replay=False, evaluation_episodes=args.episodes,
        device='cuda', development_only=True, require_optimized_backend=False)
    trial, resolved, _ = experiment.run_seed_with_history(config, 'amrl', args.seed)
    setup['train_and_controller_excluding_evaluation_seconds'] = (
        trial.training_evaluation_wall_clock_time - trial.timing['evaluation_time'])
    setup['measurement_notes'] = [
        'Initialization includes graph capture; do not add these nested timings.',
        'First-signature latency includes execution and cache lookup; it is not pure compilation cost.',
        'Evaluation is nested in training_evaluation_wall_clock_time; the remainder includes orchestration.',
        'PPO chunks with no first signature call are not proof that the entire training run is steady state.',
        'CUDA synchronization and audit instrumentation alter runtime; compare only runs with matching instrumentation.',
    ]
    assert trial.audit['base_agent_execution']['actual_environment_steps'] == args.steps
    if graph_backend:
        backend = graph_backend[0]
        setup['graph_dispatch_count'] = backend.dispatch_count
        setup['graph_fallback_count'] = backend.fallback_count
        setup['graph_fallback_reasons'] = backend.fallback_reasons
        if backend.dispatch_count == 0 or backend.fallback_count:
            raise RuntimeError(f'CUDA graph did not execute cleanly: {setup}')
    payload = {'development_only': True, 'paper_result_eligible': False, 'config': asdict(config),
               'resolved_environment': resolved, 'setup': setup, 'trial': trial.to_dict(),
               'dynamo_counters': {k: dict(v) for k, v in torch._dynamo.utils.counters.items()}}
    Path(args.output).write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps({'mode': args.mode, 'environment': resolved, 'seed': args.seed,
                      'wall_seconds': trial.wall_clock_time, 'return': trial.final_return,
                      'setup': setup}), flush=True)


if __name__ == '__main__':
    main()
