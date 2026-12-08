#!/usr/bin/env python3
"""Development-only recurrent replacement smoke; NOT original Full/E1-A."""
import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import amrl_fast.experiment as experiment
import amrl_fast.rebuilt_lstm as recurrent
from amrl_fast.at_rebuild_deploy import ReconstructedGatePath
from amrl_fast.at_rebuild_sparse import SparseConstantAlphaTensor


def compare(a, b):
    x, y = a.detach().reshape(-1).float(), b.detach().reshape(-1).float()
    diff = x-y
    xc, yc = x-x.mean(), y-y.mean()
    den = torch.linalg.vector_norm(xc)*torch.linalg.vector_norm(yc)
    corr = float((torch.dot(xc,yc)/den.clamp_min(1e-12)).item())
    return {'relative_l2': float((torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(y).clamp_min(1e-12)).item()),
            'max_abs': float(diff.abs().max().item()), 'correlation': corr,
            'finite': bool(torch.isfinite(x).all().item())}


def calibrate(candidate):
    checks = []
    # Calibration must not alter the RNG streams used by actual training.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for seed in (1201, 1202, 1203):
            torch.manual_seed(seed)
            x = torch.randn(1,256,device='cuda',requires_grad=True)
            w = torch.randn(1024,256,device='cuda',requires_grad=True)
            up = torch.randn(1,1024,device='cuda')
            actual, reference = candidate(x,w.t()), x @ w.t()
            ag = torch.autograd.grad(actual,(x,w),up,retain_graph=True)
            rg = torch.autograd.grad(reference,(x,w),up)
            checks.append({'seed':seed,'output':compare(actual,reference),
                           'gradient':compare(torch.cat([z.reshape(-1) for z in ag]),
                                              torch.cat([z.reshape(-1) for z in rg]))})
        def elapsed(fn):
            for _ in range(5): fn()
            torch.cuda.synchronize(); samples=[]
            for _ in range(5):
                begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                begin.record()
                for _ in range(10): fn()
                end.record(); end.synchronize();samples.append(begin.elapsed_time(end)*1000/10)
            return {'median_us':statistics.median(samples),'raw_us':samples}
        def grad(op):
            return torch.autograd.grad(op(),(x,w),up)
        baseline=elapsed(lambda:grad(lambda:x @ w.t()))
        fast=elapsed(lambda:grad(lambda:candidate(x,w.t())))
    speedup=baseline['median_us']/fast['median_us']
    fidelity=all(c['output']['finite'] and c['output']['correlation']>=.999
        and c['output']['relative_l2']<=.005 and c['output']['max_abs']<=.1
        and c['gradient']['finite'] and c['gradient']['correlation']>=.99
        and c['gradient']['relative_l2']<=.005 for c in checks)
    return {'checks':checks,'fidelity_pass':fidelity,'baseline_fwd_bwd':baseline,
            'candidate_fwd_bwd':fast,'speedup':speedup,'minimum_speedup':1.02,
            'admitted':bool(fidelity and speedup>=1.02),
            'limitations':'synthetic one-shape screen; analytic standard-matmul backward; not original Guard'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('forced','guarded'),required=True)
    p.add_argument('--factor',choices=('AT-C01','AT-GPU-49'),required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--environment',default='CartPole-v1')
    p.add_argument('--admission-policy',choices=('fidelity-and-speed','fidelity-only'),
                   default='fidelity-and-speed')
    p.add_argument('--steps',type=int,default=5120)
    p.add_argument('--interval',type=int,default=1024)
    p.add_argument('--episodes',type=int,default=3)
    args=p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.set_num_threads(1)
    start=time.perf_counter()
    candidate=SparseConstantAlphaTensor(ROOT/'artifacts'/'at_public_screen'/(args.factor+'.npz')).cuda()
    admission=calibrate(candidate)
    admission['admitted_fidelity_and_speed'] = admission['admitted']
    admission['policy'] = args.admission_policy
    if args.admission_policy == 'fidelity-only':
        admission['admitted'] = admission['fidelity_pass']
    calibration_seconds=time.perf_counter()-start
    path=ReconstructedGatePath(candidate,mode=args.mode,admitted=admission['admitted'])
    original=recurrent.public_manual_lstm_cell
    recurrent.public_manual_lstm_cell=path
    config=experiment.ExperimentConfig(environment=args.environment,seeds=[args.seed],
        total_timesteps=args.steps,adaptation_interval=args.interval,warmup_steps=args.interval,
        transition_steps=args.interval,checkpoint_interval=args.interval,controller_start_after_steps=0,
        controller_hidden_size=256,controller_batched_replay=False,evaluation_episodes=args.episodes,
        device='cuda',development_only=True,require_optimized_backend=False)
    try:
        trial,resolved,_=experiment.run_seed_with_history(config,'amrl',args.seed)
    finally:
        recurrent.public_manual_lstm_cell=original
    audit=path.audit()
    assert audit['total_calls']>0
    if args.mode=='forced':
        assert audit['candidate_calls']==audit['total_calls'] and audit['standard_calls']==0
    if args.mode=='guarded' and not admission['admitted']:
        assert audit['candidate_calls']==0
    result={'development_only':True,'paper_result_eligible':False,
            'label':'reconstructed forced' if args.mode=='forced' else 'reconstructed guarded',
            'factor':args.factor,'resolved_environment':resolved,'config':asdict(config),
            'admission':admission,'calibration_seconds':calibration_seconds,
            'training_and_evaluation_seconds':trial.wall_clock_time,
            'lifecycle_seconds_including_calibration':time.perf_counter()-start,
            'gate_path':audit,'trial':trial.to_dict(),
            'notes':['Not the historical AT-v1/v2 or Guard; only hidden-to-hidden product is replaced.',
                     'All candidate calls execute a reference monitor; monitoring time is included.',
                     'Admission policy is explicitly recorded; fidelity-only admits slower candidates and cannot claim speed admission.',
                     'Forced ignores admission and never silently falls back.',
                     'Guarded failed-admission runs perform no candidate runtime monitoring.',
                     'Standard analytic backward; no factorized gradient implementation.']}
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'mode':args.mode,'factor':args.factor,'admitted':admission['admitted'],
                      'speedup':admission['speedup'],'gate_path':audit,
                      'reward':trial.final_return,'wall':trial.wall_clock_time}),flush=True)


if __name__=='__main__': main()
