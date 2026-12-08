from pathlib import Path
import csv, json, math, statistics as st
import numpy as np
import scipy
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
ENVS = [('CartPole-v1','CartPole-v1'), ('MountainCar-v0','MountainCar-v0'), ('BSuite_Memory','BSuite Memory'), ('BSuite_Catch','BSuite Catch'), ('HalfCheetah-v2','HalfCheetah-v2')]
MODES = ['baseline','compile','cuda-graph']
DATA = {}
for batch, folder, modes in [('early','reviewer_e3_e4_t4_20261201',MODES),('latest','reviewer_timing_full_evidence_20261202',MODES),('recon','at_reconstruct_review_20261202',['guarded','forced'])]:
    for stem, env in ENVS:
        for mode in modes:
            for seed in range(5):
                path = ROOT / folder / f'{stem}_seed{seed}_{mode}.json'
                d = json.loads(path.read_text(encoding='utf8'))
                assert d['trial']['seed']==seed and d['config']['environment']==env and d['trial']['audit']['base_agent_execution']['actual_environment_steps']==100000, str(path)
                assert len(d['trial']['audit']['checkpoint_evaluations']) == 10
                DATA[batch,env,mode,seed]=d
assert len(DATA)==200

def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def get(batch,env,mode,seed): return DATA[batch,env,mode,seed]
def vals(batch,env,mode,fun):return np.array([fun(get(batch,env,mode,s)) for s in range(5)],dtype=float)
def test(d):
    d=np.asarray(d,dtype=float); m=float(np.mean(d)); sd=float(np.std(d,ddof=1))
    if sd==0: return (m,m,m,None,None,None)
    half=float(stats.t.ppf(.975,len(d)-1)*sd/math.sqrt(len(d)))
    t=float(m/(sd/math.sqrt(len(d))));p=float(2*stats.t.sf(abs(t),len(d)-1));return m,m-half,m+half,t,p,m/sd
def fmt(x,n=3):return 'NA' if x is None or not math.isfinite(float(x)) else f'{x:.{n}f}'
def pformat(x):return 'NA' if x is None or not math.isfinite(float(x)) else f'{x:.3g}'
def holm(ps):
    ordered=sorted((p,i) for i,p in enumerate(ps) if p is not None); out=[None]*len(ps);prev=0
    for rank,(p,i) in enumerate(ordered):prev=max(prev,min(1,(len(ordered)-rank)*p));out[i]=prev
    return out
wall=lambda d:d['trial']['wall_clock_time']
reward=lambda d:d['trial']['final_return']

seedrows=[];testrows=[];decomp=[];curves=[];stability=[]
for stem,env in ENVS:
    for seed in range(5):
        for batch in ['early','latest']:
            b=get(batch,env,'baseline',seed); bv=wall(b)
            for mode in ['compile','cuda-graph']:
                x=get(batch,env,mode,seed); xv=wall(x)
                seedrows.append(dict(batch=batch,environment=env,seed=seed,comparison=mode,baseline_seconds=bv,method_seconds=xv,saving_seconds=bv-xv,reduction_percent=(bv-xv)/bv*100,baseline_return=reward(b),method_return=reward(x),return_difference=reward(x)-reward(b)))
        for mode in MODES:
            old=wall(get('early',env,mode,seed));new=wall(get('latest',env,mode,seed))
            stability.append(dict(environment=env,seed=seed,method=mode,earlier_seconds=old,later_seconds=new,later_minus_earlier_seconds=new-old,relative_change_percent=(new-old)/old*100))
    for mode in ['compile','cuda-graph']:
        b=vals('latest',env,'baseline',wall);v=vals('latest',env,mode,wall);delta=b-v; pct=100*delta/b
        t=test(delta);pt=test(pct)
        testrows.append(dict(environment=env,comparison=mode,n=5,mean_baseline=b.mean(),mean_method=v.mean(),mean_saving_seconds=t[0],ci_seconds_low=t[1],ci_seconds_high=t[2],t=t[3],df=4,p_raw=t[4],cohen_dz=t[5],reduction_ratio_of_means_percent=100*(b.mean()-v.mean())/b.mean(),mean_paired_percent=pt[0],ci_paired_percent_low=pt[1],ci_paired_percent_high=pt[2]))
    for mode in MODES:
        for seed in range(5):
            d=get('latest',env,mode,seed);setup=d['setup'];trial=d['trial']
            init=setup['initialization_including_capture_seconds'];train=setup['train_and_controller_excluding_evaluation_seconds'];ev=trial['timing']['evaluation_time'];total=wall(d)
            decomp.append(dict(environment=env,method=mode,seed=seed,initialization_including_capture_s=init,training_controller_excluding_evaluation_s=train,evaluation_s=ev,residual_unattributed_s=total-init-train-ev,total_s=total,compile_first_signature_inclusive_s=setup['compile_first_call_seconds_inclusive'],capture_nested_s=setup['capture_seconds']))
    for batch,modes in [('latest',MODES),('recon',['guarded','forced'])]:
        for mode in modes:
            for seed in range(5):
                d=get(batch,env,mode,seed)
                for c in d['trial']['audit']['checkpoint_evaluations']:
                    curves.append(dict(batch=batch,environment=env,method=mode,seed=seed,step=int(c['step']),evaluation_mean_return=c['mean_return'],episode_return_sd=c['std_return']))
for row,adj in zip(testrows,holm([r['p_raw'] for r in testrows])):row['p_holm_10_timing_tests']=adj
write('paired_seed_timings.csv',seedrows);write('paired_timing_tests.csv',testrows);write('runtime_decomposition_seed.csv',decomp);write('repeat_timing_seed.csv',stability);write('checkpoint_curves_seed.csv',curves)

fidelity=[];calibration=[];controller=[]
for stem,env in ENVS:
 for seed in range(5):
  for mode in ['guarded','forced']:
   d=get('recon',env,mode,seed);g=d['gate_path']
   fidelity.append(dict(environment=env,mode=mode,seed=seed,factor=d['factor'],calls=g['candidate_calls'],standard_calls=g['standard_calls'],violations=g['violations'],nonfinite=g['nonfinite'],run_max_abs_error=g['max_abs_error'],run_max_relative_l2=g['max_relative_l2_error'],calibration_seconds=d['calibration_seconds'],speedup=d['admission']['speedup']))
   for c in d['admission']['checks']:
    calibration.append(dict(environment=env,mode=mode,training_seed=seed,synthetic_seed=c['seed'],output_rel_l2=c['output']['relative_l2'],output_max_abs=c['output']['max_abs'],output_corr=c['output']['correlation'],grad_rel_l2=c['gradient']['relative_l2'],grad_max_abs=c['gradient']['max_abs'],grad_corr=c['gradient']['correlation']))
   for index,u in enumerate(d['trial']['audit']['information_raw_samples']['controller_outputs']):
    controller.append(dict(environment=env,mode=mode,seed=seed,decision=index+1,step=(index+1)*10000,u_lr=u[0],u_gamma=u[1],u_entropy=u[2]))
write('reconstructed_run_fidelity.csv',fidelity);write('offline_calibration_checks.csv',calibration);write('controller_mean_trajectories.csv',controller)

lines=[]
def add(s=''):lines.append(s)
add('# 返修实验统计分析与历史数据审计（候选稿）\n')
add('数据截至 2026-12-03。由同目录 `analyze.py` 根据本地 200 个逐种子 JSON 重算；本次不启动服务器、不重新训练。完整逐种子数据见同目录 CSV。所有结果都是开发性复现实验，原论文协议和历史实现身份尚待确认。\n')
add('## 1. 统计定义与限制\n')
add('每个环境以随机种子 0–4 为配对单位，比较同一次计时批次中的 Baseline 与 E3/E4；n=5，双侧配对 t 检验，df=4。时间节省定义为 baseline − method，正值表示更快；效应量为配对差值均值 / 差值样本标准差（Cohen dz）。各组次序、热状态及系统负载未被证明随机或完全一致，配对不消除时间漂移。95% CI 使用 t 分布，正态差值假设及小样本限制需强调。10 次耗时检验为事后探索，另列同一分析族内 Holm 校正 p，不称为预注册。学习回报及曲线差异只作描述，不证明等价。\n')
add('## 2. Table A：Modern Execution Optimization Comparison\n')
add('单位：秒；最终两列分别为总时间均值之比计算的降幅，以及每种子降幅均值的 95% CI（两个估计量并不完全相同，不应误以为是同一估计量的精确置信区间）。\n')
add('| Environment | AMRL | + torch.compile | + CUDA Graphs | CUDA Graphs reduction：比值估计 | 逐种子降幅均值 [95% CI] |')
add('|---|---:|---:|---:|---:|---:|')
for _,env in ENVS:
 r=next(x for x in testrows if x['environment']==env and x['comparison']=='cuda-graph'); cp=next(x for x in testrows if x['environment']==env and x['comparison']=='compile')
 add(f"| {env} | {r['mean_baseline']:.2f} | {cp['mean_method']:.2f} | {r['mean_method']:.2f} | {r['reduction_ratio_of_means_percent']:.1f}% | {r['mean_paired_percent']:.2f}% [{r['ci_paired_percent_low']:.2f}%, {r['ci_paired_percent_high']:.2f}%] |")
add('\n### 配对耗时检验（Baseline − Method）\n')
add('| 环境 | 比较 | 平均节省 s [95% CI] | t(4) | 原始 p | Holm p | Cohen dz |')
add('|---|---|---:|---:|---:|---:|---:|')
for r in testrows:add(f"| {r['environment']} | {r['comparison']} | {r['mean_saving_seconds']:.2f} [{r['ci_seconds_low']:.2f}, {r['ci_seconds_high']:.2f}] | {fmt(r['t'])} | {pformat(r['p_raw'])} | {pformat(r['p_holm_10_timing_tests'])} | {fmt(r['cohen_dz'])} |")
add('\n每个种子、两批次的原始耗时、绝对差和百分比均在 [paired_seed_timings.csv](paired_seed_timings.csv)；全部检验数值在 [paired_timing_tests.csv](paired_timing_tests.csv)。秒数差值区间为节省秒数的区间。\n')
add('## 3. Table B：Runtime Cost Decomposition\n')
add('秒，五种子均值。初始化已包含捕获；训练与控制器为训练评估时间减去评估，仍包含调度；其他残差 = 总时间 − 初始化 − 训练与控制器 − 评估。首次编译调用分布在训练阶段，包含缓存查询及运行，不可当成纯编译时间扣除；图捕获时间已嵌套在初始化中。总时间不含所有环境创建等全过程成本。\n')
add('| Environment | Method | Initialization | Training & Controller | Evaluation | Other residual | Total | First-signature / capture nested |')
add('|---|---|---:|---:|---:|---:|---:|---:|')
for _,env in ENVS:
 for mode in MODES:
  rows=[r for r in decomp if r['environment']==env and r['method']==mode]
  m=lambda k:st.mean(x[k] for x in rows)
  nested=m('compile_first_signature_inclusive_s') if mode=='compile' else m('capture_nested_s') if mode=='cuda-graph' else 0
  add(f"| {env} | {mode} | {m('initialization_including_capture_s'):.2f} | {m('training_controller_excluding_evaluation_s'):.2f} | {m('evaluation_s'):.2f} | {m('residual_unattributed_s'):.2f} | {m('total_s'):.2f} | {nested:.2f} |")
add('\n负残差（如出现）表示计时窗口不完全严丝合缝或同步/计时误差，不能解释为负物理耗时。[逐种子分解](runtime_decomposition_seed.csv)。\n')
add('## 4. 两轮重复与学习性能\n')
add('两轮均为相同 5 个 seed 的独立执行批次，不是 10 个独立种子。下表为各批 E4 相对其批内基线的总耗时比值降幅。批次间未证明硬件状态、运行顺序和缓存条件一致。\n')
add('| 环境 | 2026-12-01 降幅 | 2026-12-02 降幅 | 差（百分点） |')
add('|---|---:|---:|---:|')
for _,env in ENVS:
 def red(batch):
  b=vals(batch,env,'baseline',wall).mean();v=vals(batch,env,'cuda-graph',wall).mean();return 100*(b-v)/b
 old,new=red('early'),red('latest');add(f'| {env} | {old:.2f}% | {new:.2f}% | {new-old:+.2f} |')
add('\n[逐种子两轮时间对照](repeat_timing_seed.csv)。\n')
add('### 最终回报与训练过程\n')
add('方法差 = method − baseline；每个 seed 使用其 20 回合检查点评估均值，10 个检查点是同一次运行的重复观测，不作为独立样本。下表的平均曲线差为 10 个检查点的简单平均，再对 5 个种子平均，并非环境无关或可与不同奖励尺度相加的指标。\n')
add('| 环境 | 方法 | 基线最终回报 | 方法最终回报 | 配对最终回报差均值 | 配对十检查点平均差 | 同 seed 单检查点最大绝对差 |')
add('|---|---|---:|---:|---:|---:|---:|')
for _,env in ENVS:
 for mode in ['compile','cuda-graph','guarded','forced']:
  batch='recon' if mode in ('guarded','forced') else 'latest';b=vals('latest',env,'baseline',reward);v=vals(batch,env,mode,reward)
  differences=[]; absolute_point_differences=[]
  for seed in range(5):
   aa=get('latest',env,'baseline',seed)['trial']['audit']['checkpoint_evaluations'];bb=get(batch,env,mode,seed)['trial']['audit']['checkpoint_evaluations'];assert [c['step'] for c in aa]==[c['step'] for c in bb];differences.append(st.mean(y['mean_return']-x['mean_return'] for x,y in zip(aa,bb)));absolute_point_differences.extend(abs(y['mean_return']-x['mean_return']) for x,y in zip(aa,bb))
  add(f'| {env} | {mode} | {b.mean():.2f} | {v.mean():.2f} | {(v-b).mean():+.2f} | {st.mean(differences):+.3f} | {max(absolute_point_differences):.3f} |')
add('\n重构组与基线为不同批次，比较仅作描述。MountainCar 均为 -200；BSuite 奖励口径尚未与论文核实。[完整逐种子学习曲线](checkpoint_curves_seed.csv)。\n')
add('## 5. 重构组保真度和轨迹\n')
add('训练日志只保存**每次训练的最大误差**、计数和总违规数，没有 2,100 次单次误差、事件时间戳或逐步误差序列。因此不能还原单调用误差分布、训练步漂移或极端值发生位置。下表中的中位数和极值是 25 次训练各自最大值的分布，不是 1,050 次调用的误差分布。\n')
add('| 组 | 训练数 | 候选调用 | 标准调用 | 违规 | 每次训练最大相对 L2 中位数 | 其最大值 | 最大绝对误差的最大值 |')
add('|---|---:|---:|---:|---:|---:|---:|---:|')
for mode in ['guarded','forced']:
 a=[r for r in fidelity if r['mode']==mode];add(f"| {mode} | {len(a)} | {sum(x['calls'] for x in a)} | {sum(x['standard_calls'] for x in a)} | {sum(x['violations'] for x in a)} | {st.median(x['run_max_relative_l2'] for x in a):.3e} | {max(x['run_max_relative_l2'] for x in a):.3e} | {max(x['run_max_abs_error'] for x in a):.3e} |")
add('\n离线校准使用相同 3 个合成随机种子、同一 shape，在 50 次训练中重复记录；不是 150 个独立随机输入。\n')
add('| 组 | 训练数 | 输出相对 L2 范围 | 输出最大绝对误差范围 | 梯度相对 L2 范围 | 梯度相关性范围 |')
add('|---|---:|---:|---:|---:|---:|')
for mode in ['guarded','forced']:
 a=[r for r in calibration if r['mode']==mode];rng=lambda k:f"{min(x[k] for x in a):.3e}–{max(x[k] for x in a):.3e}"
 add(f"| {mode} | 25 | {rng('output_rel_l2')} | {rng('output_max_abs')} | {rng('grad_rel_l2')} | {min(x['grad_corr'] for x in a):.9f}–{max(x['grad_corr'] for x in a):.9f} |")
add('\n梯度比较中候选使用标准解析矩阵乘法 backward；不能据此证明分解式 backward 的保真度。完整 [逐训练最大误差和次数](reconstructed_run_fidelity.csv)、[离线校准](offline_calibration_checks.csv)。\n')
add('每个 seed 的九个已配对决策的三维控制器均值 U 已导出至 [controller_mean_trajectories.csv](controller_mean_trajectories.csv)。其记录步数依据每 10,000 步决策推断；第 10 次因没有后续奖励不在该数组中。U 是动作分布均值，不是实际采样动作或三个超参数。JSON 未保存超参数历史；不得由 U 反推真实超参数曲线。\n')
add('筛选组与强制组按同 seed 的 U 轨迹逐项比较：\n')
add('| 环境 | 可比较配对 seed | 三维 U 在所有记录点的最大绝对差 |')
add('|---|---:|---:|')
for _,env in ENVS:
 diffs=[]
 for seed in range(5):
  a=get('recon',env,'guarded',seed)['trial']['audit']['information_raw_samples']['controller_outputs'];b=get('recon',env,'forced',seed)['trial']['audit']['information_raw_samples']['controller_outputs'];assert np.array(a).shape==np.array(b).shape;diffs.extend(np.abs(np.array(a)-np.array(b)).ravel())
 add(f'| {env} | 5 | {max(diffs):.6g} |')
(OUT/'supplementary_statistics.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('validated',len(DATA),'runs; wrote report and CSV files')
