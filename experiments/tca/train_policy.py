"""Train the macro-strategy policy with PPO on the TRAINING problem set only.

    python -m experiments.tca.train_policy --iters 100 --episodes 16 --workers 8

Each episode is one optimization run of the TCA optimizer in policy-only mode
(no advisor) on a randomly drawn training instance.  The trained network is
saved to ``results/tca/policy/policy.pt`` together with a training log.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def run_episode(args):
    state_dict, spec, seed, max_fes = args
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    from core.tca import TCAConfig, TCAOptimizer
    from core.tca.policy import MacroPolicy, PolicyNet
    from experiments.tca.problems import make_problem

    torch.set_num_threads(1)
    net = PolicyNet()
    net.load_state_dict(state_dict)
    net.eval()
    policy = MacroPolicy(5, net, bias_lr=0.0)
    P = make_problem(spec)
    trans = []
    from core.tca.optimizer import log_gap_reward
    # training reward: decades of improvement of the gap to the known optimum (0 for every
    # training function), so an episode's return equals log10(initial gap / final gap)
    hook = lambda s, a, pi, r, b0, b1: trans.append(
        (s.tolist(), int(a), float(np.log(max(pi[a], 1e-12))), log_gap_reward(b0, b1)))
    cfg = TCAConfig(max_fes=max_fes, seed=seed, advisor="none", use_domain_ops=False)
    out = TCAOptimizer(P.objective, P.dim, P.bounds, cfg, policy=policy, transition_hook=hook).optimize()
    return dict(spec=spec, seed=seed, best=out["best_fitness"], transitions=trans)


def main(argv=None):
    import torch
    from core.tca.policy import PolicyNet, gae, ppo_update
    from experiments.tca.problems import expand

    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-fes", type=int, default=50000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", default=str(ROOT / "results" / "tca" / "policy"))
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    instances = expand("train_d10") + expand("train_d20")
    net = PolicyNet()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    log = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for it in range(args.iters):
            sd = {k: v.clone() for k, v in net.state_dict().items()}
            jobs = [(sd, instances[int(rng.integers(len(instances)))], int(rng.integers(1 << 30)), args.max_fes)
                    for _ in range(args.episodes)]
            eps = list(pool.map(run_episode, jobs))
            S, A, LP, RET, ADV, ep_ret = [], [], [], [], [], []
            for ep in eps:
                tr = ep["transitions"]
                if not tr:
                    continue
                s = np.array([t[0] for t in tr], dtype=np.float32)
                with torch.no_grad():
                    _, v = net(torch.as_tensor(s))
                r = [t[3] for t in tr]
                adv, ret = gae(r, v.numpy().tolist(), gamma=1.0, lam=0.95)
                S.append(s); A += [t[1] for t in tr]; LP += [t[2] for t in tr]
                RET.append(ret); ADV.append(adv); ep_ret.append(float(np.sum(r)))
            batch = dict(states=np.vstack(S), actions=np.array(A), logp=np.array(LP),
                         returns=np.concatenate(RET), adv=np.concatenate(ADV))
            info = ppo_update(net, opt, batch, rng=rng)
            counts = np.bincount(batch["actions"], minlength=5) / len(batch["actions"])
            rec = dict(iter=it, mean_return=float(np.mean(ep_ret)), action_freq=counts.round(3).tolist(),
                       minutes=(time.time() - t0) / 60, **info)
            log.append(rec)
            print(json.dumps(rec))
            torch.save(net.state_dict(), out / "policy.pt")
            with open(out / "train_log.json", "w") as f:
                json.dump(dict(args=vars(args), instances=instances, log=log), f, indent=1)
    print(f"saved {out / 'policy.pt'}")


if __name__ == "__main__":
    main()
