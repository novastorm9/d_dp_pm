"""D-DP-PM's error runs and audits in worker processes. Each worker keeps the datasets and configurations it has
prepared. Every run seeds the generator from its own noise seed, so the results do not depend on the number of
workers or on the order the tasks run in."""
import os

from . import accounting, data, embedding, methods, rank

_W = {}


def init_worker(settings):
    """settings: {"m", "split_seed", "consensus_steps", "final_drop", "front_offset"}."""
    _W.clear()
    _W.update(settings=settings, datasets={}, runs={})


def dataset(name):
    s = _W["settings"]
    if name not in _W["datasets"]:
        _W["datasets"][name] = data.load_dataset(name, s["m"], s["split_seed"])
    return _W["datasets"][name]


def run_data(name, ridge, alpha_mult, sigma_q_mult):
    key = (name, float(ridge), float(alpha_mult), float(sigma_q_mult))
    if key not in _W["runs"]:
        _W["runs"][key] = data.run_data(dataset(name), ridge, alpha_mult, sigma_q_mult)
    return _W["runs"][key]


def embed_data(name, ridge):
    s = _W["settings"]
    key = ("embed", name, float(ridge))
    if key not in _W["runs"]:
        _W["runs"][key] = embedding.embed_data(name, s["m"], s["split_seed"], ridge)
    return _W["runs"][key]


def embed_task(t):
    """("trial", dataset, ridge, schedule1, T1, schedule2, T2, noise_seed, offset) -> (Procrustes error, embedding)
    ("audit1", dataset, ridge, schedule1, T1, pair_seed, noise_seed, eps1) -> (log delta, fallbacks)
    ("audit2", dataset, ridge, schedule1, T1, schedule2, T2, pair_seed, noise_seed, eps2, offset) -> (log delta,
    fallbacks)"""
    kind, name, ridge = t[:3]
    s = _W["settings"]
    ed = embed_data(name, ridge)
    sched = {}

    def sch(shape, T):
        if (shape, T) not in sched:
            sched[(shape, T)] = methods.schedule(ed.rd, T, shape, s["final_drop"], s["front_offset"])
        return sched[(shape, T)]

    c = s["consensus_steps"]
    if kind == "trial":
        _, _, _, sh1, T1, sh2, T2, ns, off = t
        return embedding.ddppm_trial(ed, sch(sh1, T1), T1, sch(sh2, T2), T2, ns, off, c)
    if kind == "audit1":
        _, _, _, sh1, T1, ps, ns, eps1 = t
        return embedding.ddppm_audit_pass1(ed, ps, sch(sh1, T1), T1, ns, eps1, c)
    if kind == "audit2":
        _, _, _, sh1, T1, sh2, T2, ps, ns, eps2, off = t
        return embedding.ddppm_audit_pass2(ed, ps, sch(sh1, T1), T1, sch(sh2, T2), T2, ns, eps2, off, c)
    raise ValueError(kind)


def rank_task(t):
    """("audit", dataset, ridge, ((schedule, T) per pass), l, pair_seed, noise_seed, eps, offset) -> (log delta,
    fallbacks) of pass l
    ("measure", dataset, ridge, ((schedule, T) per pass), noise_seed, offset) -> rank.measure's list"""
    kind, name, ridge, specs = t[:4]
    s = _W["settings"]
    key = ("rank", name, float(ridge), len(specs))
    if key not in _W["runs"]:
        _W["runs"][key] = rank.rank_data(name, s["m"], s["split_seed"], ridge, len(specs))
    rk = _W["runs"][key]
    scheds = [(rank.pass_schedule(rk, l, shape, T, s["final_drop"], s["front_offset"]), int(T))
              for l, (shape, T) in enumerate(specs, start=1)]
    c = s["consensus_steps"]
    if kind == "audit":
        _, _, _, _, l, ps, ns, eps, off = t
        return rank.pass_audit(rk, scheds, l, ps, ns, eps, off, c)
    if kind == "measure":
        _, _, _, _, ns, off = t
        return rank.measure(rk, scheds, ns, off, c)
    raise ValueError(kind)


def task(t):
    """("error", dataset, ridge, alpha_mult, sigma_q_mult, schedule, T, noise_seed) -> error
    ("audit", dataset, ridge, alpha_mult, sigma_q_mult, schedule, T, pair_seed, noise_seed, eps) -> (log delta,
    fallbacks)
    ("fig4", dataset, ridge, alpha_mult, sigma_q_mult, schedule, T, pair_seed, noise_seed, eps, gamma) -> Fig. 4's
    deltas for the pair (accounting.fig4_case)"""
    kind, name, ridge, am, sm, shape, T = t[:7]
    s = _W["settings"]
    rd = run_data(name, ridge, am, sm)
    sched = methods.schedule(rd, T, shape, s["final_drop"], s["front_offset"])
    if kind == "error":
        return methods.ddppm_error(rd, T, sched, t[7], s["consensus_steps"])
    if kind == "audit":
        return methods.ddppm_audit(rd, t[7], T, sched, t[8], t[9], s["consensus_steps"])
    if kind == "fig4":
        key = (name, float(ridge), float(am), float(sm), shape, int(T))
        ops = _W.setdefault("ops", {})
        if key not in ops:                                  # the norm bounds' operators: one per configuration and T
            ops.clear()
            ops[key] = accounting.composition_ops(rd, T, sched, s["consensus_steps"])
        return accounting.fig4_case(rd, t[7], T, sched, t[8], t[9], t[10], s["consensus_steps"], ops[key])
    raise ValueError(kind)


def peak_memory_gb():
    """This process's peak resident memory in GB (Linux: VmHWM; elsewhere ru_maxrss)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 ** 3 if os.uname().sysname == "Darwin" else r / 1024 ** 2
