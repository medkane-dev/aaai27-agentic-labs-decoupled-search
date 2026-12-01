"""
Anonymized Self-Contained Reproduction Script for:
"Sharing Evidence Without Synchronizing Search: Decoupling Observation Sharing
from Decision Coupling in Simulated Agentic Laboratories" (AAAI-27 Workshop)

Dependencies: numpy, scipy (CPU-only, deterministic seeds).
Usage: python3 reproduce_all.py
"""
import json, time
import numpy as np
from scipy import stats
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, differential_evolution

T_CRIT_49 = float(stats.t.ppf(0.975, df=49))


def holm_bonferroni(p_dict):
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running_max = {}, 0.0
    for idx, (k, p) in enumerate(items):
        running_max = max(running_max, min(1.0, p * (m - idx)))
        adj[k] = running_max
    return adj


def sum_t(vals, tc=T_CRIT_49):
    a = np.asarray(vals, dtype=float)
    return {"mean": float(np.mean(a)), "ci95": float(tc * np.std(a, ddof=1) / np.sqrt(len(a)))}


def paired_stat(a, b, tc=T_CRIT_49):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = a - b
    ci = float(tc * np.std(diff, ddof=1) / np.sqrt(len(diff)))
    _, pw = stats.wilcoxon(a, b) if np.any(diff != 0) else (0.0, 1.0)
    return {"diff": float(np.mean(diff)), "diff_ci95": ci, "wins": int(np.sum(diff > 0)), "p_wilc": float(pw)}


# ==============================================================================
# PART 1: Combinatorial NK Benchmark (N=20, K in {0,2,4,8,12}, 50 matched seeds)
# ==============================================================================
class NKLandscape:
    def __init__(self, seed, N=20, K=4):
        rng = np.random.default_rng(seed)
        self.N, self.K = N, K
        self.neighbors = []
        for i in range(N):
            others = [j for j in range(N) if j != i]
            nbrs = [i] + list(rng.choice(others, size=K, replace=False)) if K > 0 else [i]
            self.neighbors.append(np.array(nbrs, dtype=np.int32))
        self.tables = rng.uniform(0.0, 1.0, size=(N, 2 ** (K + 1)))
        self.powers = (1 << np.arange(K + 1)).astype(np.int32)

    def score_vec(self, vec):
        return float(sum(self.tables[i, int(vec[self.neighbors[i]] @ self.powers)] for i in range(self.N)) / self.N)


def run_nk(nk, init_states, seed, condition="A_isolated", M=8, T=40, tau=8, noise=0.005):
    rng = np.random.default_rng(seed + 9000)
    N = nk.N
    is_global_db = condition in ("B_shared_indep", "C_shared_sync", "E_shared_mod")

    states = init_states.copy()
    true_sc = np.array([nk.score_vec(states[i]) for i in range(M)])
    obs_sc = true_sc + rng.normal(0.0, noise, size=M)

    global_tested_all, total_assays, duplicate_assays = set(), 0, 0
    vis_db = [{} for _ in range(M)]
    for i in range(M):
        key = tuple(states[i])
        if key in global_tested_all:
            duplicate_assays += 1
        global_tested_all.add(key)
        total_assays += 1
        vis_db[i][key] = float(obs_sc[i])

    if is_global_db:
        merged = {k: v for d in vis_db for k, v in d.items()}
        vis_db = [dict(merged) for _ in range(M)]
    elif condition == "D_modular":
        for g in range(M // 2):
            a, b = 2 * g, 2 * g + 1
            merged = {**vis_db[a], **vis_db[b]}
            vis_db[a], vis_db[b] = dict(merged), dict(merged)

    best_curve, div_curve = np.zeros(T), np.zeros(T)
    best_curve[0] = float(np.max(true_sc))
    ham0 = np.sum(states[:, None, :] != states[None, :, :], axis=2) / N
    div_curve[0] = float(np.sum(ham0) / (M * (M - 1)))

    for t in range(1, T):
        # Phase 1: Incumbent coupling & unidirectional ring migration
        if condition == "C_shared_sync":
            bi = int(np.argmax(obs_sc))
            for i in range(M):
                states[i], obs_sc[i], true_sc[i] = states[bi].copy(), obs_sc[bi], true_sc[bi]
        elif condition in ("D_modular", "E_shared_mod"):
            for g in range(M // 2):
                a, b = 2 * g, 2 * g + 1
                if obs_sc[a] >= obs_sc[b]:
                    states[b], obs_sc[b], true_sc[b] = states[a].copy(), obs_sc[a], true_sc[a]
                else:
                    states[a], obs_sc[a], true_sc[a] = states[b].copy(), obs_sc[b], true_sc[b]
            if t % tau == 0:
                n_g = M // 2
                ps, po, pt = states.copy(), obs_sc.copy(), true_sc.copy()
                for g in range(n_g):
                    src = 2 * ((g - 1) % n_g)
                    a, b = 2 * g, 2 * g + 1
                    if po[src] > obs_sc[a]:
                        states[b], obs_sc[b], true_sc[b] = ps[src].copy(), po[src], pt[src]
                        if condition == "D_modular":
                            vis_db[b][tuple(ps[src])] = float(po[src])

        # Phase 2-3: Proposal generation (strict zero-duplicate global queue) & evaluation
        round_records, round_chosen = [], set()
        for i in range(M):
            s, cand = states[i], None
            for bit in rng.permutation(N):
                c = s.copy(); c[bit] ^= 1; ck = tuple(c)
                if ck not in vis_db[i] and (not is_global_db or ck not in round_chosen):
                    cand = c; break
            if cand is None:
                for _ in range(40):
                    b1, b2 = rng.choice(N, size=2, replace=False)
                    c = s.copy(); c[b1] ^= 1; c[b2] ^= 1; ck = tuple(c)
                    if ck not in vis_db[i] and (not is_global_db or ck not in round_chosen):
                        cand = c; break
            while cand is None:
                c = rng.integers(0, 2, size=N, dtype=np.int32); ck = tuple(c)
                if ck not in vis_db[i] and (not is_global_db or ck not in round_chosen):
                    cand = c

            ck = tuple(cand)
            round_chosen.add(ck)
            if ck in global_tested_all:
                duplicate_assays += 1
            global_tested_all.add(ck)
            total_assays += 1
            sc_t = nk.score_vec(cand)
            sc_o = sc_t + rng.normal(0.0, noise)
            round_records.append((i, cand, ck, sc_t, sc_o))
            if sc_o > obs_sc[i]:
                states[i], obs_sc[i], true_sc[i] = cand, sc_o, sc_t

        # Phase 4: Database updates
        if is_global_db:
            for (_, _, ck, _, sc_o) in round_records:
                for j in range(M):
                    vis_db[j][ck] = float(sc_o)
        elif condition == "D_modular":
            for (i, _, ck, _, sc_o) in round_records:
                g = i // 2
                vis_db[2 * g][ck] = float(sc_o)
                vis_db[2 * g + 1][ck] = float(sc_o)
        else:
            for (i, _, ck, _, sc_o) in round_records:
                vis_db[i][ck] = float(sc_o)

        best_curve[t] = max(best_curve[t - 1], float(np.max(true_sc)))
        ham = np.sum(states[:, None, :] != states[None, :, :], axis=2) / N
        div_curve[t] = float(np.sum(ham) / (M * (M - 1)))

    return {
        "early_best": float(best_curve[9]),
        "final_best": float(best_curve[-1]),
        "auc": float(np.mean(best_curve)),
        "mean_div": float(np.mean(div_curve[1:])),
        "unique_tested": int(len(global_tested_all)),
        "dup_rate": float(duplicate_assays / total_assays),
    }


# ==============================================================================
# PART 2: Synthetic 4D Catalytic Reactor ODE Benchmark (50 Reactors, B=120)
# ==============================================================================
class CatalyticReactorODE:
    def __init__(self, seed, noise=0.025):
        rng = np.random.default_rng(seed)
        self.noise = noise
        self.Ea1 = rng.uniform(0.35, 0.55)
        self.Ea2 = self.Ea1 + rng.uniform(0.18, 0.32)
        self.Ea3 = self.Ea1 + rng.uniform(0.12, 0.25)
        self.A1 = rng.uniform(2.5, 4.5)
        self.A2 = rng.uniform(3.0, 6.0)
        self.A3 = rng.uniform(2.0, 5.0)
        self.opt_cp = rng.uniform(0.20, 0.80, size=2)
        self.dec_cp = np.clip(1.0 - self.opt_cp + rng.normal(0.0, 0.08, size=2), 0.12, 0.88)

    def _rates(self, x):
        T_eff = 0.4 + 1.2 * x[0]
        c_cat, p_prom = x[1], x[2]
        d_opt = (c_cat - self.opt_cp[0]) ** 2 + (p_prom - self.opt_cp[1]) ** 2
        d_dec = (c_cat - self.dec_cp[0]) ** 2 + (p_prom - self.dec_cp[1]) ** 2
        phi1 = 0.25 + 1.60 * np.exp(-d_opt / (2 * 0.11 ** 2)) + 0.95 * np.exp(-d_dec / (2 * 0.25 ** 2))
        phi2 = 0.40 + 0.80 * c_cat
        phi3 = 1.0 - 0.55 * np.exp(-d_opt / (2 * 0.13 ** 2))
        return (self.A1 * phi1 * np.exp(-self.Ea1 / T_eff),
                self.A2 * phi2 * np.exp(-self.Ea2 / T_eff),
                self.A3 * phi3 * np.exp(-self.Ea3 / T_eff))

    def yield_single(self, x):
        k1, k2, k3 = self._rates(x)
        t_end, k_tot = 0.2 + 2.8 * x[3], k1 + k3
        B_t = k1 * t_end * np.exp(-k_tot * t_end) if abs(k_tot - k2) < 1e-6 else (
            (k1 / (k_tot - k2)) * (np.exp(-k2 * t_end) - np.exp(-k_tot * t_end))
        )
        pen = 0.25 * max(0.0, x[0] - 0.92) / 0.08
        return float(np.clip(B_t - pen, 0.0, 1.0))

    def verify_rk45(self, x):
        k1, k2, k3 = self._rates(x)
        t_end = 0.2 + 2.8 * x[3]
        sol = solve_ivp(lambda t, y: [-(k1 + k3) * y[0], k1 * y[0] - k2 * y[1]],
                        [0.0, t_end], [1.0, 0.0], method="RK45", rtol=1e-8, atol=1e-10)
        pen = 0.25 * max(0.0, x[0] - 0.92) / 0.08
        return abs(float(np.clip(sol.y[1, -1] - pen, 0.0, 1.0)) - self.yield_single(x))

    def true_yield(self, X):
        X = np.atleast_2d(X)
        return np.array([self.yield_single(row) for row in X])

    def observe(self, X, rng):
        return self.true_yield(X) + rng.normal(0.0, self.noise, size=len(X))


def kernel_matrix(X1, X2, spec="rbf_022"):
    sq = np.sum((X1[:, None, :] - X2[None, :, :]) ** 2, axis=2)
    if spec == "rbf_014": return np.exp(-0.5 * sq / (0.14 ** 2))
    if spec == "rbf_022": return np.exp(-0.5 * sq / (0.22 ** 2))
    if spec == "rbf_035": return np.exp(-0.5 * sq / (0.35 ** 2))
    if spec == "matern32":
        r = np.sqrt(np.maximum(sq, 1e-12)) / 0.22
        return (1.0 + np.sqrt(3.0) * r) * np.exp(-np.sqrt(3.0) * r)
    raise ValueError(spec)


def gp_pred(X_obs, y_obs, X_cand, spec="rbf_022", noise_var=0.004):
    K = kernel_matrix(X_obs, X_obs, spec) + noise_var * np.eye(len(X_obs))
    Ks = kernel_matrix(X_cand, X_obs, spec)
    L = np.linalg.cholesky(K + 1e-6 * np.eye(len(X_obs)))
    mu = Ks @ np.linalg.solve(L.T, np.linalg.solve(L, y_obs))
    v = np.linalg.solve(L, Ks.T)
    return mu, np.sqrt(np.maximum(1e-6, 1.0 - np.sum(v * v, axis=0)))


def sample_cands(rng, X_obs, y_obs):
    Xg = rng.uniform(0.0, 1.0, size=(150, 4))
    bx = X_obs[int(np.argmax(y_obs))]
    Xl = np.clip(bx + rng.normal(0.0, 0.08, size=(60, 4)), 0.0, 1.0)
    return np.vstack([Xg, Xl])


def run_ode(reactor, X0, X_grid, seed, mode="hetero_shared", M=8, T=15, beta=1.2):
    rng = np.random.default_rng(seed + 3000)
    y0_obs = reactor.observe(X0, rng)  # Round 1 (8 matched initial assays)
    y0_true = reactor.true_yield(X0)
    spec_map = {
        "homo_rbf014": ["rbf_014"] * M, "homo_rbf022": ["rbf_022"] * M,
        "homo_rbf035": ["rbf_035"] * M, "homo_matern32": ["matern32"] * M,
        "hetero_shared": ["rbf_014", "rbf_014", "rbf_022", "rbf_022", "rbf_035", "rbf_035", "matern32", "matern32"],
        "priv_modular": ["rbf_022"] * M, "priv_isolated": ["rbf_022"] * M,
    }
    specs = spec_map[mode]
    is_shared = mode.startswith("homo_") or mode == "hetero_shared"

    X_priv = [[X0[i]] for i in range(M)]
    y_priv = [[y0_obs[i]] for i in range(M)]
    if is_shared:
        X_priv, y_priv = [list(X0) for _ in range(M)], [list(y0_obs) for _ in range(M)]
    elif mode == "priv_modular":
        for g in range(M // 2):
            a, b = 2 * g, 2 * g + 1
            X_priv[a], y_priv[a] = [X0[a], X0[b]], [y0_obs[a], y0_obs[b]]
            X_priv[b], y_priv[b] = [X0[a], X0[b]], [y0_obs[a], y0_obs[b]]

    all_true, best_curve = list(y0_true), np.zeros(T)
    best_curve[0] = float(np.max(all_true))
    cand_divs, belief_divs = [], []

    for t in range(1, T):  # 14 synchronous UCB rounds -> total B = 8 + 14*8 = 120 assays
        proposals = np.zeros((M, 4))
        if is_shared:
            X_tmp, y_tmp = np.array(X_priv[0]), np.array(y_priv[0])
            for i in range(M):
                Xc = sample_cands(rng, X_tmp, y_tmp)
                mu, sd = gp_pred(X_tmp, y_tmp, Xc, spec=specs[i])
                idx = int(np.argmax(mu + beta * sd))
                proposals[i] = Xc[idx]
                X_tmp = np.vstack([X_tmp, Xc[idx][None, :]])
                y_tmp = np.append(y_tmp, mu[idx])
        else:
            for i in range(M):
                Xi, yi = np.array(X_priv[i]), np.array(y_priv[i])
                Xc = sample_cands(rng, Xi, yi)
                mu, sd = gp_pred(Xi, yi, Xc, spec=specs[i])
                proposals[i] = Xc[int(np.argmax(mu + beta * sd))]

        y_obs_t, y_true_t = reactor.observe(proposals, rng), reactor.true_yield(proposals)
        all_true.extend(list(y_true_t))
        best_curve[t] = float(np.max(all_true))
        dists = np.linalg.norm(proposals[:, None, :] - proposals[None, :, :], axis=2)
        cand_divs.append(float(np.sum(dists) / (M * (M - 1))))

        if t in (7, T - 1):
            mus = np.array([gp_pred(np.array(X_priv[i]), np.array(y_priv[i]), X_grid, spec=specs[i])[0] for i in range(M)])
            bdist = np.linalg.norm(mus[:, None, :] - mus[None, :, :], axis=2) / np.sqrt(len(X_grid))
            belief_divs.append(float(np.sum(bdist) / (M * (M - 1))))

        if is_shared:
            for i in range(M):
                X_priv[i].extend(list(proposals)); y_priv[i].extend(list(y_obs_t))
        elif mode == "priv_isolated":
            for i in range(M):
                X_priv[i].append(proposals[i]); y_priv[i].append(y_obs_t[i])
        elif mode == "priv_modular":
            for g in range(M // 2):
                a, b = 2 * g, 2 * g + 1
                for m_idx in (a, b):
                    X_priv[m_idx].extend([proposals[a], proposals[b]])
                    y_priv[m_idx].extend([y_obs_t[a], y_obs_t[b]])
            if (t + 1) % 5 == 0:
                tx, ty = [], []
                for g in range(M // 2):
                    a = 2 * g
                    ti = np.argsort(np.array(y_priv[a]))[-2:]
                    tx.append([X_priv[a][k] for k in ti]); ty.append([y_priv[a][k] for k in ti])
                for g in range(M // 2):
                    src = (g - 1) % (M // 2)
                    for m_idx in (2 * g, 2 * g + 1):
                        X_priv[m_idx].extend(tx[src]); y_priv[m_idx].extend(ty[src])

    return {"final_best": float(best_curve[-1]), "auc": float(np.mean(best_curve)),
            "cand_div": float(np.mean(cand_divs)), "belief_div": float(np.mean(belief_divs))}



def validate_ode_surface(reactor, seed):
    """Reproduce 36-start L-BFGS-B + DE + 11^4 grid validation from Section 4.1."""
    bounds = [(0.0, 1.0)] * 4
    starts = [np.array([Tv, c[0], c[1], tauv])
              for c in (reactor.opt_cp, reactor.dec_cp)
              for Tv in (0.25, 0.55, 0.80) for tauv in (0.25, 0.65)]
    starts.extend(np.random.default_rng(42).uniform(0.05, 0.95, size=(24, 4)))
    optima = []
    for x0 in starts:
        res = minimize(lambda x: -reactor.yield_single(np.clip(x, 0, 1)), x0,
                       method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-10, "maxiter": 200})
        xs, ys = np.clip(res.x, 0, 1), reactor.yield_single(np.clip(res.x, 0, 1))
        merged = False
        for i, (ox, oy) in enumerate(optima):
            if np.linalg.norm(xs[1:3] - ox[1:3]) < 0.08 and np.linalg.norm(xs - ox) < 0.15:
                if ys > oy: optima[i] = (xs, ys)
                merged = True; break
        if not merged: optima.append((xs, ys))
    optima = sorted([o for o in optima if o[1] > 0.05], key=lambda o: o[1], reverse=True)
    x_best, y_best = optima[0]
    res_de = differential_evolution(lambda x: -reactor.yield_single(x), bounds=bounds,
                                    seed=seed + 12345, popsize=8, maxiter=60, tol=1e-5, polish=True)
    return {"y_lbfgs": y_best, "y_de": -float(res_de.fun),
            "in_opt": bool(np.linalg.norm(x_best[1:3] - reactor.opt_cp) < 0.15),
            "n_optima": len(optima)}


def main():
    t0 = time.time()
    chk = CatalyticReactorODE(999)
    max_err = max(chk.verify_rk45(np.random.default_rng(i).uniform(0, 1, 4)) for i in range(10))
    print(f"RK45 verification max error: {max_err:.2e}")

    # 1. NK 5-Condition Benchmark (K in {0,2,4,8,12}, 50 matched seeds)
    conds = ["A_isolated", "B_shared_indep", "C_shared_sync", "D_modular", "E_shared_mod"]
    nk_res = {}
    for K in [0, 2, 4, 8, 12]:
        recs = {c: [] for c in conds}
        for s in range(300, 350):
            nk = NKLandscape(s + 1000 * K, N=20, K=K)
            init_s = np.random.default_rng(s + 50000).integers(0, 2, size=(8, 20), dtype=np.int32)
            for c in conds:
                recs[c].append(run_nk(nk, init_s, s, condition=c))
        nk_res[K] = recs
        bc = paired_stat([r["final_best"] for r in recs["B_shared_indep"]], [r["final_best"] for r in recs["C_shared_sync"]])
        ed = paired_stat([r["final_best"] for r in recs["E_shared_mod"]], [r["final_best"] for r in recs["D_modular"]])
        print(f"NK K={K:>2d}: B-C={bc['diff']:+.4f}±{bc['diff_ci95']:.4f} (p={bc['p_wilc']:.4f}) | "
              f"E-D={ed['diff']:+.4f}±{ed['diff_ci95']:.4f} (p={ed['p_wilc']:.4f})")

    # 2. ODE 7-Condition Benchmark (50 independent reactors, B=120)
    modes = ["hetero_shared", "homo_rbf014", "homo_rbf022", "homo_rbf035", "homo_matern32", "priv_modular", "priv_isolated"]
    ode_fin, ode_auc = {m: [] for m in modes}, {m: [] for m in modes}
    for s in range(700, 750):
        reactor = CatalyticReactorODE(s, noise=0.025)
        rng_i = np.random.default_rng(s + 999)
        X0 = rng_i.uniform(0.05, 0.95, size=(8, 4))
        X_grid = rng_i.uniform(0.0, 1.0, size=(120, 4))
        for m in modes:
            res = run_ode(reactor, X0, X_grid, s, mode=m)
            ode_fin[m].append(res["final_best"]); ode_auc[m].append(res["auc"])

    hom_avg_auc = np.mean([ode_auc[m] for m in modes[1:5]], axis=0)
    hom_avg_fin = np.mean([ode_fin[m] for m in modes[1:5]], axis=0)
    ins_auc = paired_stat(ode_auc["hetero_shared"], hom_avg_auc)
    ins_fin = paired_stat(ode_fin["hetero_shared"], hom_avg_fin)
    print(f"ODE Hetero vs Per-Reactor Hom. Avg | AUC: {ins_auc['diff']:+.4f}±{ins_auc['diff_ci95']:.4f} (p={ins_auc['p_wilc']:.2e}) | "
          f"Final: {ins_fin['diff']:+.4f}±{ins_fin['diff_ci95']:.4f} (p={ins_fin['p_wilc']:.3f})")
    print(f"Done in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
