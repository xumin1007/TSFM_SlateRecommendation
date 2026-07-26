# Structural Simulator Core (Family ①) + Logging Policy + Level-1 Validation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (this project executes **inline**, teaching-paced, in three checkpoints). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the transparent structural simulator (environment family ①) with its logging policy, on-policy rollout value `V_rollout`, and exact `oracle_M`, all passing the OPE-independent subset of Level-1 program-correctness checks.

**Architecture:** Pure-numpy, seedable, functional core. A frozen `SimConfig` drives world generation. Every request is a single immutable `RequestContext` (user, candidate set `R_t(M)`, one shared latent demand, preference, and the logger's imperfect scores) — so the logger's decision and the reward come from the **same** request state. Policies expose both `sample(ctx, rng)` and `log_probability(slate, ctx)` so the OPE library (plan #2) can compute `π(S|x)`. Rollout evaluates a policy over a **shared, pre-generated** set of evaluation contexts with a **separate** policy RNG, so comparing two policies varies only the policy, not the contexts. This sub-project produces **no OPE estimators** — those live in plan #2, which consumes this simulator's `RequestContext` and `LoggingPolicy`.

**Tech Stack:** Python 3.11+, numpy, scipy, pytest. No ML frameworks in this sub-project.

**Spec references:** design doc §1.2, §3 (OPE scope), §4.A; appendix A §A.1, A.2, A.4, A.6, A.7 (Level-1). Families ②③, semi-synthetic calibration, and Levels 2–5 are out of scope (plans #3–#4).

---

## Frozen constants (pre-registration for this sub-project)

`SimConfig` defaults. Frozen here; experiments override via explicit config, never by editing defaults. **All generative parameters live in `SimConfig`** — no hidden module-level constants.

| Symbol | Meaning | Default |
|---|---|---|
| `latent_dim` (d) | user/item factor dim | 16 |
| `n_categories` (C) | item categories | 20 |
| `n_user_segments` (Z) | user segments | 5 |
| `alpha` (α) | demand weight in utility | 1.0 |
| `beta` (β) | preference weight in utility | 1.0 |
| `rho_pos` (ρ_pos) | PBM position decay `e_j=ρ^{j-1}` | 0.7 |
| `gamma0` (γ₀) | interaction strength (≥0) | 0.5 (use 0.0 for additive tests) |
| `lambda_u` (λ_u) | price sensitivity in buy logit | 0.5 |
| `tau_buy` (τ_buy) | buy threshold | 1.0 |
| `sigma_d` | latent-demand noise sd | 0.3 |
| `sigma_log` | logging-score noise sd | 0.5 |
| `epsilon` (ε) | logging uniform-mixture prob | 0.1 |
| `temperature` (T) | Plackett–Luce temperature | 1.0 |
| `price_logmean`, `price_logsd` | LogNormal price params | 0.0, 0.5 |
| `w_cat_sd` | category-affinity sd | 0.5 |
| `complement_fraction` | fraction of category pairs marked complements | 0.30 |
| `master_seed` | root RNG seed | 12345 |
| `n_mc` | rollout Monte-Carlo contexts | 4000 |
| `oracle_max_slates` | exhaustive-oracle cap on `P(M,K)` | 20000 |
| `reward_regime` | `"click"` or `"gmv"` | `"click"` |

**Rollout precision:** `V_rollout(π)` is an MC mean over `n_mc` shared contexts; report `SE = std/sqrt(n_mc)`. Precision target used in tests: `SE ≤ 0.02·|V_rollout|` at `n_mc=4000` for the default config.

**CI method:** normal-approximation `V_rollout ± 1.96·SE` (bootstrap deferred to plan #2).

**Oracle solver + optimality certificate:** `oracle_M` is **exhaustive enumeration** of ordered slates, invoked only when `P(M,K) ≤ oracle_max_slates`; returns `certificate="exhaustive"` (a true optimum). Above the cap it raises `OracleTooLargeError` (best-known search is plan #4/#5).

**Seed policy:** all randomness flows from `numpy.random.default_rng(seed)` via named streams (`rng_for(config, name)`); **context, policy, and outcome RNGs are separate streams**. No global `np.random`.

**Plan-validation failure policy:** `n_mc`, the 2% SE target, and every threshold are **frozen**. If a Level-1 check fails during execution, STOP: (1) record it as a plan-validation failure, (2) analyze root cause, (3) revise this plan explicitly with a dated note in the revision log below, (4) re-run. **Never** silently raise `n_mc` or relax a threshold to pass — that hides a real defect.

---

## File structure

```
pyproject.toml
src/slatesim/__init__.py
src/slatesim/config.py             # SimConfig + rng_for
src/slatesim/world.py              # World generation
src/slatesim/demand.py             # latent demand d_{i,t}
src/slatesim/preference.py         # preference m_{u,i}
src/slatesim/candidates.py         # coarse-rank set R_t(M)
src/slatesim/context.py            # RequestContext + build_context   <-- single source of truth
src/slatesim/exposure.py           # PBM examination e_j
src/slatesim/interaction.py        # kernel s + K-normalized Γ
src/slatesim/response.py           # utilities, click/buy, expected + sampled reward
src/slatesim/logging_policy.py     # sample_slate, slate_propensity, perm_count (over ctx)
src/slatesim/policies.py           # Policy protocol + Uniform / LoggingPolicy / TopKByScore
src/slatesim/environment.py        # eval contexts, dataset, rollout(policy, contexts)
src/slatesim/oracle.py             # exact oracle_M
src/slatesim/validation/level1.py  # Level-1 harness (OPE-independent subset)
tests/…                            # one test module per source module
```

---

# Checkpoint 1 — Request state: `SimConfig → World → demand/preference → candidates → RequestContext`

**Reality mapping (read before coding):** A `RequestContext` is *one recommendation request*: a user arrives, the system has a coarse-ranked candidate set `R_t(M)` of `M` items, each item has a latent (exposure-free) demand and this user has a preference for it, and the logging system holds an *imperfect* score over the candidates. **Known** at serve time: the candidate set and the logger's scores. **Unknown** to any policy (but known to the simulator, because we built it): the true demand/preference that drives clicks and the interaction structure. Keeping all of this in one immutable object is what guarantees the logger and the reward see the *same* world.

## Task 0: Project scaffold

**Files:** Create `pyproject.toml`, `src/slatesim/__init__.py`, `tests/__init__.py`

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "slatesim"
version = "0.0.1"
requires-python = ">=3.11"
dependencies = ["numpy>=1.26", "scipy>=1.11"]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

- [ ] **Step 2: Create empty packages** — `src/slatesim/__init__.py` and `tests/__init__.py` (empty).

- [ ] **Step 3: Verify collection** — Run: `pip install -e '.[dev]' && pytest` → Expected: `no tests ran` (exit 5).

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml src/slatesim/__init__.py tests/__init__.py
git commit -m "chore: scaffold slatesim package"
```

## Task 1: SimConfig + seed helpers

**Files:** Create `src/slatesim/config.py`; Test `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
import numpy as np
from slatesim.config import SimConfig, rng_for

def test_defaults_frozen():
    c = SimConfig()
    assert (c.latent_dim, c.n_categories, c.rho_pos) == (16, 20, 0.7)
    assert (c.gamma0, c.epsilon, c.n_mc) == (0.5, 0.1, 4000)
    assert (c.sigma_d, c.complement_fraction) == (0.3, 0.30)
    assert c.reward_regime == "click"

def test_rng_streams_reproducible_and_independent():
    c = SimConfig()
    a1 = rng_for(c, "context").random(3)
    a2 = rng_for(c, "context").random(3)
    b = rng_for(c, "policy").random(3)
    assert np.allclose(a1, a2)          # same stream -> same draws
    assert not np.allclose(a1, b)        # different stream -> different draws
```

- [ ] **Step 2: Run → FAIL** — `pytest tests/test_config.py -v` → `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

```python
# src/slatesim/config.py
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np

@dataclass(frozen=True)
class SimConfig:
    latent_dim: int = 16
    n_categories: int = 20
    n_user_segments: int = 5
    alpha: float = 1.0
    beta: float = 1.0
    rho_pos: float = 0.7
    gamma0: float = 0.5
    lambda_u: float = 0.5
    tau_buy: float = 1.0
    sigma_d: float = 0.3
    sigma_log: float = 0.5
    epsilon: float = 0.1
    temperature: float = 1.0
    price_logmean: float = 0.0
    price_logsd: float = 0.5
    w_cat_sd: float = 0.5
    complement_fraction: float = 0.30
    master_seed: int = 12345
    n_mc: int = 4000
    oracle_max_slates: int = 20000
    reward_regime: str = "click"  # "click" | "gmv"

def rng_for(config: SimConfig, stream: str) -> np.random.Generator:
    h = hashlib.sha256(f"{config.master_seed}:{stream}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))
```

- [ ] **Step 4: Run → PASS** — `pytest tests/test_config.py -v` (2 passed).

- [ ] **Step 5: Commit** — `git add src/slatesim/config.py tests/test_config.py && git commit -m "feat: SimConfig with frozen defaults and named RNG streams"`

## Task 2: World generation

**Files:** Create `src/slatesim/world.py`; Test `tests/test_world.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_world.py
import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world

def test_world_shapes_and_ranges():
    c = SimConfig(); w = generate_world(c, n_items=200, n_users=50)
    assert w.item_factors.shape == (200, c.latent_dim)
    assert w.user_factors.shape == (50, c.latent_dim)
    assert w.item_category.shape == (200,) and int(w.item_category.max()) < c.n_categories
    assert w.prices.shape == (200,) and bool((w.prices > 0).all())
    assert w.user_segment.shape == (50,) and int(w.user_segment.max()) < c.n_user_segments
    G = w.category_complement
    assert G.shape == (c.n_categories, c.n_categories)
    assert np.array_equal(G, G.T) and bool((np.diag(G) == 0).all())
    assert set(np.unique(G)).issubset({0, 1})

def test_world_reproducible():
    c = SimConfig()
    w1 = generate_world(c, 30, 10); w2 = generate_world(c, 30, 10)
    assert np.allclose(w1.item_factors, w2.item_factors)
    assert np.array_equal(w1.item_category, w2.item_category)
```

- [ ] **Step 2: Run → FAIL** — `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

```python
# src/slatesim/world.py
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .config import SimConfig, rng_for

@dataclass(frozen=True)
class World:
    item_category: np.ndarray
    item_factors: np.ndarray
    item_base_demand: np.ndarray
    prices: np.ndarray
    user_segment: np.ndarray
    user_factors: np.ndarray
    w_cat: np.ndarray
    category_complement: np.ndarray

def generate_world(config: SimConfig, n_items: int, n_users: int) -> World:
    rng = rng_for(config, "world")
    d, C, Z = config.latent_dim, config.n_categories, config.n_user_segments
    item_category = rng.integers(0, C, size=n_items)
    item_factors = rng.standard_normal((n_items, d))
    item_base_demand = rng.standard_normal(n_items)
    prices = rng.lognormal(config.price_logmean, config.price_logsd, size=n_items)
    user_segment = rng.integers(0, Z, size=n_users)
    user_factors = rng.standard_normal((n_users, d))
    w_cat = rng.standard_normal((Z, C)) * config.w_cat_sd
    G = np.zeros((C, C), dtype=int)
    iu, ju = np.triu_indices(C, k=1)
    comp = rng.random(iu.size) < config.complement_fraction
    G[iu[comp], ju[comp]] = 1
    G = G + G.T
    return World(item_category, item_factors, item_base_demand, prices,
                 user_segment, user_factors, w_cat, G)
```

- [ ] **Step 4: Run → PASS** (2 passed).

- [ ] **Step 5: Commit** — `git commit -am "feat: World generation (config-driven complement fraction)"` (after `git add`).

## Task 3: Latent demand

**Files:** Create `src/slatesim/demand.py`; Test `tests/test_demand.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_demand.py
import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.demand import latent_demand

def test_demand_positive():
    c = SimConfig(); w = generate_world(c, 40, 10)
    d = latent_demand(w, c, np.random.default_rng(0))
    assert d.shape == (40,) and bool((d > 0).all())

def test_demand_tracks_base():
    c = SimConfig(); w = generate_world(c, 500, 5)
    logd = np.log(latent_demand(w, c, np.random.default_rng(1)))
    assert np.corrcoef(logd, w.item_base_demand)[0, 1] > 0.8
```

- [ ] **Step 2: Run → FAIL**.

- [ ] **Step 3: Implement**

```python
# src/slatesim/demand.py
from __future__ import annotations
import numpy as np
from .world import World
from .config import SimConfig

def latent_demand(world: World, config: SimConfig, rng: np.random.Generator) -> np.ndarray:
    """Exposure-free potential demand d_i>0 (log-normal around base a_i, sd=config.sigma_d)."""
    log_d = world.item_base_demand + rng.standard_normal(world.item_base_demand.shape) * config.sigma_d
    return np.exp(log_d)
```

- [ ] **Step 4: Run → PASS** (2 passed). **Step 5: Commit** `feat: config-driven latent demand`.

## Task 4: Preference

**Files:** Create `src/slatesim/preference.py`; Test `tests/test_preference.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_preference.py
import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.preference import preference_row

def test_preference_matches_definition():
    c = SimConfig(); w = generate_world(c, 20, 8); u = 3
    m = preference_row(w, u)
    expected = w.user_factors[u] @ w.item_factors.T + w.w_cat[w.user_segment[u], w.item_category]
    assert m.shape == (20,) and np.allclose(m, expected)
```

- [ ] **Step 2: Run → FAIL**. **Step 3: Implement**

```python
# src/slatesim/preference.py
from __future__ import annotations
import numpy as np
from .world import World

def preference_row(world: World, user: int) -> np.ndarray:
    return world.user_factors[user] @ world.item_factors.T \
        + world.w_cat[world.user_segment[user], world.item_category]
```

- [ ] **Step 4: Run → PASS**. **Step 5: Commit** `feat: user-item preference row`.

## Task 5: Candidate set R_t(M)

**Files:** Create `src/slatesim/candidates.py`; Test `tests/test_candidates.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_candidates.py
import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.candidates import sample_candidate_set

def test_candidate_set_distinct_and_sized():
    c = SimConfig(); w = generate_world(c, 300, 5)
    R = sample_candidate_set(w, M=50, rng=np.random.default_rng(3))
    assert R.shape == (50,) and len(set(R.tolist())) == 50 and int(R.max()) < 300

def test_candidate_set_reproducible():
    c = SimConfig(); w = generate_world(c, 300, 5)
    R1 = sample_candidate_set(w, 50, np.random.default_rng(7))
    R2 = sample_candidate_set(w, 50, np.random.default_rng(7))
    assert np.array_equal(R1, R2)
```

- [ ] **Step 2: Run → FAIL**. **Step 3: Implement**

```python
# src/slatesim/candidates.py
from __future__ import annotations
import numpy as np
from .world import World

def sample_candidate_set(world: World, M: int, rng: np.random.Generator) -> np.ndarray:
    """Coarse-rank set R_t(M): M distinct items, popularity-weighted (exp(a_i)), no replacement."""
    I = world.item_base_demand.shape[0]
    if M > I:
        raise ValueError(f"M={M} exceeds item count {I}")
    w = np.exp(world.item_base_demand - world.item_base_demand.max())
    return rng.choice(I, size=M, replace=False, p=w / w.sum())
```

- [ ] **Step 4: Run → PASS**. **Step 5: Commit** `feat: coarse-rank candidate set`.

## Task 6: RequestContext (single source of truth)

**Files:** Create `src/slatesim/context.py`; Test `tests/test_context.py`

`RequestContext` fixes, for one request: `user`, `R` (M items), `log_demand` (one shared draw over all items), `pref_row` (this user, all items), and `scores` (the logger's imperfect view over `R` = `α·log_demand + β·pref + noise`, **no** interaction). The logger's scores and the reward both read `log_demand`/`pref_row`, so they see the same world.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_context.py
import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.context import build_context

def test_context_fields_and_consistency():
    c = SimConfig(); w = generate_world(c, 200, 30)
    ctx = build_context(w, c, M=20, rng=np.random.default_rng(0))
    assert ctx.R.shape == (20,) and ctx.scores.shape == (20,)
    assert ctx.log_demand.shape == (200,) and ctx.pref_row.shape == (200,)
    # scores are computed from the SAME log_demand/pref that reward will use, minus interaction, plus noise
    base = c.alpha * ctx.log_demand[ctx.R] + c.beta * ctx.pref_row[ctx.R]
    resid = ctx.scores - base
    assert resid.std() > 0                      # noise present
    assert abs(resid.mean()) < 0.5              # noise is zero-mean-ish, not a second demand draw

def test_context_reproducible():
    c = SimConfig(); w = generate_world(c, 100, 10)
    a = build_context(w, c, 15, np.random.default_rng(4))
    b = build_context(w, c, 15, np.random.default_rng(4))
    assert np.array_equal(a.R, b.R) and np.allclose(a.log_demand, b.log_demand) \
        and np.allclose(a.scores, b.scores)
```

- [ ] **Step 2: Run → FAIL** — `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

```python
# src/slatesim/context.py
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .world import World
from .config import SimConfig
from .demand import latent_demand
from .preference import preference_row
from .candidates import sample_candidate_set

@dataclass(frozen=True)
class RequestContext:
    user: int
    R: np.ndarray            # (M,) item ids
    log_demand: np.ndarray   # (I,) log potential demand (one shared draw)
    pref_row: np.ndarray     # (I,) preference for this user
    scores: np.ndarray       # (M,) logger's imperfect score over R

def build_context(world: World, config: SimConfig, M: int, rng: np.random.Generator) -> RequestContext:
    user = int(rng.integers(0, world.user_factors.shape[0]))
    log_demand = np.log(latent_demand(world, config, rng))   # ONE demand draw for this request
    pref_row = preference_row(world, user)
    R = sample_candidate_set(world, M, rng)
    noise = rng.standard_normal(M) * config.sigma_log
    scores = config.alpha * log_demand[R] + config.beta * pref_row[R] + noise
    return RequestContext(user, R, log_demand, pref_row, scores)
```

- [ ] **Step 4: Run → PASS** (2 passed).

- [ ] **Step 5: Commit** — `git commit -am "feat: RequestContext as single per-request state (shared demand)"`.

### ⏸ Checkpoint 1 gate

Run `pytest` (all Tasks 0–6 green). Then run and paste one real context:

```bash
python -c "
import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.context import build_context
c=SimConfig(); w=generate_world(c,200,30)
ctx=build_context(w,c,M=8,rng=np.random.default_rng(0))
print('user', ctx.user); print('R', ctx.R)
print('logger scores', np.round(ctx.scores,2))
print('true pref over R', np.round(ctx.pref_row[ctx.R],2))
"
```
**Stop and review** the printed context (does the logger's ranking of `R` look like a noisy version of true preference+demand?) before Checkpoint 2.

---

# Checkpoint 2 — Mechanisms: `PBM → interaction → response → logging policy/propensity → policies`

**Reality mapping:** position bias (PBM) says lower slots are examined less; interaction says a slate's items compete/complement; the response model turns "examined × attractive" into clicks and clicks×(price-sensitive) into buys. The **logging policy** is the deployed recommender that generated the logs: it ranks by an imperfect score with some exploration, and — crucially for OPE — we can compute the exact probability `μ(S|x)` it assigned to any slate. **Known**: `μ(S|x)` (we designed it). **Unknown to a learner**: the true response model. A target policy `π` must also expose `π(S|x)` so IPS/DR (plan #2) can form `π/μ`.

## Task 7: PBM exposure

**Files:** Create `src/slatesim/exposure.py`; Test `tests/test_exposure.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_exposure.py
import numpy as np
from slatesim.exposure import examination_probs

def test_examination_curve():
    e = examination_probs(K=4, rho_pos=0.7)
    assert np.allclose(e, [1.0, 0.7, 0.49, 0.343]) and bool((np.diff(e) < 0).all())
```

- [ ] **Step 2: Run → FAIL**. **Step 3: Implement**

```python
# src/slatesim/exposure.py
from __future__ import annotations
import numpy as np

def examination_probs(K: int, rho_pos: float) -> np.ndarray:
    return rho_pos ** np.arange(K)
```

- [ ] **Step 4: Run → PASS**. **Step 5: Commit** `feat: PBM examination`.

## Task 8: Interaction kernel + K-normalized Γ

**Files:** Create `src/slatesim/interaction.py`; Test `tests/test_interaction.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_interaction.py
import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.interaction import pair_sign, slate_gamma

def test_pair_sign_same_category_is_substitute():
    c = SimConfig(); w = generate_world(c, 60, 3)
    same = np.where(w.item_category == w.item_category[0])[0]
    assert pair_sign(w, int(same[0]), int(same[1])) == -1

def test_pair_sign_complement_pair_is_plus_one():
    c = SimConfig(); w = generate_world(c, 60, 3)
    C = c.n_categories
    comp_pairs = np.argwhere(w.category_complement == 1)
    ca, cb = int(comp_pairs[0][0]), int(comp_pairs[0][1])
    i = int(np.where(w.item_category == ca)[0][0]); k = int(np.where(w.item_category == cb)[0][0])
    assert pair_sign(w, i, k) == 1

def test_slate_gamma_normalized_by_K():
    c = SimConfig(); w = generate_world(c, 120, 3)
    cat0 = np.where(w.item_category == w.item_category[0])[0][:3]; K = 3
    g = slate_gamma(w, cat0, gamma0=0.5, K=K)
    assert g.shape == (3,) and np.allclose(g, 0.5 / (K - 1) * (-2))

def test_slate_gamma_zero_when_gamma0_zero():
    c = SimConfig(); w = generate_world(c, 50, 3)
    assert np.allclose(slate_gamma(w, np.array([0, 1, 2]), 0.0, 3), 0.0)
```

- [ ] **Step 2: Run → FAIL**. **Step 3: Implement**

```python
# src/slatesim/interaction.py
from __future__ import annotations
import numpy as np
from .world import World

def pair_sign(world: World, i: int, k: int) -> int:
    ci, ck = int(world.item_category[i]), int(world.item_category[k])
    if ci == ck:
        return -1
    return int(world.category_complement[ci, ck])

def slate_gamma(world: World, slate: np.ndarray, gamma0: float, K: int) -> np.ndarray:
    slate = np.asarray(slate)
    gamma = np.zeros(K)
    if K < 2 or gamma0 == 0.0:
        return gamma
    for j in range(K):
        total = sum(pair_sign(world, int(slate[j]), int(slate[k])) for k in range(K) if k != j)
        gamma[j] = gamma0 / (K - 1) * total
    return gamma
```

- [ ] **Step 4: Run → PASS** (4 passed). **Step 5: Commit** `feat: interaction kernel + K-normalized gamma`.

## Task 9: Response model

**Files:** Create `src/slatesim/response.py`; Test `tests/test_response.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_response.py
import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.preference import preference_row
from slatesim.exposure import examination_probs
from slatesim.response import slate_utilities, expected_reward, sample_outcomes

def sigmoid(x): return 1 / (1 + np.exp(-x))

def test_utilities_have_no_position_intercept():
    c = SimConfig(); w = generate_world(c, 50, 5)
    logd = np.zeros(50); m = np.zeros(50); slate = np.array([0, 1, 2])
    U = slate_utilities(w, slate, logd, m, gamma0=0.0, K=3, alpha=1.0, beta=1.0)
    assert U.shape == (3,) and np.isclose(U[0], U[1]) and np.isclose(U[1], U[2])

def test_expected_reward_additive_when_gamma0_zero():
    c = SimConfig(); w = generate_world(c, 80, 5); u = 2
    logd = w.item_base_demand; m = preference_row(w, u); slate = np.array([5, 9, 12]); K = 3
    e = examination_probs(K, c.rho_pos)
    q = expected_reward(w, slate, logd, m, e, c, gamma0=0.0, regime="click")
    U = slate_utilities(w, slate, logd, m, 0.0, K, c.alpha, c.beta)
    assert np.isclose(q, float((e * sigmoid(U)).sum()))

def test_zero_examination_gives_zero_clicks():
    c = SimConfig(); w = generate_world(c, 40, 5)
    clicks, buys = sample_outcomes(w, np.array([0, 1, 2]), w.item_base_demand, np.zeros(40),
                                   e=np.zeros(3), config=c, gamma0=0.0, rng=np.random.default_rng(0))
    assert clicks.sum() == 0 and buys.sum() == 0
```

- [ ] **Step 2: Run → FAIL**. **Step 3: Implement**

```python
# src/slatesim/response.py
from __future__ import annotations
import numpy as np
from .interaction import slate_gamma

def _sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def slate_utilities(world, slate, log_demand, pref_row, gamma0, K, alpha, beta):
    slate = np.asarray(slate)
    return alpha * log_demand[slate] + beta * pref_row[slate] + slate_gamma(world, slate, gamma0, K)

def _buy_prob(world, slate, U, config):
    return _sigmoid(U - config.lambda_u * np.log(world.prices[np.asarray(slate)]) - config.tau_buy)

def expected_reward(world, slate, log_demand, pref_row, e, config, gamma0, regime):
    """Conditional expected reward q(S,x)=E[r|S,x] (no sampling)."""
    slate = np.asarray(slate); K = len(slate)
    U = slate_utilities(world, slate, log_demand, pref_row, gamma0, K, config.alpha, config.beta)
    p_click = e * _sigmoid(U)
    if regime == "click":
        return float(p_click.sum())
    if regime == "gmv":
        return float((world.prices[slate] * p_click * _buy_prob(world, slate, U, config)).sum())
    raise ValueError(regime)

def sample_outcomes(world, slate, log_demand, pref_row, e, config, gamma0, rng):
    slate = np.asarray(slate); K = len(slate)
    U = slate_utilities(world, slate, log_demand, pref_row, gamma0, K, config.alpha, config.beta)
    examined = rng.random(K) < e
    clicks = (examined & (rng.random(K) < _sigmoid(U))).astype(int)
    buys = (clicks.astype(bool) & (rng.random(K) < _buy_prob(world, slate, U, config))).astype(int)
    return clicks, buys

def reward_from_outcomes(world, slate, clicks, buys, regime):
    if regime == "click":
        return float(np.asarray(clicks).sum())
    if regime == "gmv":
        return float((world.prices[np.asarray(slate)] * np.asarray(buys)).sum())
    raise ValueError(regime)
```

- [ ] **Step 4: Run → PASS** (3 passed). **Step 5: Commit** `feat: response model (utilities, click/buy, expected+sampled reward)`.

## Task 10: Logging policy + slate propensity (over context)

**Files:** Create `src/slatesim/logging_policy.py`; Test `tests/test_logging_policy.py`

Mixture `μ = (1−ε)·PL(scores/T over R) + ε·Uniform_ordered(R,K)`, **slate-level** coin; propensity uses denominator `P(M,K)`. Operates on a `RequestContext` (uses `ctx.R`, `ctx.scores`).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_logging_policy.py
import itertools
import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.context import build_context
from slatesim.logging_policy import perm_count, sample_slate, slate_propensity

def test_perm_count():
    assert perm_count(5, 3) == 60

def test_propensity_sums_to_one_small():
    c = SimConfig(); w = generate_world(c, 30, 5)
    ctx = build_context(w, c, M=4, rng=np.random.default_rng(0)); K = 2
    total = sum(slate_propensity(ctx.R[list(p)], ctx, K, c.epsilon, c.temperature)
                for p in itertools.permutations(range(len(ctx.R)), K))
    assert np.isclose(total, 1.0, atol=1e-9)

def test_sampled_propensity_matches_recomputation():
    c = SimConfig(); w = generate_world(c, 30, 5)
    ctx = build_context(w, c, M=6, rng=np.random.default_rng(1)); K = 3
    slate, prop = sample_slate(ctx, K, c.epsilon, c.temperature, np.random.default_rng(2))
    assert np.isclose(prop, slate_propensity(slate, ctx, K, c.epsilon, c.temperature), atol=1e-12)
    assert 0.0 < prop <= 1.0

def test_full_support_when_epsilon_positive():
    c = SimConfig(); w = generate_world(c, 20, 5)
    ctx = build_context(w, c, M=5, rng=np.random.default_rng(2)); K = 2
    for p in itertools.permutations(range(len(ctx.R)), K):
        assert slate_propensity(ctx.R[list(p)], ctx, K, c.epsilon, c.temperature) > 0
```

- [ ] **Step 2: Run → FAIL**. **Step 3: Implement**

```python
# src/slatesim/logging_policy.py
from __future__ import annotations
import numpy as np

def perm_count(M: int, K: int) -> int:
    out = 1
    for j in range(K):
        out *= (M - j)
    return out

def _pl_prob_of_ordered(local_idx, scores, K, T):
    logits = scores / T
    remaining = list(range(len(scores)))
    prob = 1.0
    for step in range(K):
        idx = local_idx[step]
        rl = logits[remaining] - logits[remaining].max()
        w = np.exp(rl)
        prob *= w[remaining.index(idx)] / w.sum()
        remaining.remove(idx)
    return prob

def _to_local(slate, R):
    pos = {int(item): j for j, item in enumerate(R)}
    return [pos[int(s)] for s in slate]

def slate_propensity(slate, ctx, K, epsilon, T) -> float:
    local = _to_local(slate, ctx.R)
    pl = _pl_prob_of_ordered(local, ctx.scores, K, T)
    uniform = 1.0 / perm_count(len(ctx.R), K)
    return (1.0 - epsilon) * pl + epsilon * uniform

def sample_slate(ctx, K, epsilon, T, rng):
    M = len(ctx.R)
    if rng.random() < epsilon:
        local = list(rng.choice(M, size=K, replace=False))
    else:
        logits = ctx.scores / T
        remaining = list(range(M)); local = []
        for _ in range(K):
            rl = logits[remaining] - logits[remaining].max()
            w = np.exp(rl); p = w / w.sum()
            pick = remaining[rng.choice(len(remaining), p=p)]
            local.append(pick); remaining.remove(pick)
    slate = ctx.R[local]
    return slate, slate_propensity(slate, ctx, K, epsilon, T)
```

- [ ] **Step 4: Run → PASS** (4 passed). **Step 5: Commit** `feat: mixture logging policy with exact P(M,K) propensity over context`.

## Task 11: Policy interface (sample + log_probability)

**Files:** Create `src/slatesim/policies.py`; Test `tests/test_policies.py`

Every policy exposes `sample(ctx, rng)` and `log_probability(slate, ctx)`. `LoggingPolicy` is the real stochastic `μ` (data-collector *and* a valid target for the future π=μ null test). `TopKByScore` is deterministic. `UniformPolicy` always takes `K`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_policies.py
import itertools
import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.context import build_context
from slatesim.policies import UniformPolicy, LoggingPolicy, TopKByScore
from slatesim.logging_policy import perm_count

def ctx_of(M=5, seed=0):
    c = SimConfig(); w = generate_world(c, 40, 5)
    return build_context(w, c, M, np.random.default_rng(seed)), c

def test_uniform_logprob_is_uniform_over_perms():
    ctx, c = ctx_of(M=5); pol = UniformPolicy(K=2)
    slate = pol.sample(ctx, np.random.default_rng(0))
    assert slate.shape == (2,)
    assert np.isclose(pol.log_probability(slate, ctx), -np.log(perm_count(5, 2)))

def test_uniform_probabilities_sum_to_one():
    ctx, c = ctx_of(M=5); pol = UniformPolicy(K=2)
    total = sum(np.exp(pol.log_probability(ctx.R[list(p)], ctx))
                for p in itertools.permutations(range(5), 2))
    assert np.isclose(total, 1.0)

def test_logging_policy_logprob_matches_propensity():
    ctx, c = ctx_of(M=6); pol = LoggingPolicy(c, K=3)
    slate = pol.sample(ctx, np.random.default_rng(1))
    assert np.isclose(np.exp(pol.log_probability(slate, ctx)), pol.propensity(slate, ctx))

def test_topk_is_deterministic_with_sharp_logprob():
    ctx, c = ctx_of(M=6); pol = TopKByScore(K=3)
    s1 = pol.sample(ctx, np.random.default_rng(1))
    s2 = pol.sample(ctx, np.random.default_rng(999))
    assert np.array_equal(s1, s2)                          # deterministic
    assert pol.log_probability(s1, ctx) == 0.0             # prob 1 on its own slate
    other = ctx.R[[i for i in range(6) if ctx.R[i] not in s1.tolist()][:3]]
    assert pol.log_probability(other, ctx) == -np.inf
```

- [ ] **Step 2: Run → FAIL**. **Step 3: Implement**

```python
# src/slatesim/policies.py
from __future__ import annotations
from typing import Protocol
import numpy as np
from .logging_policy import perm_count, sample_slate, slate_propensity

class Policy(Protocol):
    def sample(self, ctx, rng) -> np.ndarray: ...
    def log_probability(self, slate, ctx) -> float: ...

class UniformPolicy:
    def __init__(self, K: int): self.K = K
    def sample(self, ctx, rng):
        return ctx.R[list(rng.choice(len(ctx.R), size=self.K, replace=False))]
    def log_probability(self, slate, ctx):
        return -float(np.log(perm_count(len(ctx.R), self.K)))

class LoggingPolicy:
    """The real mixture logging policy mu: data-collector AND valid stochastic target."""
    def __init__(self, config, K: int): self.config = config; self.K = K
    def sample(self, ctx, rng):
        slate, _ = sample_slate(ctx, self.K, self.config.epsilon, self.config.temperature, rng)
        return slate
    def propensity(self, slate, ctx):
        return slate_propensity(slate, ctx, self.K, self.config.epsilon, self.config.temperature)
    def log_probability(self, slate, ctx):
        return float(np.log(self.propensity(slate, ctx)))

class TopKByScore:
    """Deterministic top-K by ctx.scores; probability 1 on that ordered slate, else 0."""
    def __init__(self, K: int): self.K = K
    def sample(self, ctx, rng=None):
        return ctx.R[np.argsort(-ctx.scores)[: self.K]]
    def log_probability(self, slate, ctx):
        return 0.0 if np.array_equal(np.asarray(slate), self.sample(ctx)) else -np.inf
```

- [ ] **Step 4: Run → PASS** (4 passed). **Step 5: Commit** `feat: Policy interface with sample + log_probability (Uniform/Logging/TopK)`.

### ⏸ Checkpoint 2 gate

Run `pytest` (Tasks 0–11 green). Then print a real logged interaction and its propensity:

```bash
python -c "
import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.context import build_context
from slatesim.policies import LoggingPolicy
from slatesim.response import sample_outcomes, reward_from_outcomes
c=SimConfig(); w=generate_world(c,200,30)
ctx=build_context(w,c,M=20,rng=np.random.default_rng(0))
mu=LoggingPolicy(c,K=3); rng=np.random.default_rng(1)
slate=mu.sample(ctx,rng); prop=mu.propensity(slate,ctx)
cl,bu=sample_outcomes(w,slate,ctx.log_demand,ctx.pref_row,__import__('slatesim.exposure',fromlist=['examination_probs']).examination_probs(3,c.rho_pos),c,c.gamma0,rng)
print('slate',slate,'propensity',round(prop,5),'clicks',cl,'reward',reward_from_outcomes(w,slate,cl,bu,'click'))
"
```
**Stop and review**: is `propensity` in (0,1], and does the shown slate look score-driven with occasional exploration? before Checkpoint 3.

---

# Checkpoint 3 — Value & correctness: `logged dataset → rollout → oracle_M → Level-1`

**Reality mapping:** the *logged dataset* is what a deployed system records. *Rollout* answers "what would policy π earn if deployed?" using the simulator's known response — this is the `V_rollout(π)` that plan #2's OPE estimators will try to recover from logs alone. `oracle_M` is the best achievable within `R`, giving `regret_M = oracle − V`. Level-1 checks the plumbing is correct **before** any estimator is trusted. **Known**: everything (it's a simulator). The discipline: separate the RNG that draws *contexts* from the RNG that drives a *policy*, so two policies are compared on identical requests.

## Task 12: Environment (shared eval contexts, dataset, rollout)

**Files:** Create `src/slatesim/environment.py`; Test `tests/test_environment.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_environment.py
import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.environment import Environment
from slatesim.policies import UniformPolicy, TopKByScore

def make_env(**kw):
    c = SimConfig(**kw); w = generate_world(c, 200, 40)
    return Environment(world=w, config=c, M=20, K=3), c

def test_dataset_records_complete():
    env, c = make_env()
    data = env.generate_dataset(n=300, seed_stream="ds1")
    assert len(data) == 300
    r = data[0]
    assert r.slate.shape == (3,) and 0 < r.propensity <= 1
    assert set(r.slate.tolist()).issubset(set(r.ctx.R.tolist())) and r.clicks.shape == (3,)

def test_shared_contexts_make_policies_comparable():
    env, c = make_env()
    ctxs = env.make_eval_contexts(n=1000, seed_stream="ev")
    # same contexts object drives both rollouts; only the policy differs
    v_top, se_top = env.rollout(TopKByScore(3), ctxs, seed_stream="p1")
    v_uni, se_uni = env.rollout(UniformPolicy(3), ctxs, seed_stream="p2")
    assert se_top > 0 and se_uni > 0
    assert v_top > v_uni            # score-greedy should beat uniform on average
    assert se_top <= 0.02 * max(v_top, 1e-6)   # frozen precision target (n=1000 -> loosen? see gate)

def test_rollout_reproducible_same_stream():
    env, c = make_env()
    ctxs = env.make_eval_contexts(n=500, seed_stream="ev")
    v1, _ = env.rollout(UniformPolicy(3), ctxs, seed_stream="same")
    v2, _ = env.rollout(UniformPolicy(3), ctxs, seed_stream="same")
    assert v1 == v2

def test_more_contexts_shrink_se():
    env, c = make_env()
    _, se_small = env.rollout(UniformPolicy(3), env.make_eval_contexts(500, "a"), "p")
    _, se_big = env.rollout(UniformPolicy(3), env.make_eval_contexts(8000, "b"), "p")
    assert np.isfinite(se_small) and se_big < se_small
```

Note: the 2% target is defined at `n_mc=4000` (Frozen constants). The comparability test uses `n=1000` only to keep it fast; if `se_top ≤ 0.02·v_top` does not hold at n=1000, **do not relax the constant** — change the test to build `env.make_eval_contexts(c.n_mc, "ev")` (the frozen size) rather than 1000. The precision constant is authoritative.

- [ ] **Step 2: Run → FAIL**. **Step 3: Implement**

```python
# src/slatesim/environment.py
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .config import SimConfig, rng_for
from .world import World
from .context import RequestContext, build_context
from .exposure import examination_probs
from .response import sample_outcomes, reward_from_outcomes, expected_reward
from .policies import LoggingPolicy

@dataclass
class LogRecord:
    ctx: RequestContext
    slate: np.ndarray
    propensity: float
    clicks: np.ndarray
    buys: np.ndarray
    reward: float

class Environment:
    def __init__(self, world: World, config: SimConfig, M: int, K: int, gamma0=None, regime=None):
        self.world = world; self.config = config; self.M = M; self.K = K
        self.gamma0 = config.gamma0 if gamma0 is None else gamma0
        self.regime = config.reward_regime if regime is None else regime
        self.e = examination_probs(K, config.rho_pos)

    def make_eval_contexts(self, n: int, seed_stream: str):
        rng = rng_for(self.config, f"context:{seed_stream}")
        return [build_context(self.world, self.config, self.M, rng) for _ in range(n)]

    def generate_dataset(self, n: int, seed_stream: str):
        ctx_rng = rng_for(self.config, f"context:{seed_stream}")
        log_rng = rng_for(self.config, f"policy:{seed_stream}")
        out_rng = rng_for(self.config, f"outcome:{seed_stream}")
        mu = LoggingPolicy(self.config, self.K)
        out = []
        for _ in range(n):
            ctx = build_context(self.world, self.config, self.M, ctx_rng)
            slate = mu.sample(ctx, log_rng)
            prop = mu.propensity(slate, ctx)
            clicks, buys = sample_outcomes(self.world, slate, ctx.log_demand, ctx.pref_row,
                                           self.e, self.config, self.gamma0, out_rng)
            reward = reward_from_outcomes(self.world, slate, clicks, buys, self.regime)
            out.append(LogRecord(ctx, slate, prop, clicks, buys, reward))
        return out

    def rollout(self, policy, contexts, seed_stream: str):
        """V_rollout(policy) over SHARED contexts; policy RNG is separate."""
        pol_rng = rng_for(self.config, f"policy:{seed_stream}")
        vals = np.array([
            expected_reward(self.world, policy.sample(ctx, pol_rng), ctx.log_demand,
                            ctx.pref_row, self.e, self.config, self.gamma0, self.regime)
            for ctx in contexts
        ])
        return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(len(contexts)))
```

- [ ] **Step 4: Run → PASS**. If `test_shared_contexts_make_policies_comparable` fails only on the SE target at n=1000, change that test to use `env.make_eval_contexts(c.n_mc, "ev")` (frozen size) — never edit `n_mc` or the 0.02 constant. **Step 5: Commit** `feat: environment (shared eval contexts, dataset, rollout with separated RNGs)`.

## Task 13: Exact oracle_M

**Files:** Create `src/slatesim/oracle.py`; Test `tests/test_oracle.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_oracle.py
import itertools
import numpy as np
import pytest
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.environment import Environment
from slatesim.oracle import oracle_M, OracleTooLargeError
from slatesim.response import expected_reward

def test_oracle_matches_bruteforce_and_dominates():
    c = SimConfig(); w = generate_world(c, 60, 10)
    env = Environment(w, c, M=6, K=2)
    ctx = env.make_eval_contexts(1, "o")[0]
    best_v, best_slate, cert = oracle_M(env, ctx)
    assert cert == "exhaustive"
    for p in itertools.permutations(range(len(ctx.R)), env.K):
        v = expected_reward(w, ctx.R[list(p)], ctx.log_demand, ctx.pref_row, env.e, c, env.gamma0, env.regime)
        assert v <= best_v + 1e-12

def test_oracle_raises_when_too_large():
    c = SimConfig(oracle_max_slates=100); w = generate_world(c, 500, 5)
    env = Environment(w, c, M=200, K=5)
    ctx = env.make_eval_contexts(1, "o")[0]
    with pytest.raises(OracleTooLargeError):
        oracle_M(env, ctx)
```

- [ ] **Step 2: Run → FAIL**. **Step 3: Implement**

```python
# src/slatesim/oracle.py
from __future__ import annotations
import itertools
import numpy as np
from .response import expected_reward
from .logging_policy import perm_count

class OracleTooLargeError(Exception):
    pass

def oracle_M(env, ctx):
    """Exact best-in-R ordered K-slate by exhaustive enumeration (true optimum)."""
    M, K = len(ctx.R), env.K
    n = perm_count(M, K)
    if n > env.config.oracle_max_slates:
        raise OracleTooLargeError(f"P({M},{K})={n} > cap {env.config.oracle_max_slates}")
    best_v, best_slate = -np.inf, None
    for p in itertools.permutations(range(M), K):
        slate = ctx.R[list(p)]
        v = expected_reward(env.world, slate, ctx.log_demand, ctx.pref_row,
                            env.e, env.config, env.gamma0, env.regime)
        if v > best_v:
            best_v, best_slate = v, slate
    return best_v, best_slate, "exhaustive"
```

- [ ] **Step 4: Run → PASS**. **Step 5: Commit** `feat: exact oracle_M with exhaustiveness certificate`.

## Task 14: Level-1 validation harness (OPE-independent subset)

**Files:** Create `src/slatesim/validation/__init__.py` (empty), `src/slatesim/validation/level1.py`; Test `tests/test_level1.py`

Checks achievable **without** OPE (appendix A.7 Level-1): (a) `Σ_S μ(S|x)=1` at small M,K; (b) dataset propensity∈(0,1], finite; (c) `oracle_M` dominates a random sample; (d) rollout SE meets the frozen target and shrinks with `n_mc`; (e) reproducibility. Null-test / analytic recovery need estimators → plan #2.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_level1.py
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.environment import Environment
from slatesim.validation.level1 import run_level1

def test_level1_passes_default_env():
    c = SimConfig(); w = generate_world(c, 200, 40)
    env = Environment(w, c, M=6, K=2)   # small M,K so propensity enumeration is cheap
    report = run_level1(env)
    assert report.all_passed, report.failures
```

- [ ] **Step 2: Run → FAIL**. **Step 3: Implement**

```python
# src/slatesim/validation/level1.py
from __future__ import annotations
from dataclasses import dataclass, field
import itertools
import numpy as np
from ..environment import Environment
from ..logging_policy import slate_propensity
from ..policies import UniformPolicy
from ..oracle import oracle_M
from ..response import expected_reward

@dataclass
class Level1Report:
    checks: dict = field(default_factory=dict)
    @property
    def all_passed(self): return all(self.checks.values())
    @property
    def failures(self): return [k for k, v in self.checks.items() if not v]

def run_level1(env: Environment, atol=1e-9) -> Level1Report:
    c = env.config
    ctxs = env.make_eval_contexts(c.n_mc, "level1")
    ctx = ctxs[0]

    total = sum(slate_propensity(ctx.R[list(p)], ctx, env.K, c.epsilon, c.temperature)
                for p in itertools.permutations(range(len(ctx.R)), env.K))
    check_norm = bool(np.isclose(total, 1.0, atol=atol))

    data = env.generate_dataset(n=1000, seed_stream="level1")
    props = np.array([r.propensity for r in data]); rewards = np.array([r.reward for r in data])
    check_unit = bool((props > 0).all() and (props <= 1 + 1e-12).all()
                      and np.isfinite(props).all() and np.isfinite(rewards).all())

    best_v, _, _ = oracle_M(env, ctx)
    rng = np.random.default_rng(0); dominates = True
    for _ in range(200):
        perm = rng.choice(len(ctx.R), size=env.K, replace=False)
        v = expected_reward(env.world, ctx.R[perm], ctx.log_demand, ctx.pref_row,
                            env.e, c, env.gamma0, env.regime)
        dominates &= bool(v <= best_v + 1e-12)

    v1, se1 = env.rollout(UniformPolicy(env.K), ctxs, "level1ro")
    v2, _ = env.rollout(UniformPolicy(env.K), ctxs, "level1ro")
    check_se = bool(se1 <= 0.02 * max(v1, 1e-6))
    check_repro = bool(v1 == v2)

    return Level1Report(checks={
        "propensity_sums_to_one": check_norm,
        "dataset_propensity_in_unit_interval": check_unit,
        "oracle_dominates_sample": dominates,
        "rollout_se_target": check_se,
        "reproducible": check_repro,
    })
```

- [ ] **Step 4: Run → PASS**. **If any check is False:** follow the Plan-validation failure policy (stop, analyze, revise plan with a dated revision-log note, re-run). Do not tune constants to pass. **Step 5: Commit** `feat: Level-1 validation harness (OPE-independent checks)`.

## Task 15: Full suite + milestone tag

- [ ] **Step 1:** Run `pytest` → all green (Tasks 1–14).
- [ ] **Step 2:** Print the Level-1 report:

```bash
python -c "
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.environment import Environment
from slatesim.validation.level1 import run_level1
c=SimConfig(); w=generate_world(c,200,40)
print(run_level1(Environment(w,c,M=6,K=2)).checks)
"
```
Expected: all five `True`.

- [ ] **Step 3:** Tag: `git tag -a sim-core-v1 -m "Structural simulator core (family 1) + logging + Level-1 (OPE-independent) passing"`

---

## Revision log

- 2026-07-26 (pre-execution interface revision): introduced `RequestContext` (single per-request state; one shared demand for logger + reward); `Policy` interface with `sample` + `log_probability`; `LoggingPolicy` as the real stochastic μ (also a valid π=μ target for plan #2); separated context/policy/outcome RNGs + shared eval contexts in rollout; moved `sigma_d`, `complement_fraction` into `SimConfig`; removed the "raise n_mc / relax to 3%" escape hatch in favor of an explicit Plan-validation failure policy; fixed test residuals (`UniformPolicy(K)`, removed `assert ... or True`). Architecture (`arch-frozen-v7`) unchanged.

---

## Self-review

**Spec coverage (this slice):** §4.A pipeline (Tasks 3–9); no `b_j` (asserted); §1.2 conditional-expectation `q(S,x)` (`expected_reward`); price→buy, GMV (`response`); §3/A.4 OPE scope — logger+candidates over `R_t(M)`, propensity `P(M,K)` (Tasks 5,6,10); A.4 exact oracle_M + certificate (Task 13); A.7 Level-1 OPE-independent subset (Task 14). ✓

**Interface readiness for OPE (plan #2):** `LogRecord.ctx` + `Policy.log_probability` give everything IPS/DR need to form `π(S|x)/μ(S|x)`; `LoggingPolicy` is a valid stochastic target for the π=μ null test; `V_rollout` is the comparison ground truth. ✓

**Deferred (not gaps):** families ②③, semi-synthetic, sensitivity grid, Levels 2–5, OPE estimators, real data, layer candidates, experiments, reporting.

**Placeholder scan:** none — every step has runnable code + exact command. **Test residuals fixed:** no `assert ... or True`; `UniformPolicy` always constructed with `K`.

**Type consistency:** `expected_reward(world, slate, log_demand, pref_row, e, config, gamma0, regime)` identical across `response`/`environment`/`oracle`/`level1`; `slate_propensity(slate, ctx, K, epsilon, T)` and `sample_slate(ctx, K, epsilon, T, rng)` consistent between `logging_policy`/`policies`; `Policy.sample(ctx, rng)` / `log_probability(slate, ctx)` uniform across all three policies; `Environment.rollout(policy, contexts, seed_stream)` matches every caller.
