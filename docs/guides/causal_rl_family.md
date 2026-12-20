# Causal reinforcement learning family

StatsPAI has six small functions for learning and evaluating policies from
logged decisions. They are tabular or linear, they run in seconds, and each
one computes something you could write down in a line or two.

**None of them corrects for an unobserved confounder.** If the logged action
depends on something that also moves the reward and is not in the state
columns, the output is as biased as the log. The papers cited below study
harder versions of these problems. They are related work and their algorithms
are not implemented here.

| Function | What it computes |
|---|---|
| `sp.causal_bandit` | Draws `n_samples` rewards per arm from a function you supply and returns the arm with the largest mean |
| `sp.causal_dqn` | Tabular value iteration on logged transitions, with a discount you can shrink |
| `sp.offline_safe_policy` | In each state, the logged action with the best mean reward among those whose mean cost is within a limit |
| `sp.counterfactual_policy_optimization` | The value of one given policy under a linear reward regression |
| `sp.structural_mdp` | Linear transition and reward equations by least squares, and rollouts from them |
| `sp.causal_rl_benchmark` | Simulated logs with a known optimal policy and its value |

For an effect with a standard error, use another part of the library.
`sp.aipw` and `sp.dml` estimate effects of a one-time treatment, `sp.ope`
evaluates policies with importance weights, and `sp.policy_tree` learns an
assignment rule from doubly robust scores. `sp.sharp_ope_unobserved` gives
bounds on a policy value when something unrecorded may have moved the logged
choices.

Every code block on this page runs in order, from top to bottom.

---

## A confounded log to work with

`sp.causal_rl_benchmark` simulates five designs. Only two of them are
confounded, whatever the names say.

| `name` | Actions | Hidden variable |
|---|---|---|
| `confounded_bandit` | 2 arms | moves the action and the reward |
| `confounded_targeting` | treat or not, three segments | moves the action and the reward |
| `confounded_dosage` | 5 doses at random | moves the reward only |
| `confounded_pricing` | 5 prices at random | moves the reward only |
| `confounded_routing` | 2 actions at random, three states | none |

```python
import numpy as np
import pandas as pd
import statspai as sp

bench = sp.causal_rl_benchmark(
    name="confounded_bandit", n_episodes=4000, confounding_strength=0.8, seed=0
)
log = bench.transitions
print(log.columns.tolist())
print(bench.optimal_policy, bench.optimal_value)
print(log.groupby("action")["reward"].mean())
```

`optimal_policy` lists the best action in each state for a decision maker who
cares about later rewards too, and `optimal_value` is its long-run mean reward
per step. Only `confounded_routing` has states that depend on the action. There
the policy is `[1, 1, 0]`: move towards state 2, then stay. The function only
simulates. It runs no algorithm on the data and reports no
regret, so a comparison of methods is yours to write. The last line shows the
problem. The gap between the two logged means is not the effect of the arm,
because the hidden variable moved both.

---

## `sp.causal_bandit`: compare arms by simulation

You supply `reward_fn(arm, context)`. The function calls it `n_samples` times
for each arm and averages.

```python
rng = np.random.default_rng(0)
effect = {"A": 0.0, "B": 0.3, "C": 0.5}


def reward_fn(arm, context):
    bonus = 0.2 if context["age_group"] == "young" and arm == "B" else 0.0
    return effect[arm] + bonus + rng.normal(0, 1)


r = sp.causal_bandit(
    arms=["A", "B", "C"],
    reward_fn=reward_fn,
    context={"age_group": "old"},
    n_samples=2000,
)
print(r.arm_labels[r.optimal_arm])
print(r.expected_rewards)
```

The answer is causal only if `reward_fn` draws the reward under an
intervention on the arm. Wrapping a confounded log in `reward_fn` reproduces
the confounding. The draws are fixed in advance, so nothing here explores
adaptively. `rng_seed` has no effect (a nonzero value warns). Seed the
generator inside `reward_fn`, as above.

Bareinboim, Forney and Pearl (2015) [@bareinboim2015bandits] study an agent
that learns online under unobserved confounding and conditions on the arm it
was inclined to choose. That is a different problem.

---

## `sp.causal_dqn`: tabular value iteration

There is no neural network. The function builds the table of mean rewards and
transition frequencies by state and action, then iterates the Bellman update
with discount `discount * (1 - gamma_bound)`.

```python
routing = sp.causal_rl_benchmark(name="confounded_routing", n_episodes=3000, seed=1)
trans = routing.transitions
r = sp.causal_dqn(
    trans,
    state="state",
    action="action",
    reward="reward",
    next_state="next_state",
    gamma_bound=0.0,
    discount=0.9,
    n_iter=3000,
)
print(r.q_table.round(2))
print(r.policy)
print(r.final_bellman_error)
```

`gamma_bound` makes the policy more short-sighted. It is not a bound on
confounding, and moving it does not tell you how sensitive the answer is to a
hidden variable. Check `final_bellman_error` for convergence, and use a
smaller table if many state and action pairs are rare. `seed` has no effect
because the update is deterministic.

Li, Zhang and Bareinboim (2025) [@li2025confounding] replace the Bellman
target by a worst-case lower bound and fit it with a deep network. Their
bound charges the worst reward and the worst next state with the probability
that the logged action differed from the evaluated one.

---

## `sp.offline_safe_policy`: best action under a cost limit

```python
rng = np.random.default_rng(2)
n = 3000
s = rng.integers(0, 3, n)
a = rng.integers(0, 3, n)
safe_log = pd.DataFrame(
    {
        "s": s,
        "a": a,
        "r": 0.5 * a + 0.1 * s + rng.normal(0, 0.5, n),
        "c": 0.25 * a + rng.normal(0, 0.1, n),
    }
)
r = sp.offline_safe_policy(
    safe_log, state="s", action="a", reward="r", cost="c", cost_threshold=0.3
)
print(r.policy)
print(r.expected_reward, r.expected_cost, r.feasible)
```

In each state the function keeps the actions whose mean cost is at most
`cost_threshold` and takes the one with the largest mean reward. If no action
qualifies it takes the cheapest. `feasible` refers to the cost averaged over
states, so check the cell means when one state has no action within the limit.
The limit applies to sample means, with no allowance for their noise.

The rule looks one step ahead. `discount`, `n_iter` and `seed` have no effect,
and a `discount` other than the default warns. Chemingui et al. (2025)
[@chemingui2025online] learn a multi-step policy under a limit on the
cumulative cost, which this function does not do.

---

## `sp.counterfactual_policy_optimization`: value of a given policy

Despite the name, nothing is optimised. The function regresses the reward on
the state and the action, keeps each row's residual, and replaces the logged
action by `target_policy(state)`.

```python
rng = np.random.default_rng(3)
state = rng.normal(0, 1, 4000)
action = 0.5 * state + rng.normal(0, 1, 4000)
hist = pd.DataFrame(
    {"s": state, "a": action, "r": 1.0 + 0.4 * state + 2.0 * action + rng.normal(0, 1, 4000)}
)
r = sp.counterfactual_policy_optimization(
    hist, state="s", action="a", reward="r", target_policy=lambda s: 1.0
)
print(r.expected_value_logged, r.expected_value_target, r.improvement)
```

The improvement equals the action coefficient times the mean change in the
action. Here it is close to 2, the true coefficient, because the logged action
depends only on the state. The reading requires a reward that is linear in the
state and the action. There are no importance weights, no doubly robust
correction and no standard error. `noise_sd` has no effect. `sp.ope` has the
importance-weighted and doubly robust evaluators for discrete actions.

---

## `sp.structural_mdp`: linear model and rollouts

The function fits the next state and the reward as linear functions of the
state and the action, by least squares without intercepts. Centre the columns
first if their means are not zero.

```python
rng = np.random.default_rng(4)
rows = []
for patient in range(200):
    h = rng.normal()
    for t in range(10):
        d = rng.normal()
        h_next = 0.8 * h + 0.5 * d + rng.normal(0, 0.3)
        rows.append((patient, t, h, d, h - 0.1 * d + rng.normal(0, 0.1), h_next))
        h = h_next
panel = pd.DataFrame(
    rows, columns=["patient", "t", "health", "dose", "utility", "health_next"]
)

mdp = sp.structural_mdp(
    panel,
    state_cols=["health"],
    action_cols=["dose"],
    reward="utility",
    next_state_cols=["health_next"],
)
print(mdp.A, mdp.B, mdp.reward_coef)
path = mdp.counterfactual_rollout(
    initial_state=np.array([0.0]), policy=lambda s: np.array([1.0]), horizon=5
)
print(path)
```

The rollout follows the fitted mean equations without noise. The coefficients
have a causal reading when the logged action depends on nothing outside the
state columns that also moves the next state or the reward.

---

## Choosing

- You can sample rewards under each arm: `sp.causal_bandit`.
- You have a log with few discrete states and want a multi-step policy:
  `sp.causal_dqn` with `gamma_bound=0`.
- You have a log with a cost column and one decision per row:
  `sp.offline_safe_policy`.
- You want the value of one policy with a continuous action:
  `sp.counterfactual_policy_optimization`.
- You want to simulate paths from a linear model: `sp.structural_mdp`.
- You suspect an unobserved confounder: none of these. With an instrument use
  `sp.iv`, with proxies `sp.proximal`, and otherwise report a sensitivity
  analysis such as `sp.sharp_ope_unobserved` or `sp.sensemakr`.

## Checks worth running

1. Evaluate the logging policy itself. With
   `sp.counterfactual_policy_optimization` the value of the logged actions is
   `expected_value_logged`, which equals the mean logged reward.
2. Run your pipeline on `confounded_bandit` at several values of
   `confounding_strength` and compare the chosen action with
   `optimal_policy`. This shows how fast a method that ignores the hidden
   variable goes wrong.
3. Count the rows behind each state and action pair before you trust a table.

## References

- Bareinboim, Forney and Pearl (2015) [@bareinboim2015bandits]
- Chemingui, Deshwal, Fern, Nguyen-Tang and Doppa (2025) [@chemingui2025online]
- Cunha, Liu, French and Mian (2025), a survey [@cunha2025unifying]
- Li, Zhang and Bareinboim (2025) [@li2025confounding]
