# JUSTIFICATION: which route, and why

All the numbers here were printed by my notebook `lab07_three_routes.ipynb` and are also in `results.json`.

**Default settings** (unless I say otherwise):

- `gamma = 0.95`
- Scoring rule: `score_policy`, the exact expected discounted return from stock 5 in the endless shop
- Seeds: 0 to 9, for both the sweep and Q-learning
- Q-learning: default step rule `alpha = 0.5 / [1 + n/50]`, `epsilon = 0.2` (not changed), 100,000 days
- Sweep: 30 episodes of 100 days per level, so 33,000 days
- **Lecture shop**: `ShopParams` with fee K = 0
- **Fee shop**: the same shop with K = 100 tenge

---

## 1. What was held identical

### What I wrote and what was given

I wrote three functions:

- **`bellman_backup`**: the one-step lookahead of value iteration. I wrote it as `R + gamma * (P @ V)` transposed, and I set illegal orders to minus infinity.
- **`epsilon_greedy`**: with probability epsilon it picks a random legal order, otherwise the best legal order. If there is a tie, it picks one of the best at random.
- **`q_update`**: `Q[s,a] += alpha * [r + gamma * max over legal a2 of Q[s2,a2] - Q[s,a]]`. It always looks ahead from `s2`, because the end of a 100-day episode is truncation and not termination. The shop does not really end.

The shop, the transition table, the drivers, the sweep, the scorer and the comparison were given. I did not change them.

### The checks

In Part 2a, Part 2b and again in Part 5, the notebook printed `check_bellman_backup: all three tests passed` and `check_q_learning: all tests passed`.

- **The first check** compares my backup with:
  - R when V = 0;
  - R + gamma·c when V is a constant c. This shows that the rows of P sum to one and that I sum over the next state;
  - an average over the demand distribution computed from `day_outcome`, for five (stock, order) pairs.
- **The second check** tests:
  - the greedy choice;
  - that epsilon = 1 gives only legal orders and spreads them out;
  - the greedy share at epsilon = 0.2;
  - one update computed by hand, where Q goes from 10 to 18.7 and nothing else changes.

**What the checks do not test:**

- the backup on illegal orders, because the driver ignores them;
- the convergence of the whole value iteration;
- the truncation part of the update, because the driver does the reset;
- whether my random tie-break helps learning or not.

### What was the same for all three routes

In `compare_strategies` (Part 3 and Part 4b), all routes get:

- the same shop object (`SHOP` or `SHOP_K`);
- the same `GAMMA = 0.95`;
- the same scorer, `score_policy`, with start stock 5;
- the same `SEEDS` 0 to 9 for both random routes.

### What was not the same, on purpose

The information and the budget were different:

| Route | Information | Budget |
|---|---|---|
| Value iteration | reads P and R | 0 days |
| Order-up-to sweep | simulation only | 33,000 days |
| Q-learning | simulation only | 100,000 days |

Part 4c removes the budget difference by giving the sweep and Q-learning the same number of days. The only exception is the 1,000-day budget: the sweep needs at least 2,200 days, and the table shows this.

---

## 2. Why each route behaves as it does

### Value iteration

**Principle.** The Bellman optimality equation, plus the fact that the backup `V ← max_a [R + gamma P V]` is a contraction with factor gamma. So it converges to one fixed point, V\*, and the greedy policy for V\* is optimal for this MDP.

**Expected.** The best possible score, the same every time, with no randomness.

**Observed.** This is what happened. It stopped after **386 sweeps**, **25,476 state-action backups** and **0 days**. It scored **8,460.2** on the lecture shop and **7,123.3** on the fee shop, and no other route scored more. Because gamma = 0.95, the error shrinks by only 5 % per sweep, so it needs hundreds of sweeps to reach the tolerance of 0.000001 tenge. This is cheap here only because the table is 11 × 11.

**Where it stops working.**

- When the manager does not have P, or has only a wrong estimate of it. Then VI is optimal for the wrong shop and its regret is not zero.
- When there are too many states to sweep (for example many products), because the table grows very fast.

### Order-up-to sweep

**Principle.** A search by simulation inside a limited class of policies. It can only find the best policy inside the class "order up to S". Inventory theory says this class is optimal when there is no fixed cost per order. When every delivery has a fixed fee, the best rule becomes a reorder-point rule: order up to S only when stock ≤ s.

**Expected.** Regret 0 with no fee, and regret that grows with K when there is a fee.

**Observed.** This is what I got.

- At K = 0 the value-iteration policy is "order up to 4 when stock ≤ 3", which is just "order up to 4". The sweep found level 4 on all ten seeds, so its regret is **0.0**.
- With a fee, the VI policy changes shape to "order up to 5 when stock ≤ 2" at K = 100. In Part 4a the regret of the best order-up-to rule grows with K:

| K (tenge) | 50 | 100 | 200 | 300 | 400 |
|---|---|---|---|---|---|
| Regret of best order-up-to rule | 54.3 | 352.1 | 983.3 | 1,896.2 | 2,864.5 |

The sweep's error is bias from the wrong class, not noise: at 30,000 and 100,000 days its regret is exactly 352.1 on every seed.

**Where it stops working.**

- Whenever the best policy is not an order-up-to rule, for example with fixed costs, lead times or products that spoil.
- When two levels are close and there are few days, because its noisy averages can pick the wrong level. In Part 4c with 2,200 days its mean regret is **370.9** and its worst is **540.3**, both above the 352.1 of the right level.

### Q-learning

**Principle.** Stochastic approximation of the Bellman optimality equation from samples. Each update moves one entry towards a sampled target `r + gamma max Q[s2,·]`. Two conditions are needed for convergence to Q\*:

- every pair is visited again and again, which epsilon-greedy makes sure of;
- the step sizes go down in the right way: the sum of alpha is infinite and the sum of alpha² is finite. `alpha / [1 + n/50]` satisfies this.

Even then, it converges only in the limit, and it is noisy on the way.

**Expected.** Q-learning is not stuck in one class of policies, so it can find the reorder-point shape. But its regret falls slowly and changes from seed to seed.

**Observed.**

- On the fee shop at 100,000 days it beats the sweep: mean regret **111.2** against **352.1**. On its best seed it reaches the optimum (max score 7,123.3). But the spread is big: score sd **90.8**, worst regret **325.3**.
- At 1,000 days its mean regret is **1,056.3**, with sd 474.5.
- On the lecture shop, where the sweep class already contains the optimum, Q-learning is worse than the sweep (**71.8** against **0.0**), even with three times more days.
- Its regret does not always go down with more days: **195.3** at 10,000 and **233.9** at 30,000. This fits a noisy estimate, because the spread between seeds (sd 141.9 and 213.3) is bigger than this difference.

**Where it stops working.**

- When days are expensive, because every sample is a real day of the shop.
- When the step size is too big or constant. The README shows that regret then grows with days.
- When there are too many states for a table.

---

## 3. What was measured

The conditions are listed at the top. All routes are scored with the same exact rule, so the scores have no simulation noise. The only randomness is in which policy a random route returns. Anyone can get the same numbers by running the notebook from top to bottom. Only sec/run depends on the computer.

### Lecture shop, K = 0 (Part 3). Optimum = 8,460.2

| Route | Runs | Mean score | Score sd | Min | Max | Mean regret | Days | Backups |
|---|---|---|---|---|---|---|---|---|
| Order-up-to sweep | 10 | 8,460.2 | 0.0 | 8,460.2 | 8,460.2 | 0.0 | 33,000 | 0 |
| Value iteration | 1 | 8,460.2 | — | 8,460.2 | 8,460.2 | 0.0 | 0 | 25,476 |
| Q-learning | 10 | 8,388.4 | 128.0 | 8,029.1 | 8,460.2 | 71.8 | 100,000 | 100,000 |

### Fee shop, K = 100 (Part 4b). Optimum = 7,123.3

| Route | Runs | Mean score | Score sd | Min | Max | Mean regret | Days | Backups |
|---|---|---|---|---|---|---|---|---|
| Order-up-to sweep | 10 | 6,771.2 | 0.0 | 6,771.2 | 6,771.2 | 352.1 | 33,000 | 0 |
| Value iteration | 1 | 7,123.3 | — | 7,123.3 | 7,123.3 | 0.0 | 0 | 25,146 |
| Q-learning | 10 | 7,012.1 | 90.8 | 6,797.9 | 7,123.3 | 111.2 | 100,000 | 100,000 |

### Same number of days, K = 100, ten seeds (Part 4c). Regret in tenge

| Budget | Q-learning mean | Q-learning sd | Q-learning max | Sweep days used | Sweep mean | Sweep max |
|---|---|---|---|---|---|---|
| 1,000 | 1,056.3 | 474.5 | 1,919.3 | 2,200 | 370.9 | 540.3 |
| 3,000 | 643.1 | 350.3 | 1,234.0 | 2,200 | 370.9 | 540.3 |
| 10,000 | 195.3 | 141.9 | 482.3 | 9,900 | 370.9 | 540.3 |
| 30,000 | 233.9 | 213.3 | 689.7 | 29,700 | 352.1 | 352.1 |
| 100,000 | 111.2 | 90.8 | 325.3 | 99,000 | 352.1 | 352.1 |

The notebook printed that the mean regret of Q-learning is below the sweep's at 10,000, 30,000 and 100,000 days.

### Why I chose K = 100

- In the 4a table it is the smallest fee where the best order-up-to rule loses clearly, by 352.1 tenge. At K = 50 it loses only 54.3, which is smaller than Q-learning's spread between seeds, so the comparison could not tell the routes apart.
- At K = 100 the best policy has already changed shape to "order up to 5 when stock ≤ 2". So this fee tests exactly the principle from section 2.
- It is a normal fee, not an extreme one: half of the 200-tenge margin on one unit. At K = 400 the comparison would be one-sided.

### Why regret and not the score

Regret is the optimum minus the score. That puts every route on one scale, in tenge, where 0 means as good as possible. With a fee, the level of the scores depends on K, and percentages of scores make no sense when scores get close to zero or go below it. Regret can be computed at all only because value iteration gives the exact optimum.

### Why the same seeds

So that the routes get the same random demand. Then a difference between routes does not come from one route getting luckier days, and the spread over seeds shows how much one run can be trusted.

---

## 4. The choice, and what would reverse it

### Recommendation: value iteration

I recommend value iteration for a manager who knows the demand distribution and the costs, or can write them down. The prices, the holding and shortage costs and the delivery fee are on her invoices. The only thing she has to estimate is the daily demand distribution, which is just seven probabilities here, and she can get it from her sales records. Each day of experience costs her one real day of the shop's profit, while running value iteration costs no days at all.

**How it compares with the other routes in my measurements.**

- **Fee shop:** it beats the sweep by 352.1 tenge, and the sweep stays stuck in the wrong class however many days it gets. It beats Q-learning by 111.2 on average and by up to 325.3 on the worst seed. Those two routes used 33,000 and 100,000 days, while value iteration used 0 days and 25,146 backups.
- **Lecture shop:** the sweep ties with it at regret 0.0, but only after 33,000 days. Q-learning is 71.8 behind after 100,000 days.

So value iteration was never less accurate, and it is the only route with no spread. Its cost is the model. If the model is available, I see no reason to spend days on the other routes.

### For a manager without a model, who can only learn from days

- **No delivery fee:** the order-up-to sweep. It had regret 0.0 on all ten seeds, it needs no learning code, and a shop worker can follow the rule.
- **A fee and a realistic budget of 3,000 days or less** (already several years of a real shop): still the sweep. At 2,200 days its mean regret is 370.9 and its worst is 540.3. Q-learning has mean 1,056.3 and worst 1,919.3 at 1,000 days, and mean 643.1 and worst 1,234.0 at 3,000 days.
- **Q-learning** makes sense only when a cheap simulator gives 10,000 days or more and the fee is big enough that the order-up-to class is clearly wrong. At 10,000 days it had 195.3 against the sweep's 370.9, and at 100,000 days 111.2 against 352.1. But a manager who has a good simulator basically has a model, so she could estimate P and use value iteration.

### What would reverse my choice

- **The demand distribution is unknown and cannot be estimated well** (for example a new product, or demand that changes over time). Then a model-free route is better.
- **The state space is too big for a table** (many products, lead times). Then neither tabular VI nor tabular Q-learning works, and approximate methods are needed.
- **The fee is 0 or very small.** Then the sweep is good enough and easier to explain. At K = 50 its regret was only 54.3.
- **There are many simulated days and the fee makes order-up-to clearly wrong.** Then Q-learning beats the sweep, as I measured from 10,000 days on.

---

## 5. What this comparison cannot settle

- **One shop family.** I ran the three routes only at K = 0 and K = 100. The sweep's regret for the other fees comes from the exact 4a table, not from runs. I never changed the capacity, the demand distribution or gamma.
- **Ten seeds.** Some differences are smaller than the spread:
  - Q-learning at 10,000 against 30,000 days (195.3 against 233.9, with sd 141.9 and 213.3) is not a real finding.
  - At 10,000 days Q-learning's mean is lower than the sweep's (195.3 against 370.9). But its sd is 141.9 and its worst seed, 482.3, is above the sweep's mean, so some single runs lose.
  - At 30,000 days its worst seed, 689.7, is far above the sweep's 352.1.
  - So "Q-learning beats the sweep from about 10,000 days" is true only for the mean. It holds for every seed only at 100,000 days, where Q-learning's worst seed (325.3) is below the sweep's 352.1.
- **I did not vary the learner.** I used alpha = 0.5, half-life 50 and epsilon = 0.2 everywhere. A tuned schedule or different starting values could move the point where Q-learning starts to beat the sweep. I also did not let the sweep search reorder-point rules, which would probably remove its bias when there is a fee.
- **The perfect model.** Value iteration got the true P. I did not measure what happens when P is estimated from a limited number of days, and that is the real situation of the manager I recommend it for. I think this is the biggest gap. My claim in section 4 is "VI wins if the model is right", not just "VI wins".

### What I would run next

- Estimate the demand distribution from 100, 365 and 1,000 simulated days, run value iteration on each estimate and score it with the true scorer. That gives a fourth, model-based route with the same days.
- Use 30 or more seeds, with confidence intervals for every budget.
- Run the whole comparison for K = 50, 200 and 300, and for a second demand distribution.
- Run a small sweep over alpha, the half-life and epsilon.

Because of these limits, my claim in section 4 is weaker than it looks. The recommendation for value iteration depends on the model being known. For a manager who only learns from days, my results support the sweep at realistic budgets, and Q-learning only at budgets that no real shop has.

---

## 6. AI-use declaration

- **DECOMPOSITION.md:** I read the README and wrote `DECOMPOSITION.md` completely on my own before opening the notebook.
- **Code implementation:** I used Claude to help write the three functions marked with the pencil (`bellman_backup`, `epsilon_greedy` and `q_update`) and to decide how to break ties. I reviewed and verified every line of the generated code, so that I understand and can explain how it works: which axis of P the sum runs over, why illegal orders get minus infinity, and why the update still looks ahead after a truncated episode.
- **Execution and results:** I ran the entire notebook myself, from top to bottom, in Google Colab. Both the submitted notebook and `results.json` come directly from my own run, and every reported number matches these outputs.
- **JUSTIFICATION.md:** I drafted and wrote `JUSTIFICATION.md` myself from my own printed outputs. I copied every figure by hand from the notebook and checked it against `results.json`.
