# DECOMPOSITION: the task in named parts, before any code

The task is to get an ordering policy for the shop in three ways: an order up to sweep, value iteration and Q learning. Then I have to score all three with one rule, change one condition of the shop, which is a delivery fee, and recommend one route in writing.

I wrote this from the README only, before I opened the notebook. The names in code style are the names I expect to use. If the harness uses other names, the roles stay the same.

## 1. The subproblems

I split the task into nine subproblems.

S1 Shop specification. It fixes one shop: stock limits, demand distribution, prices and costs, the delivery fee K, the discount gamma = 0.95 and the start stock of 5. Everything else reads the shop only through this object.

S2 Model extraction. It turns the shop into the transition table P and the expected reward table R. Only value iteration S4 and the scorer S6 are allowed to read these.

S3 Route A, order up to sweep. For every level S it builds the policy "order max of S minus s and 0" and keeps the level with the highest estimated value. It uses only simulated days.

S4 Route B, value iteration. It repeats the Bellman optimality backup Q[s,a] = R[s,a] + gamma times the sum over s2 of P[s,a,s2] V[s2], then V = max over a of Q, until the biggest change in V is below a tolerance. It returns the greedy policy. It uses the model and no days.

S5 Route C, Q learning. It runs simulated days. Each day it picks an action epsilon greedy from a table Q, sees one reward and one next stock and does the sampled update Q[s,a] += alpha times [r + gamma max Q[s2,·] minus Q[s,a]]. It returns the greedy policy. It uses days only and no model.

S6 Scoring rule. It takes any policy and returns its exact expected discounted return from stock 5 in the endless shop, by solving V = R_pi + gamma P_pi V. It is one function and it is applied the same way to every route.

S7 Experiment protocol. It runs S3, S4 and S5 on the same shop and the same ten seeds and collects the score, the regret, which is the VI optimum minus the score, the cost in env steps, backups and seconds, and the mean, sd, min and max over seeds. There are three experiments. E1 is the lecture shop with fee 0. E2 is the same shop with my fee K above 0. E3 gives Q learning and the sweep the same number of days, from 1,000 to 100,000.

S8 Reporting. It writes results.json and the tables I quote in JUSTIFICATION.md.

S9 Decision. From the numbers of S7 and the principle behind each route it recommends a route for a certain kind of manager, says what would reverse it and what the limits are. This one is text, not code.

How I checked that the set is complete. I took every part of the task sentence and found its owner. "Get a policy in three ways" is S3, S4 and S5, with S1 and S2 as what they need. "Score with one rule" is S6. "Change one condition" is S1 run again with K, through S7 as E2. "The same number of days" is S7 as E3. "Recommend in writing" is S9. The files to hand in are S8. I did not find a part of the task with no owner.

How I checked that nothing appears twice. The three routes only produce policies and only S6 judges them. This is the boundary I care about most. If a route scored itself, for example the sweep with its own simulated average or Q learning with its own max Q, the three numbers would come from three different rules and I could not compare them. So the sweep may use its noisy estimate to pick S, but the number I report for its pick comes from S6.

Could the set be smaller? S1 and S2 could be one part, because the model comes from the shop. I kept them apart because S2 is exactly the information that Q learning is not allowed to see, and a separate part makes that rule visible. S7 and S8 could also be merged. I kept them apart so that running an experiment again does not mean touching the file format. S3, S4 and S5 have to stay separate because they are the three things being compared.

## 2. Inputs, outputs and data flow

S1. Input: constants max_stock as int, the demand pmf as an array over 0 to d_max, price, unit cost, holding cost, lost sale penalty, the fee K as a float of at least 0, gamma as a float in [0, 1] without 1, and the start stock 5. Output: a shop object with step that takes s, a and rng and returns a reward r as float and a next stock s2 as int, and the legal actions for stock s, which are 0 to max_stock minus s.

S2. Input: the shop. Output: P as a float array with shape [nS, nA, nS] where each row sums to 1 over the next state, R as a float array with shape [nS, nA], and a mask of illegal pairs.

S3. Input: the shop, the candidate levels 0 to max_stock, the days per level and a seed. Output: the best level as int, the policy pi_A as an int array with shape [nS], and the env steps used.

S4. Input: P, R, gamma, the tolerance and the max number of sweeps. Output: V star with shape [nS], Q star with shape [nS, nA], the policy pi_B with shape [nS], the number of sweeps and backups, and a converged flag.

S5. Input: the shop, gamma, epsilon, the alpha schedule, the number of days and a seed. Output: Q with shape [nS, nA], the policy pi_C which is the argmax of Q over legal actions with shape [nS], and the env steps and backups used.

S6. Input: any policy pi as an int array with shape [nS], P, R, gamma and the start stock. Output: the score in tenge as a float.

S7. Input: the shops with K = 0 and K = my choice, ten seeds and a list of day budgets. Output: for every route and seed the score, regret and cost, plus mean, sd, min and max.

S8. Input: the tables from S7. Output: results.json and the printed tables.

S9. Input: the tables from S7 and the principles. Output: JUSTIFICATION.md.

The data flow, in order:

1. S1 builds the shop with fee K.
2. S2 turns the shop into P and R.
3. S4 takes P, R and gamma and gives pi_B and V star. The score of pi_B from S6 is the optimum, and the optimum defines the regret.
4. For each seed S3 takes the shop and the seed and gives pi_A, and S5 takes the shop and the seed and gives pi_C. These two never get P or R.
5. S6 scores pi_A, pi_B and pi_C with the same P, R, gamma and start stock 5.
6. S7 computes regret as the optimum minus the score and averages over seeds. It repeats steps 1 to 6 for K = 0 and for my K, and repeats steps 4 to 6 for every equal day budget in E3.
7. S8 writes the results and S9 reads them.

Can each part be built alone? I think yes, from the lists above, because each part only takes objects and arrays whose shape and meaning are written down. What each part does when something is wrong:

1. S2: if a row of P does not sum to 1 within a rounding error of 0.000000001, stop with an error, because scoring on a broken model means nothing.
2. S4: if the values still move more than the tolerance after the sweep limit, report converged = False and do not use its value as the optimum. With gamma below 1 the backup is a contraction, so this should not happen.
3. S5: if a state was never visited, its Q row still has the starting values and argmax would pick action 0 for no reason. It must still return a legal action by masking the illegal ones, and it should report how many pairs were never visited.
4. S6: if a policy wants an illegal action, so the shelf would overflow, reject it with an error and do not score it. A route that gives illegal actions has a bug.
5. S7: if any route scores above the VI optimum by more than rounding, flag it. Either VI did not converge or the scorer is inconsistent.

## 3. Constraints, assumptions and the reason for the split

Constraints:

1. The same for all routes: the shop with its K, gamma = 0.95, the scoring rule S6 with start stock 5, and the ten seeds. This bears on S3 to S7.
2. What each route may use: S3 and S5 may only call shop.step, so they only get samples. S4 may use P and R but no samples. This difference is the point of the comparison, so I do not try to remove it, I report it.
3. Cost: env steps, backups and seconds are counted per route. A VI backup is an expected update over the whole table and a Q learning backup is one sampled update, so the two backup counts are not the same unit. This bears on S7.
4. Legality: every policy can only order what fits on the shelf. This bears on S3 to S6.
5. Compute: numpy only, about half a minute in total.

Assumptions and where each one matters:

A1. The shop is a finite MDP with stationary demand, and the stock on the shelf is the whole state, so it is Markov. This matters for S2, S4 and S6.

A2. The simulator used by S3 and S5 and the tables used by S2 and S4 describe the same shop. This matters for S6 and S7, because otherwise the regret would mix model error with route error.

A3. gamma = 0.95 and an endless shop match what the manager cares about. This matters for S6.

A4. Ten seeds are enough to see if a gap between two routes is bigger than the spread between runs. This matters for S7.

A5. The default alpha and epsilon of Q learning are reasonable. I do not tune them, so the Q learning results are for those settings only. This matters for S5.

A6. With K above 0 the best policy may stop being an order up to rule, because a reorder point rule "order up to S only when stock is at most s" could beat it. Then the sweep's policy class may not contain the optimum. This matters for S3 and E2.

Why this split. I cut the task by what each part needs to know: the model for S2 and S4, samples for S3 and S5, or nothing but judging for S6. This fits the question of the lab, which route to use given what the manager has, and it keeps the one shared rule S6 outside of all the routes, which is what makes the comparison fair.

The alternative I considered and rejected was to split by experiment: one block for E1, the lecture shop, one for E2, the shop with a fee, and one for E3, equal budgets, each with its own copy of the three routes and its own scoring. It reads nicely as a lab report, but I rejected it for three reasons. First, the routes and the scorer would be copied three times, and a fix in one copy could be missed in the others. Second, nothing would force the three experiments to use the same scoring rule and seeds. Third, changing one condition should mean changing one input to S1, not editing a whole block. In my split an experiment is just a different input to S1 and S7.

The assumption that would hurt most if it were wrong is A2, that the simulator and the table are the same shop. In this lab both are synthetic and come from the same rules, so it holds. For a real manager it would not hold: the table would only be an estimate of demand, and the exact optimum of value iteration would be optimal only for the estimated shop. Then VI would not have zero regret any more, and the ranking between the model route and the experience routes could change.
