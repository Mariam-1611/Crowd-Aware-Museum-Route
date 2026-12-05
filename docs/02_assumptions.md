# Assumptions list

Real GEM data is not available, so every number in the simulator is an assumption. The rule for the team:

1. A number is not allowed into `configs/*.yml` or the code until it has a row here.
2. Every row says where the number comes from and who confirmed it.
3. When the mentor corrects a number, change the row and the config, and note the date.

**Status:** `confirmed` = given by the mentor or a public source, `placeholder` = temporary value used to make the code run, `ask` = needs the mentor's answer.

| ID | Assumption | Current value | Where it is used | Source or reason | Status |
|---|---|---|---|---|---|
| A1 | Compliance: probability that the visitor follows the recommendation | 0.20 to 0.30, swept in experiments | `configs/visitors.yml` | mentor feedback | confirmed (range) |
| A2 | Routed-count decay half-life | about 15 min | state (crowd group) | mentor feedback | confirmed |
| A3 | Discount factor gamma | 0.96 (range 0.95 to 0.97) | training | mentor feedback | confirmed |
| A4 | Halls and connections of the GEM graph | to fill from the mentor's public-numbers appendix | `configs/graph.yml` | public GEM numbers appendix | ask |
| A5 | Walking time between connected halls | to fill | `configs/graph.yml` | public numbers or estimate from distances | ask |
| A6 | Mobility effect on walking time | to fill (for example a multiplier) | `configs/visitors.yml` | estimate | ask |
| A7 | Time budget of one visit | 180 min in the skeleton | `museum_env.py` | placeholder | placeholder |
| A8 | Dwell time per hall | lognormal, median about 10 min, sigma 0.4 in the skeleton | `museum_env.py` | placeholder, to be set per hall | placeholder |
| A9 | Interest vector (8 to 12 values) | random from a Dirichlet distribution in the skeleton | `configs/visitors.yml` | placeholder, to be based on the questionnaire | placeholder |
| A10 | Visitor types and their share | to fill | `configs/visitors.yml` | estimate | ask |
| A11 | Crowd level by time of day | peak around midday in the skeleton | `configs/crowd.yml` | placeholder | placeholder |
| A12 | Scenarios: peak season, low season, Ramadan, extended hours | to fill | `configs/crowd.yml` | mentor feedback (scenarios), numbers to fill | ask |
| A13 | Tour groups and timed-entry batches | to fill | `configs/crowd.yml` | mentor feedback, numbers to fill | ask |
| A14 | Fatigue dynamics (gain per minute walked, recovery when resting) | to fill | `museum_env.py` | estimate | ask |
| A15 | Reward weights w1, w2, w3 and tau | skeleton uses a crowd penalty of 0.3 * tanh(2 * crowd) | `configs/reward.yml` | placeholder, several versions will be tested | placeholder |
| A16 | Episode end | exit through the Grand Hall or time budget used up | `museum_env.py` | design decision | confirmed |

## Change log

| Date | Change | By |
|---|---|---|
| 2026-12-05 | First version of the list | |
