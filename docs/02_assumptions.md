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
| A4 | Halls and connections of the GEM graph | 10 nodes: Grand Hall, Grand Staircase, 4 gallery groups (1-3, 4-6, 7-9, 10-12), 2 Tutankhamun halls, Khufu Ships Museum, Children's Museum (optional) | `configs/graph.yml` | mentor feedback sections 3 and 4, appendix | confirmed |
| A5 | Walking time between connected halls | 21 corridors, 2 to 20 min | `configs/graph.yml` | our estimates from the mentor's ranges (Grand Hall to far end of New Kingdom 10 to 15 min, Khufu longer) | placeholder, ask mentor to check |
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
| A17 | Tutankhamun halls sit after galleries 7-9 on the main corridor | order along the corridor | `configs/graph.yml` | our assumption | ask |
| A18 | Lateral corridors only between halls at most 9 min apart | 12 lateral edges | `configs/graph.yml` | our assumption | ask |
| A19 | Dwell time per node | staircase 5 to 8, New Kingdom mean 45, Tutankhamun about 60 for both halls (lognormal), rest placeholders | `configs/graph.yml` | mentor feedback and placeholders | placeholder |
| A20 | Staircase transit with the elevator (limited mobility) | mean 9, sd 2 min | `configs/graph.yml` | our estimate | ask |
| A21 | Visit time budget | uniform 60 to 180 min, total visit time | `museum_env.py` | mentor range 60 to 180 min, uniform is our choice | placeholder |
| A22 | Operating window and arrival | 9 AM to 6 PM; arrival uniform so the visit fits | `museum_env.py` | mentor: normal hours | placeholder |
| A23 | Tour-group surge | Gaussian bumps at minute 75 and 285, width 30 | `museum_env.py` | mentor windows 9:30-11:00 and 13:00-14:30; shape is ours | placeholder |
| A24 | Crowding and wait | exponential in occupancy; max wait 45 min Tutankhamun, 8 staircase, 15 others; base popularity per hall | `museum_env.py` | mentor: 40-min waits at Tutankhamun peak, non-linear crowding; numbers ours | placeholder |
| A25 | Fatigue and rest | gain 0.004 per walk min (grows with fatigue), 0.001 per dwell min, outdoor x1.5, rest 15-20 min lowers it by 0.35, max 2 rests | `museum_env.py` | mentor: non-linear fatigue, rest 15-20 min; numbers ours | placeholder |
| A26 | Interest | uniform 0.1 to 1.0 per hall; 85 % of visitors rate Tutankhamun 0.8 to 1.0 | `museum_env.py` | mentor: 80 to 90 % prioritise Tutankhamun | placeholder |
| A27 | Limited mobility | 10 % of visitors; walking time x1.3 | `museum_env.py` | our estimate | placeholder |
| A28 | Reward weights | enjoyment 1.0, wait 0.5 * tanh(wait/30), move cost 0.01/min, exit bonus 0.3, early-exit -0.2, cannot-return -0.3, stranded -1.0, illegal -0.1, revisit x0.3 | `museum_env.py` | mentor section 9 (tanh, tau about 30, time awareness, exit timing); weights ours | placeholder |

## Change log

| Date | Change | By |
|---|---|---|
| 2026-12-05 | First version of the list | |
