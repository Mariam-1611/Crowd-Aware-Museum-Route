# Assumptions list

Real GEM data is not available, so every number in the simulator is an assumption. The rule for the team:

1. A number is not allowed into `configs/*.yml` or the code until it has a row here.
2. Every row says where the number comes from and who confirmed it.
3. When the mentor corrects a number, change the row and the config, and note the date.

**Status:** `confirmed` = given by the mentor or a public source, `placeholder` = temporary value used to make the code run, `ask` = needs the mentor's answer.

| ID | Assumption | Current value | Where it is used | Source or reason | Status |
|---|---|---|---|---|---|
| A1 | Compliance: probability that the visitor follows the recommendation | default `1.0` for RL sanity checks; baseline `0.20` to `0.30` (swept in E5) | `configs/visitors.yml`, `museum_env.py` | mentor feedback (section 12) | confirmed (range) |
| A2 | Routed-count decay half-life (Phase 2) | about 15 min (omitted in single-visitor Phase 1) | Phase 2 state (crowd group) | mentor feedback (section 9.5) | confirmed |
| A3 | Discount factor gamma | `0.96` (range `0.95` to `0.97`) | training (`agents/dqn.py`) | mentor feedback (section 9.7) | confirmed |
| A4 | Halls and connections of the GEM graph | 10 nodes: Grand Hall, Grand Staircase, 4 gallery groups (1-3, 4-6, 7-9 without Tutankhamun, 10-12), 2 Tutankhamun halls, Khufu Ships Museum, Children's Museum (optional) | `configs/graph.yml` | mentor feedback sections 3 and 4, appendix | confirmed |
| A5 | Walking time between connected halls | 21 corridors, 2 to 20 min | `configs/graph.yml` | our estimates from mentor ranges (Grand Hall to far end of New Kingdom 10-15 min, Khufu longer) | placeholder, ask mentor to check |
| A6 | Tutankhamun halls sit after galleries 7-9 on the main corridor | order along the corridor | `configs/graph.yml` | our assumption | ask |
| A7 | Lateral corridors only between halls at most 9 min apart | 12 lateral edges | `configs/graph.yml` | our assumption | ask |
| A8 | Dwell time per node | staircase 5-8 min, New Kingdom mean 45, Tutankhamun ~60 for both halls (lognormal), others placeholders | `configs/graph.yml` | mentor feedback (sections 3, 5, 9.4) and placeholders | placeholder |
| A9 | Staircase transit with the elevator (limited mobility) | normal mean 9, sd 2 min (clipped 5-15) | `configs/graph.yml` | our estimate (mentor section 11) | ask |
| A10 | Visit time budget | uniform `60` to `180` min, total visit time | `configs/visitors.yml` | mentor range 60-180 min; uniform distribution is ours | placeholder |
| A11 | Interest distribution | `[0.1, 1.0]` per visitable hall; 85% rate Tutankhamun `[0.8, 1.0]`; type boosts applied | `configs/visitors.yml`, `generators/visitors.py` | mentor: 80-90% prioritize Tutankhamun; boosts ours | placeholder |
| A12 | Visitor types and mixture shares | `solo` 25%, `couple` 30%, `family` 30%, `elderly` 15%; per-type walk/fatigue/mobility/interest weights | `configs/visitors.yml`, `generators/visitors.py` | mentor section 9.5 (types); shares and multipliers are ours | ask |
| A13 | Limited mobility prevalence and walking speed | `p_default = 0.10` (varies by visitor type, e.g. 0.12 family, 0.30 elderly); walk multiplier `1.30` | `configs/visitors.yml`, `generators/visitors.py` | mentor section 11; numbers ours | placeholder |
| A14 | Scenarios and operating windows | `peak_season` (540 min, 5000/day), `low_season` (540 min, 3500/day, heat x2.2), `ramadan` (420 min, 4000/day), `extended_hours` (720 min, 5500/day) | `configs/crowd.yml`, `generators/crowd.py` | mentor sections 8 & 10 (hours and ~5,000/day Phase 1 baseline); splits ours | placeholder |
| A15 | Timed-entry background batches | hourly pulses across opening window; 85% visit Tutankhamun | `configs/crowd.yml`, `generators/crowd.py` | mentor section 5 (timed entry Dec 2025); batch routing ours | placeholder |
| A16 | Tour-group waves | arrivals in `9:30-11:00` and `13:00-14:30`; group size `15-40`; 3 fixed routes (`45%`, `35%`, `20%`) | `configs/crowd.yml`, `generators/crowd.py` | mentor sections 6 & 13 (windows, size 15-40); route split ours | placeholder |
| A17 | Crowding, capacities, and wait curve | exponential wait in occupancy (`sharpness = 3.0`); `max_wait`: Tutankhamun 45 min, staircase 8 min, others 15 min; node capacities 180-1200 | `configs/crowd.yml`, `museum_env.py` | mentor sections 5 & 9.1 (40-min Tutankhamun peak, non-linear); capacities ours | placeholder |
| A18 | Fatigue and rest dynamics | walk gain `0.004`/min (scales with `1 + 2*fatigue`), dwell gain `0.001`/min, outdoor x1.5 (x2.2 summer); rest 15-20 min drops fatigue by `0.35`, max 2 rests | `configs/visitors.yml`, `museum_env.py` | mentor sections 7 & 9.6 (non-linear fatigue, 15-20 min rest); rates ours | placeholder |
| A19 | Reward weights | `w_enjoyment=1.0`, `w_wait=0.5`, `wait_tau=30.0`, `move_cost_per_min=0.01`, `revisit_factor=0.3`, `exit_bonus=0.3`, `early_exit=-0.2`, `cannot_return=-0.3`, `stranded=-1.0`, `illegal=-0.1` | `configs/reward.yml`, `museum_env.py` | mentor section 9 (`tanh`, `tau~30`, time awareness, exit timing); weights ours | placeholder |
| A20 | Episode end | explicit `exit` through the Grand Hall (`terminated`) or time budget used up (`truncated`) | `museum_env.py` | design decision | confirmed |

## Change log

| Date | Change | By |
|---|---|---|
| 2026-12-05 | First version of the list | |
| 2026-12-05 | Deduplicated skeleton rows, added visitor types, tour groups, scenarios, and YAML config mapping | |
