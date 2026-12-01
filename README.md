# Reinforcement Learning for MiniGrid LavaCrossing

Tabular **Q-learning** and **SARSA** on `MiniGrid-LavaCrossingS9N1-v0`, compared against a
random agent, breadth-first search and value iteration.

CMP4501 Introduction to Artificial Intelligence and Expert Systems · Bahçeşehir University ·
Fall 2026 · Group 6 — Ada Ela Doğrusöz, Yaz Çakır, Hurşit Melek

**Headline result.** After 1,000 training episodes both methods reach the optimal policy on
all five layouts and all five seeds, so the usual end-of-training comparison cannot separate
them at all. Comparing the two run by run on the same layout and seed does separate them:
SARSA converges earlier in 18 of 24 non-tied runs and dies less often during training in 20
of 24. The advantage belongs to the exploration phase and disappears by the full budget.

Project website: https://hursitmelek.github.io/minigrid-lavacrossing-rl/

---

## 1. Environment and problem

![The five layouts](results/env_S9N1_layouts.png)

A 9×9 room is split by a single stream of lava with exactly one safe opening. The agent
starts on one side, the goal is on the other, and the position and orientation of the
barrier and its opening change with the layout seed. We use seeds 0–4, shown above: the red
triangle is the agent, green is the goal, orange is lava.

**What the agent observes.** Not pixels. Our `LavaEnv` wrapper gives the agent its own grid
position and the direction it faces,

$$
s_t = (x_t,\, y_t,\, d_t), \qquad x_t, y_t \in \{0,\dots,8\}, \quad d_t \in \{0,1,2,3\}
$$

where $d$ is east, south, west or north. That is $9 \times 9 \times 4 = 324$ states, and a
$Q$-table of shape $9 \times 9 \times 4 \times 3$ — 972 state–action values.

**What the agent can do.** Three actions: turn left, turn right, move forward. MiniGrid
offers seven, but pickup, drop, toggle and done have no effect here, so we drop them. The
effect of including them anyway is measured in section 5.

**The goal, and how an episode ends.** Reach the green cell. A wall blocks a forward move;
stepping into lava or onto the goal ends the episode; MiniGrid truncates after
$4 \cdot \text{size}^2 = 324$ steps. The environment reward is

$$
R_{t+1} =
\begin{cases}
1 - 0.9\,n/324, & \text{goal reached after } n \text{ actions} \\
0, & \text{lava or truncation}
\end{cases}
$$

**Why this is not trivial.** Almost every transition gives zero reward, so the single
positive terminal reward has to be credited back to the actions that earned it. Exploration
is genuinely costly rather than merely slow: one exploratory forward move next to the
barrier ends the episode immediately. And a slower route is worth less, because the reward
decays with the step count.

| Component | Value |
|---|---|
| States $\mathcal{S}$ | $9 \times 9 \times 4 = 324$ position–direction indices |
| Actions $\mathcal{A}$ | turn left, turn right, move forward |
| Transitions $P$ | deterministic per layout; walls block; lava and goal terminate |
| Reward $R$ | $0$ on ordinary and lava transitions; $1 - 0.9n/324$ at the goal |
| Discount $\gamma$ | $0.99$ |
| Episode end | goal, lava, or truncation after 324 steps |
| Observability | fully observed position and orientation; no opponent |

One simplification worth stating: because the goal reward depends on the step count, the
process is not strictly Markov in $(x, y, d)$ alone. It costs nothing here, since the
optimal policy is the shortest path either way, but it is why our value-iteration baseline
uses a stationary surrogate reward (section 5).

---

## 2. Method

Both agents keep one table $Q(s,a)$ and update it after every step, using the same state,
actions, learning rate $\alpha = 0.3$ and discount $\gamma = 0.99$. **They differ in exactly
one place: what the target bootstraps from.** Below, $\tilde{r}$ is the training reward of
section 3. *Terminal* means the goal or the lava; a time-limit truncation is not terminal
and still bootstraps, because the episode was cut short rather than finished.

### Q-learning — off-policy

The target uses the best value the next state is believed to have, whatever the agent
actually does next:

$$
Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ \tilde{r}_{t+1} + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \right]
$$

The maximum propagates the value of the best estimated continuation back through the grid,
which is why Q-learning finds the shortest route even while its behaviour policy keeps
exploring.

### SARSA — on-policy

The target uses the action $a_{t+1}$ that the $\varepsilon$-greedy policy actually sampled,
and that same action is then executed:

$$
Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ \tilde{r}_{t+1} + \gamma\, Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t) \right]
$$

**This difference is the whole story of the project.** Next to the lava, the sampled action
is sometimes the forward step that kills the agent, so SARSA's values carry the cost of its
own exploration while Q-learning's do not. Section 6 measures that.

In both cases the terminal update drops the bootstrap term entirely, so the target is just
$\tilde{r}_{t+1}$.

---

## 3. Reward and penalty design

**Evaluation always uses the environment's own reward**, so every number we report is
comparable with any other work on this environment. Training uses a modified reward:

$$
\tilde{r}_{t+1} = r_{t+1} - \eta\,\mathbb{I}_{\text{lava}} + F_t, \qquad \eta = 1.0
$$

$$
F_t = \gamma\,\Phi(s_{t+1}) - \Phi(s_t), \qquad \Phi(x,y) = -\lambda\left(|x - x_g| + |y - y_g|\right), \qquad \lambda = 0.01
$$

Two things were added, for two different reasons.

**The lava penalty $\eta$.** In the original reward, dying in lava and running out of time
are both worth exactly 0. That is wrong for learning: one is a mistake the agent should
avoid, the other is just a slow episode. Subtracting 1.0 on a lava ending makes the terminal
target negative and separates the two outcomes. Section 5 shows this matters for SARSA only,
which is consistent with the mechanism in section 2.

**Potential-based shaping $\Phi$.** Before the agent has ever reached the goal, every
transition looks identical, so there is nothing to learn from. The negated Manhattan
distance to the goal gives a dense signal in the meantime. We use the potential-based form
of Ng et al. (1999) with the potential of the terminal state set to zero, which is the
condition under which shaping provably leaves the optimal policy unchanged. So neither term
can change *what* the optimal policy is — only how fast it is found.

---

## 4. Exploration

Both methods act $\varepsilon$-greedily: a uniformly random action with probability
$\varepsilon$, otherwise a maximiser of $Q(s,\cdot)$ with ties broken uniformly at random.
After each episode $\varepsilon$ decays geometrically to a floor:

$$
\varepsilon_k = \max\left(\varepsilon_{\min},\; \varepsilon_0\, d^{\,k}\right), \qquad \varepsilon_0 = 1.0, \quad \varepsilon_{\min} = 0.05, \quad d = 0.9
$$

**How it changes during training.** The floor is reached after
$\lceil \ln(0.05)/\ln(0.9) \rceil = 29$ episodes, so exploration collapses quickly and the
remaining ~970 episodes run at 5% random actions. That 5% never switches off, which is why
the learning curves still wobble slightly after convergence.

There is a **second, non-random source of exploration**: every $Q$-value starts at
$Q_0 = 0.5$. The best achievable return here is about 0.96, so an untried action always
looks better than a tried-and-disappointing one, and the agent sweeps through untried
actions systematically rather than by luck. Section 5 shows this is one of the two design
choices the whole result depends on.

---

## 5. Experiments and comparisons

**Protocol.** Each method was trained for 1,000 episodes on each layout seed 0–4 with agent
seeds 0–4, giving 25 runs per method, and each learned policy was then evaluated greedily
for 100 episodes on its training layout. Everything is seeded: the layout seed fixes the
map, the agent seed fixes exploration and tie-breaking.

**What we compared it against.**

- **Random agent** — what the task gives away for free.
- **BFS** — searches the known transition graph, never expanding a lava state, and returns
  the shortest action sequence: 13–15 steps depending on the layout.
- **Value iteration** — Bellman backups on the same known model, $\gamma = 0.99$,
  $\theta = 10^{-10}$. Because the real reward depends on the step count and is not
  stationary, it runs on the surrogate $+1$ at the goal and $0$ otherwise, whose optimal
  policy under $\gamma < 1$ is the shortest path.

The two planners are **references, not competitors**: they are handed the model the learners
have to discover.

### Learning curves

![Learning curves on layout 2](results/main_fixed_curves_layout2.png)

100-episode moving average of the training return over the five agent seeds, with a band of
±1 standard deviation. The curves for all five layouts are in
[`results/`](results/) as `main_fixed_curves_layout0..4.png`.

### Design choices, one factor at a time

Eight experiments, each changing one setting and leaving everything else fixed, with the
same five layouts, five seeds and 1,000-episode budget — 600 training runs in total.
Success is pooled over the 25 runs per method and setting.

| Factor | Value | Q-learning success | SARSA success |
|---|---|---|---|
| *Default* | see section 2–4 | **100%** | **100%** |
| State representation | 4 egocentric codes | 80% | 84% |
| Action set | all 7 MiniGrid actions | 96% | 88% |
| Learning rate $\alpha$ | 0.05 | 100% | 100% |
| | 1.0 | 88% | **16%** |
| Exploration decay $d$ | 0.8 | 100% | 96% |
| | 0.99 | 100% | 96% |
| Discount $\gamma$ | 0.9 | 100% | 100% |
| Shaping $\lambda$ | 0 (none) | 100% | 100% |
| Lava penalty $\eta$ | 0 | 100% | 92% |
| | 2.0 | 100% | 100% |
| Initial $Q_0$ | 0 | **60%** | **76%** |
| | 1.0 | 100% | 100% |

**Two factors cost real success, and both concern what the agent can tell apart.**

![State representation ablation](results/design_state_repr_layout2.png)

Replacing the exact $(x,y,d)$ state with four egocentric codes — the cell ahead, the cell
two ahead, and the cells left and right — drops success to 80%/84% and roughly doubles the
convergence episode. The cause is **perceptual aliasing**: the same four codes occur at
positions that need different actions, so one table row has to average incompatible
requirements.

![Initial Q-value ablation](results/design_optimistic_q_layout2.png)

Initialisation is **non-monotonic**, which makes it the clearest case of a design choice
with a genuine optimum rather than a direction. $Q_0 = 0$ drops success to 60%/76%, because
an action whose first sample happened to be poor can be abandoned before it is properly
tried. $Q_0 = 1.0$ restores full success but delays convergence to 617/509 episodes, because
untried actions stay tied at the top and must all be revisited. The intermediate
$Q_0 = 0.5$ is best.

**The remaining factors changed speed, not success.** $\alpha = 0.05$ stayed reliable but
needed more visits; $d = 0.99$ keeps $\varepsilon$ above its floor for ~299 episodes instead
of 29 and roughly doubled convergence; $\gamma = 0.9$ slowed convergence because a reward
$k$ steps away is discounted by $\gamma^k$ and $k$ is 13–15 here; removing shaping cost
about 55 episodes.

**Two results point specifically at SARSA's target**, and both support the mechanism in
section 2. At $\alpha = 1$ every update discards the previous estimate and copies a single
sample — this cost Q-learning 12 points but sent SARSA to 16%, because SARSA's target
contains the sampled exploratory action and so writes a noisy value in full. Removing the
lava penalty likewise left Q-learning at 100% but dropped SARSA to 92%. Only SARSA's target
carries the trajectories that end in lava, so only SARSA needs that target to be negative.

---

## 6. Results

Mean ± standard deviation across 25 run-level summaries for the learners and the random
agent, and across five layouts for the planners. Each policy was evaluated over 100 greedy
episodes.

| Method | Avg. return | Success | Avg. steps | Converged at | Lava while training |
|---|---|---|---|---|---|
| Random agent | 0.0138 ± 0.0124 | 2.1% | 63.2 ± 35.1 | — | — |
| BFS | 0.9617 ± 0.0023 | 100% | 13.8 ± 0.8 | — | — |
| Value iteration | 0.9617 ± 0.0023 | 100% | 13.8 ± 0.8 | — | — |
| **Q-learning** | 0.9617 ± 0.0021 | **100%** | 13.8 ± 0.8 | 128.2 ± 39.5 | 2.32% |
| **SARSA** | 0.9617 ± 0.0021 | **100%** | 13.8 ± 0.8 | 124.6 ± 38.3 | 1.78% |

Both learners match BFS and value iteration exactly. At evaluation neither ever ends an
episode in lava.

> **What those ± values are, and are not.** They are *not* run-to-run variability. Within a
> single layout the standard deviation across the five agent seeds is **exactly zero** for
> both learners: all five runs converge to the same optimal policy, and since each layout is
> deterministic and evaluation is greedy, all 100 evaluation episodes of a run are
> identical. The ±0.0021 and ±0.8 come entirely from the layouts having different shortest
> paths — 13, 14 or 15 steps, so optimal returns of 0.964, 0.961 and 0.958. Only the two
> training-side columns carry genuine run-to-run variation.

### Separating the two methods

That is why the end-of-training comparison is a dead end, and why we compare **run by run**
instead. Both methods were trained on exactly the same 25 (layout, seed) combinations, so
each Q-learning run has a partner: the SARSA run sharing its layout and seed. Comparing
partners removes the between-layout spread that dominates the table above. We use a
two-sided exact **sign test**, which assumes nothing about the distribution and only counts
how often one method beats its partner; tied pairs are excluded.

| Quantity | Q-learning | SARSA | SARSA better in | $p$ |
|---|---|---|---|---|
| Episodes to converge | 128.2 | 124.6 | 18 of 24 | **0.023** |
| Training lava rate | 2.32% | 1.78% | 20 of 24 | **0.0015** |
| Mean return, first 50 episodes | 0.6374 | 0.6769 | 17 of 25 | 0.108 |
| Mean return, first 100 episodes | 0.7849 | 0.8098 | 19 of 25 | **0.015** |
| Mean return, first 150 episodes | 0.8356 | 0.8527 | 18 of 25 | **0.043** |
| Mean return, all 1,000 episodes | 0.9340 | 0.9375 | 17 of 25 | 0.108 |

SARSA converges earlier with a median advantage of 4 episodes, and the direction is
consistent across layouts: it was earlier on all five seeds of layouts 0, 2 and 3. The two
exceptions are explainable — layout 1 is the easiest, with Q-learning converging between
episodes 103 and 105 against a metric floor of 99, so the metric is saturated there and the
remaining 1–3 episode differences are noise; layout 4 is by far the most variable, with
Q-learning convergence ranging from 108 to 280 episodes, and is where most of the ±39
pooled standard deviation comes from.

**The advantage belongs to the early learning phase.** At a 100-episode budget SARSA's mean
training return is higher in 19 of 25 pairs; at 150 episodes, 18 of 25. Over the full budget
it disappears, which is exactly what the identical final policies imply: once both have
found the optimal route, further episodes only dilute an early difference.

This is what SARSA's on-policy target predicts. It evaluates the action its exploratory
policy actually samples, so the risk of stepping into lava enters the update — an advantage
while exploration is still costly, and worth nothing once it is over.

> **One caveat on the convergence metric.** It is the first episode at which the 100-episode
> moving average of the training return reaches 95% of that layout's BFS return. The moving
> average needs a full window before it is defined, so the smallest value it can take is 99.
> Read the numbers as offsets from that floor, not as elapsed learning time.

---

## 7. Videos

Layout 2, agent seed 0, SARSA, at three points in training. The caption burned into each
clip shows the episode number, the current $\varepsilon$ and how the episode ended.

**Early — training episodes 10–12.** Exploration is still near 39%, the agent mostly
wanders, and the lava ends episodes quickly.

> ⬇️ *Drag `docs/videos/mainexperiment_training/L2_main_sarsa_training_seed0_budget1000_train_ep10_to12.mp4` *

**Middle — training episodes 50–52.** $\varepsilon$ has reached its 0.05 floor and a route
is forming, but detours remain.

> ⬇️ *Drag `docs/videos/mainexperiment_training/L2_main_sarsa_training_seed0_budget1000_train_ep50_to52.mp4` *

**Final — greedy, after all 1,000 episodes.** 14 steps, the same length BFS finds with full
knowledge of the map.

> ⬇️ *Drag `docs/videos/mainexperiment_aftertraining/L2_main_sarsa_greedy_seed0_budget1000_greedy_episodes1.mp4` *

**For contrast — the random agent**, three episodes on the same layout. It reaches the goal
in 2.1% of episodes and ends 96.6% of them in the lava.

> ⬇️ *Drag `docs/videos/randomagent_failure/L2_main_random_greedy_seed0_no_training_greedy_episodes3.mp4` *

All 21 clips — both methods, all five layouts, and the failure cases caused by
$\alpha = 1$ and $Q_0 = 0$ — are in [`docs/videos/`](docs/videos/) and play on the
[project website](https://hursitmelek.github.io/minigrid-lavacrossing-rl/).

---

## 8. How to run

Python 3.9. The reported results were produced with Python 3.9.13 and the versions pinned in
`requirements.txt`.

### Install

macOS and Linux:

```bash
git clone https://github.com/hursitmelek/minigrid-lavacrossing-rl.git
cd minigrid-lavacrossing-rl
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Windows:

```bat
git clone https://github.com/hursitmelek/minigrid-lavacrossing-rl.git
cd minigrid-lavacrossing-rl
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Run every command below from the repository root. The result files are already committed, so
the experiment scripts refuse to overwrite them unless you pass `--overwrite`.

### Train and evaluate

```bash
# Main experiment: 50 training runs (5 layouts x 5 seeds x 2 methods), 1,000 episodes each,
# then 100 greedy evaluation episodes per run. BFS, value iteration and the random agent are
# evaluated in the same pass. Writes results/main_fixed_{curves,final}.csv and _config.json.
python -m experiments.main_fixed --overwrite

# Tables and learning curves from those CSVs.
python analyze_main.py
```

### Reproduce the ablations

```bash
# One design at a time; 600 training runs in total across all eight.
python -m experiments.design_choices --design eps_decay --overwrite
python analyze_design.py --design eps_decay
```

Repeat for each of `eps_decay`, `lava_penalty`, `alpha`, `gamma`, `shaping`, `optimistic_q`,
`actions`, `state_repr`, or run them all at once on macOS/Linux:

```bash
for d in eps_decay lava_penalty alpha gamma shaping optimistic_q actions state_repr; do
  python -m experiments.design_choices --design $d --overwrite
  python analyze_design.py --design $d
done
```

`python -m experiments.design_choices --list` prints every design with the parameter it
changes and the values it tests. `analyze_design.py` takes the default row from the main
experiment, so step one has to run first with the same seeds and budget.

### Figures and videos

```bash
python render_env.py                      # the layout figures above
python record_videos.py --help            # every option
python record_videos.py --model sarsa --mode training --layout 2 \
  --from-episode 10 --episodes 3 --out-dir docs/videos/mainexperiment_training
```

One run of `record_videos.py` always writes exactly one file, and the file name records the
layout, design, model, seed, training budget and episodes recorded.

### Runtime

One training run of 1,000 episodes plus its greedy evaluation takes a few seconds. The main
experiment (50 runs) took about ten minutes on an Intel Core i7 laptop. The eight ablations
are 600 runs, so budget a few hours for a full reproduction.

---

## Repository layout

```
src/config.py        every default hyperparameter and experiment setting
src/envs.py          LavaCrossing wrapper exposing a tabular state
src/agents/          Q-learning and SARSA, random agent, fixed-policy agent
src/planners/        BFS shortest path and value iteration
src/train.py         the training loop
src/evaluate.py      greedy evaluation on the original env reward
src/metrics.py       convergence and lava-rate metrics
src/plots.py         learning curves and the evaluation table
experiments/         the main experiment and the one-factor ablations
analyze_main.py      tables and figures for the main experiment
analyze_design.py    tables and figures for one ablation
render_env.py        layout figures
record_videos.py     the clips above
results/             saved CSVs and figures
report/              a LaTeX write-up of the same work, kept for reference
docs/                the project website, served by GitHub Pages
```

## Notes on reproducibility

Everything is seeded. Layout seeds 0–4 fix the five maps, agent seeds 0–4 fix exploration and
tie-breaking, and every transition is deterministic, so a run has no remaining source of
randomness. On the pinned versions this holds across operating systems: the committed results
were produced on Windows, and regenerating them on Linux gives CSVs with identical contents
and figures that are identical pixel for pixel. Two cosmetic differences remain and neither
touches the numbers — CSVs written on Windows use CRLF line endings, and PNG bytes can differ
because the zlib build differs while the decoded image is the same.

Every default lives in `src/config.py`. The ablations compare each tested value against those
defaults, so changing a number there moves the main experiment and all eight ablations
together, as it should.

## References

1. Chevalier-Boisvert et al. *Minigrid & Miniworld: Modular & Customizable Reinforcement
   Learning Environments for Goal-Oriented Tasks.* NeurIPS 2023, Datasets and Benchmarks Track.
2. Towers et al. *Gymnasium: A Standard Interface for Reinforcement Learning Environments.*
   arXiv:2407.17032, 2024.
3. Watkins and Dayan. *Q-learning.* Machine Learning 8(3–4):279–292, 1992.
4. Rummery and Niranjan. *On-line Q-learning Using Connectionist Systems.* Technical Report
   CUED/F-INFENG/TR 166, Cambridge University Engineering Department, 1994.
5. Ng, Harada and Russell. *Policy Invariance Under Reward Transformations.* ICML 1999.
6. Sutton and Barto. *Reinforcement Learning: An Introduction.* 2nd ed., MIT Press, 2018.
