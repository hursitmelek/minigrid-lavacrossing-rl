# Reinforcement Learning for MiniGrid LavaCrossing

Tabular Q-learning and SARSA on `MiniGrid-LavaCrossingS9N1-v0`, with a random
agent, BFS and value iteration as reference baselines.

CMP4501 Introduction to Artificial Intelligence and Expert Systems,
Bahçeşehir University, Fall 2026, Group 6.

- Report: [report/main.pdf](report/main.pdf)
- Project website: https://hursitmelek.github.io/minigrid-lavacrossing-rl/

This README covers only how to install the code, how to run it, and how to
reproduce the reported results.

## Requirements

Python 3.9. The reported results were produced with Python 3.9.13 and the
versions pinned in `requirements.txt`.

## Install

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

Run every command below from the repository root, the folder holding this file.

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
render_env.py        layout figures for the report
record_videos.py     clips for the project website
report/              LaTeX source of the report, and the figures it uses
results/             saved CSVs and figures
docs/                the project website, served by GitHub Pages
docs/videos/         recorded clips
```

## Reproducing the results

The result files are already in `results/`. The two experiment scripts refuse
to overwrite their CSVs unless you pass `--overwrite`, so a reproduction run
needs that flag or a different `--out` prefix. The analysis, figure and video
scripts have no such guard and replace their own output files silently.

**1. Layout figures** (Figure 1 of the report).

```bash
python render_env.py
```

Writes `results/env_S9N1_layout0.png` to `layout4.png` and the combined
`results/env_S9N1_layouts.png`.

**2. Main experiment.** 50 training runs: 5 layout seeds x 5 agent seeds x
2 methods, 1000 episodes each, then 100 greedy evaluation episodes per run.
BFS, value iteration and the random agent are evaluated in the same pass.

```bash
python -m experiments.main_fixed --overwrite
```

Writes `results/main_fixed_curves.csv`, `main_fixed_final.csv` and
`main_fixed_config.json`.

**3. Main tables and learning curves.**

```bash
python analyze_main.py
```

Writes `results/main_fixed_eval_summary.csv`,
`main_fixed_train_summary.csv` and `main_fixed_curves_layout0..4.png`,
and prints both tables.

**4. Ablations.** Eight one-factor experiments, 600 training runs in total.
Run one design at a time:

```bash
python -m experiments.design_choices --design eps_decay --overwrite
python analyze_design.py --design eps_decay
```

Repeat for each design: `eps_decay`, `lava_penalty`, `alpha`, `gamma`,
`shaping`, `optimistic_q`, `actions`, `state_repr`. On macOS or Linux all
eight can be run in one go:

```bash
for d in eps_decay lava_penalty alpha gamma shaping optimistic_q actions state_repr; do
  python -m experiments.design_choices --design $d --overwrite
  python analyze_design.py --design $d
done
```

`python -m experiments.design_choices --list` prints every design with the
parameter it changes and the values it tests.

Each design writes `results/design_<name>_curves.csv`, `_final.csv`,
`_config.json`, `_eval_summary.csv`, `_train_summary.csv` and
`_layout0..4.png`. The default value is not re-run; `analyze_design.py`
takes those rows from the main experiment, so step 2 has to run first and
must use the same seeds and the same episode budget.

**5. Videos.** The clips embedded on the project website.

```bash
# Finished policy on every layout, 10 clips.
for L in 0 1 2 3 4; do
  for M in qlearning sarsa; do
    python record_videos.py --model $M --mode greedy --layout $L \
      --out-dir docs/videos/mainexperiment_aftertraining
  done
done

# Learning in progress on layout 2, 6 clips.
for E in 10 50 100; do
  for M in qlearning sarsa; do
    python record_videos.py --model $M --mode training --layout 2 \
      --from-episode $E --episodes 3 \
      --out-dir docs/videos/mainexperiment_training
  done
done

# Random agent, 1 clip.
python record_videos.py --model random --mode greedy --layout 2 --episodes 3 \
  --out-dir docs/videos/randomagent_failure

# Failures caused by a design choice, 4 clips.
python record_videos.py --model qlearning --mode training --layout 2 \
  --design alpha --value 1.0 --from-episode 500 --episodes 3 \
  --out-dir docs/videos/design_caused_failures
python record_videos.py --model sarsa --mode training --layout 2 \
  --design alpha --value 1.0 --from-episode 500 --episodes 1 \
  --out-dir docs/videos/design_caused_failures
for M in qlearning sarsa; do
  python record_videos.py --model $M --mode greedy --layout 2 \
    --design optimistic_q --value 0.0 \
    --out-dir docs/videos/design_caused_failures
done
```

`python record_videos.py --help` lists every option. One run always writes
exactly one file, and the file name records the layout, the design, the model,
the seed, the training budget and the episodes recorded.

## Runtime

One training run of 1000 episodes plus its greedy evaluation takes a few
seconds. The main experiment (50 runs) took about 10 minutes on the Intel
Core i7 laptop the reported results were produced on. The eight ablations are
600 runs, roughly twelve times that work, so budget a few hours for a full
reproduction.

## Notes on reproducibility

Everything is seeded. Layout seeds 0 to 4 fix the five maps, agent seeds 0 to 4
fix exploration and tie-breaking, and every transition is deterministic, so a
run has no remaining source of randomness.

On the pinned versions this holds across operating systems. The committed
results were produced on Windows; regenerating them on Linux gives CSVs with
identical contents and figures that are identical pixel for pixel. Two
cosmetic differences remain and neither touches the numbers:

- CSVs written on Windows use CRLF line endings, so the bytes differ from a
  Linux run even when every value matches. `.gitattributes` normalises this.
- PNG bytes can differ because the zlib build differs, while the decoded image
  is the same. Compare figures by pixels, not by checksum.

The clips in `docs/videos/` were also recorded on Windows. There the caption
text can shift by a few pixels, because kerning depends on whether the local
Pillow build ships the Raqm layout engine. The rendered grid and the agent's
behaviour are unaffected.

Every default lives in `src/config.py`. The ablations compare each tested value
against those defaults, so changing a number there moves the main experiment
and all eight ablations together, as it should.
