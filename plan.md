Here's the whole thing as plain text.

================================================================
  FOVEA
  20 weeks · Rust · Burn · RESISC45
  active learning + RL + super-resolution, then an app on top
================================================================

You have 31,500 satellite tiles, no labels, a fixed amount of your
own time, and a fixed amount of GPU. An agent decides how to spend
both: which tiles are worth asking you about, and which are too
blurry to judge until they have been super-resolved first. It
learns that policy with RL, and it has to beat the standard
heuristics on the same budget.

THE LOOP

        ┌──────────────────┐        ┌────────────────────┐
        │  UNLABELED POOL  │───────▶│     THE POLICY     │◀───┐
        │   31,500 tiles   │        │   learned, not     │    │
        └──────────────────┘        │   hand-coded       │    │
                                    └─────────┬──────────┘    │
                          ┌───────────────────┴────────┐      │
                          ▼                            ▼      │
              ┌───────────────────┐        ┌───────────────────┐
              │   SUPER-RESOLVE   │        │      ASK YOU      │
              │ costs gpu-seconds │        │   costs a label   │
              └─────────┬─────────┘        └─────────┬─────────┘
                        └────────────┬───────────────┘      │
                                     ▼                      │
                           ┌───────────────────┐            │
                           │      RETRAIN      │────────────┘
                           │  under 1 second   │
                           └───────────────────┘

        each label changes what is worth asking next

Two budgets, not one. Your attention and your compute are not
interchangeable, which is exactly the case a hand-written heuristic
like margin sampling has nothing to say about. That asymmetry is the
reason this project needs RL at all.

THE ONE DECISION THAT MAKES IT FEASIBLE IN RUST

RL needs thousands of episodes, which is normally the argument against
doing research in Rust. It works here because the backbone runs once per
image at import and everything downstream trains on cached embeddings.
A retrain becomes sub-second work on vectors, a 50-step episode takes
half a minute, and thousands of episodes becomes an overnight run. A
tight simulation loop with no Python interpreter in it is where Rust
actually earns its place.

TIMELINE

 W01   W03        W07     W10           W15        W19  W20
  ├─────┼──────────┼───────┼─────────────┼──────────┼────┤
  │ P0  │    P1    │  P2   │     P3      │    P4    │ P5 │
  │data │    sr    │  al   │     rl      │   app    │ wr │
  └─────┴──────────┴───────┴─────────────┴──────────┴────┘

  P0-P2 standing alone is already a complete project.

PHASE 0 — GROUND TRUTH AND THREE HONEST NUMBERS (W01-02)

RESISC45: 31,500 aerial images, 45 classes, 700 each, 256x256. Build
the degradation pipeline that turns high-res tiles into low-res ones,
bicubic down to 64x64 plus mild noise and JPEG artifacts, so you have
paired data with real ground truth. Fix your splits now. Deduplicate by
embedding distance before splitting, because RESISC45 has near-identical
tiles and they will leak straight through and hand you a fake result you
will believe for a month.

Then the controls. Frozen backbone plus a small head, trained three
times: on original tiles, on degraded tiles, and on degraded tiles
upscaled with plain bicubic.

[ ] Deterministic splits with a dedup pass, seeded and committed
[ ] Degradation pipeline producing paired HR/LR, recipe documented
[ ] Backbone imported via burn-onnx, verified numerically against
    the Python reference to 1e-4
[ ] Three baseline accuracies recorded: original, degraded, bicubic

crates: burn (wgpu or cuda), burn-onnx, image, rayon, blake3, csv

TRAP: the test set is spent the first time you look at it. Make a
validation split for every decision and do not touch test until
phase 5. You have five phases of temptation ahead of you.

PHASE 1 — SUPER-RESOLUTION THAT HAS TO EARN ITS PLACE (W03-06)

An EDSR-style network in Burn: conv, a stack of residual blocks, pixel
shuffle for 4x upscaling, L1 loss rather than MSE. Train on your paired
tiles.

Then the question the project turns on. Does super-resolving before
classification actually beat bicubic? Frequently it barely does, because
SR is optimized for how images look to people, not for the features a
classifier uses. The interesting move is task-driven SR: add a
classification loss term through the frozen classifier so the network
learns to serve the downstream task instead of the human eye. That
usually does help, and the three-way comparison is a genuine result.

[ ] EDSR-style 4x model in Burn, beating bicubic by 2dB+ PSNR
[ ] Downstream table: bicubic vs plain SR vs task-driven SR
[ ] Side-by-side comparisons including the failure cases
[ ] SR inference timed, fast enough for an interactive tool

TRAP: check early whether Burn gives you pixel shuffle. If not it is
a reshape and a permute, but find that out in week 3, not week 5.
Same for every op you are quietly assuming exists.

read: the EDSR paper. The perception-distortion tradeoff literature
for why PSNR and usefulness come apart.

PHASE 2 — CLASSICAL ACTIVE LEARNING, DONE PROPERLY (W07-09)

Build the simulator: labeled pool, unlabeled pool, an oracle that is
just a lookup because you already have every label, an acquisition step,
a retrain, an evaluation. All on cached embeddings so a full run
finishes in a minute.

Implement the standard acquisition functions and benchmark them
honestly: random, least confidence, margin, entropy, BALD with MC
dropout, k-center greedy coreset. Five seeds each. This is the
leaderboard your agent has to beat, so build it before the agent.

[ ] Simulator where a 50-step run completes in under a minute
[ ] Six strategies implemented and benchmarked over five seeds
[ ] Curves with error bars, plus labels-to-reach-90%-of-full-data
    accuracy for each
[ ] Margin clearly beating random, which is how you know the
    harness works

Margin sampling is a stubbornly strong baseline. Take that seriously
now rather than discovering it in phase 3.

PHASE 3 — TEACH A POLICY TO RUN THE LOOP (W10-14)

Instead of hand-coding an acquisition rule, learn one.

state  = current model + pool statistics
action = choose from a candidate batch of 64
reward = validation accuracy gained per unit of budget spent

Score each candidate with a small net over per-item features (margin,
entropy, distance to labeled centroid, local density, current class
balance, predicted gain from super-resolving), softmax over candidates,
train with REINFORCE plus a baseline, or PPO if variance eats you.

Then the part that ties all three techniques together: give the policy a
second action. It can spend GPU seconds to super-resolve a tile before
judging it, sharpening the features but drawing down a separate budget.
Now it allocates two scarce, non-interchangeable resources.

[ ] MDP written down in code: state features, action space, reward,
    episode boundary
[ ] Policy trained with REINFORCE + baseline, curves converge
[ ] Head-to-head against all six heuristics, same seeds, same budget
[ ] Transfer test: train on 30 classes, evaluate on the 15 unseen
[ ] Two-budget version allocating both labels and SR compute

PLAN B: this may not beat margin sampling. Learned acquisition
policies lose to well-tuned heuristics often enough that you should
decide now what happens if yours does. If it is not winning after
three weeks, pivot to the negative result: an ablation on which
features the policy leans on, where it does win (cold start, class
imbalance, the first hundred labels), and why the heuristic is so
hard to beat. Better writeup than another win claim, and infinitely
better than an abandoned branch.

read: Fang, Li, Cohn — "Learning how to Active Learn: A Deep
Reinforcement Learning Approach" (2017), arXiv:1708.02383

PHASE 4 — THE THING YOU ACTUALLY SHOW PEOPLE (W15-18)

Everything above is a research repo. This turns it into software. Cargo
workspace, Axum, Leptos hydrated to WASM, SQLite, one binary. A tile
grid you label with the number keys, a before/after slider for what SR
did, live accuracy curves, budget meters draining as you spend, a
confusion matrix you can click through to the tiles it got wrong.

The view that makes the project legible in ten seconds is the race: two
policies, same budget, two curves on one chart, one pulling ahead.

[ ] One binary, no external files, someone else can run it
[ ] 200 tiles labeled in ten minutes, keyboard only
[ ] Policy race view: two strategies, same budget, side by side
[ ] SR before/after slider + confusion matrix linking to failures

PHASE 5 — WRITE DOWN WHAT HAPPENED (W19-20)

Tables, curves, ablations, seeds, and the results that did not go your
way. What the policy learned to prefer. Where SR helped and where it
wasted compute. What you would do with another three months.

[ ] Report with reproducible numbers, configs committed, negative
    results kept in
[ ] Repo runs from a clean checkout with one command
[ ] Published, with a short video of the policy race

THE EXPERIMENT GRID

 INPUT      ACQUISITION          BUDGET      WHAT IT TELLS YOU
 ─────────  ───────────────────  ──────────  ─────────────────────────────
 original   full data            all         the ceiling
 degraded   full data            all         what resolution costs you
 bicubic    random               500         the floor
 bicubic    margin               500         the baseline that is hard
                                             to beat
 plain SR   margin               500         does SR help at all?
 task SR    margin               500         does task-driven SR help more?
 task SR    learned              500         does the agent beat the
                                             heuristic?
 mixed      learned + SR action  500 + gpu   the actual claim

Every cell is a number you will need in the writeup. Fill them in as you
go, not at the end.

REPO SHAPE

 fovea/
 ├── crates/core/        no web types, no cli types, just the science
 │   ├── backbone.rs     burn-onnx generated, frozen
 │   ├── sr.rs           edsr blocks, pixel shuffle, task-driven loss
 │   ├── head.rs         the classifier that retrains in under a second
 │   ├── acquire.rs      random, margin, entropy, bald, coreset
 │   ├── policy.rs       the learned one, and its features
 │   ├── envs.rs         the AL simulator the RL agent lives in
 │   └── eval.rs         splits, dedup, confusion, calibration
 ├── crates/xp/          experiment runner, seeds, result csv
 ├── crates/server/      axum, sqlx, sse for live curves
 ├── crates/web/         leptos, hydrated to wasm
 └── data/               resisc45, embeddings, checkpoints, results

 tiles -> degrade -> embed once -> cache
 policy picks: super-resolve, or ask
 label -> retrain head -> new uncertainties -> policy again

THE FOUR THINGS THAT WILL ACTUALLY GO WRONG

 1. You leak the test set.
    Five phases is five chances to peek. Near-duplicate tiles will do
    it for you even if you behave. Dedup first, then never look.

 2. Burn has a gap where you needed an op.
    Pixel shuffle, autodiff coverage, data loading throughput. None
    fatal, all cost days. Probe for the ops you need in week one.

 3. The agent loses to margin sampling.
    Likelier than you think. The project survives only if you decided
    in advance that the negative result is publishable.

 4. Scope.
    This is three research projects and an app. Treat each phase as
    shippable so a stall in phase 4 does not erase what came before.
    