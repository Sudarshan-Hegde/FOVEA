# FOVEA

**A budget-constrained labeling agent for low-resolution satellite imagery.**

Rust end to end. Burn for models, Axum + Leptos for the app, RESISC45 for data.
Week 0 of setup plus 20 weeks of evenings, split into 7 phases and 46
sub-phases.

**Nothing runs locally.** Lightning AI Studio is the workstation, Kaggle is GPU
overflow, Hugging Face Hub is the artifact store, Hugging Face Spaces hosts the
finished app. See "The remote workbench" below, and do Phase 00 before anything
else.

---

## What this project claims

You have 31,500 unlabeled satellite tiles, a fixed amount of your own attention,
and a fixed amount of GPU. An agent decides how to spend both: which tiles are
worth asking a human about, and which are too blurry to judge until they have
been super-resolved first. It learns that policy with reinforcement learning,
and it has to beat standard active learning heuristics on the same budget.

Three techniques, one decision problem:

- **Active learning** is what the agent does.
- **Reinforcement learning** is how it learns to do it.
- **Super-resolution** is the second thing it can spend money on.

The reason RL is justified here (and not just decoration) is the second budget.
With one budget, margin sampling is a strong and simple answer. With two
non-interchangeable budgets and a cost model, hand-written heuristics run out
of things to say.

---

## The loop

```
        +------------------+        +--------------------+
        |  UNLABELED POOL  |------->|     THE POLICY     |<---+
        |   31,500 tiles   |        |   learned, not     |    |
        +------------------+        |   hand-coded       |    |
                                    +---------+----------+    |
                          +-------------------+--------+      |
                          v                            v      |
              +-------------------+        +-------------------+
              |   SUPER-RESOLVE   |        |      ASK YOU      |
              | costs gpu-seconds |        |   costs a label   |
              +---------+---------+        +---------+---------+
                        +------------+---------------+      |
                                     v                      |
                           +-------------------+            |
                           |      RETRAIN      |------------+
                           |  under 1 second   |
                           +-------------------+
```

---

## The single architectural decision everything depends on

**The backbone runs once per image, at import time. Its output is cached.
Everything downstream trains on those vectors, never on pixels.**

This is not an optimization. It is what makes the project possible on the
hardware you have.

```
  naive AL step                    cached-embedding AL step
  ---------------------------      ----------------------------
  decode 64 images                 read 64 rows from a memmap
  forward the backbone             skip
  backprop through the backbone    skip
  ~30-90 s                         ~50 ms

  one RL episode = 50 steps
  naive:   40+ minutes             cached:  3-10 seconds
  2000 episodes: impossible        2000 episodes: overnight
```

You unfreeze and fine-tune the backbone only in the optional stretch work at
the end, once there is a baseline worth beating.

---

## The remote workbench

**Nothing runs on your laptop.** Your laptop is a browser. Every phase below
assumes that from day one, and the project is designed around it rather than
adapted to it afterwards.

```
  LIGHTNING AI STUDIO            your home. everything lives here.
    Persistent disk, real terminal, VSCode in the browser, and around
    22 free GPU hours a month. The persistence is the point: your
    cargo target dir survives between sessions, which for a Rust
    project matters more than the GPU hours do.
    -> phases 00, 0, 1, 2, 3, 4. Basically everything.

  KAGGLE NOTEBOOKS               GPU overflow, and where the data lives.
    ~30 GPU hours/week, 12 hour session cap, no persistent disk.
    RESISC45 is already hosted there. Use it when Lightning's monthly
    GPU hours run out during the phase 1 sweeps.
    -> phase 1 overflow, and long CPU runs in 12h chunks if needed.

  HUGGING FACE HUB               artifact store and the bridge between them.
    Free repos, one CLI, works identically from every platform.
    Embeddings, checkpoints, splits and results move through here.

  HUGGING FACE SPACES            where the phase 4 app gets hosted.
    Free CPU tier, always on, deploys from a Dockerfile.

  GITHUB                         the only path source code takes.

  MODAL                          optional overflow for unattended jobs.
    Monthly free credits, real containers, Rust baked into a cached
    image. Worth setting up only if Lightning's CPU credits become
    the binding constraint during phase 3.

  GOOGLE COLAB                   last resort. Weaker than Kaggle, and
    it disconnects. Keep it in reserve, do not plan around it.
```

### The thing that makes remote work cheap here

After sub-phase 0.4, the entire working set of this project is about 50 MB.

```
 embeddings.f32   31,500 x 384 x 4 bytes   =  48 MB
 manifest.csv                              =  ~2 MB
 splits.csv                                =  ~0.5 MB
 dupe_groups.csv                           =  small
 --------------------------------------------------
 everything phases 2 and 3 need            =  ~50 MB
```

The 350 MB of raw JPEGs is only needed by phases 0 and 1. Phases 2, 3 and most
of 4 never open an image file. So moving work between machines costs seconds,
and "I have no local machine" stops being a handicap.

### Who runs what

| Phase | Runs on | Why there |
|---|---|---|
| 00 setup | Lightning | one-time, and it has to persist |
| 0.1 - 0.3 | Lightning CPU | code, plus a 3,000-image dev subset |
| 0.4 embeddings, full | Lightning GPU (1-2 h), or Kaggle | one batch job, then never again |
| 0.5 - 0.8 | Lightning CPU | pure vector work on the cache |
| 1 super-resolution | Lightning GPU, Kaggle for overflow | the only phase that truly needs a GPU |
| 2 active learning | Lightning CPU | long CPU runs, disk that persists |
| 3 RL | Lightning CPU, Kaggle/Modal in chunks | many hours, must survive interruption |
| 4 app | Lightning, deployed to HF Spaces | needs a dev server and then a URL |
| 5 writeup | anywhere | |

Note that Kaggle is optional in this plan. Your first instinct will be to use
it because the dataset is hosted there, but RESISC45 is 350 MB and downloading
it into your Studio once takes a minute. Keep Kaggle for what it is uniquely
good at: extra GPU hours when Lightning's run out.

### Three rules that make remote work bearable

**1. Git is the only path code takes.** Never edit a file inside a Kaggle
notebook and never paste code between platforms. Push from Lightning, clone at
a pinned SHA everywhere else. Any code that exists on one machine and not in
git does not exist.

**2. Hugging Face Hub is the only path artifacts take.** Embeddings,
checkpoints, split files, result CSVs. One command up, one command down, from
anywhere. Do not rely on a platform's own storage to move things between
platforms.

**3. Anything that runs longer than 20 minutes checkpoints and resumes.**
Not "should". Must. Sessions get killed, quotas run out, browser tabs close.
A job that cannot resume is a job you cannot run on free infrastructure.

### Build flags

On Lightning, where you build and run on the same machine:

```toml
# .cargo/config.toml
[build]
rustflags = ["-C", "target-cpu=native"]
```

**Caveat:** `target-cpu=native` bakes in the CPU features of the machine that
compiled it. If you ever build on Lightning and run the binary on Kaggle, drop
it to `target-cpu=x86-64-v3` (AVX2, safe on any modern cloud CPU) or you will
get an illegal instruction crash that looks like a bug in your code.

Set thread count from the machine you are actually on, not from a hardcoded
number:

```bash
export RAYON_NUM_THREADS=$(nproc)
```

---

## Working conventions

Adopt these on day one. They are the difference between a project that ends in
a writeup and one that ends in a branch you stop visiting.

**1. Every number goes in a CSV, immediately.**
Not in a notebook cell, not in your head. `results/<phase>.csv` with columns
including the seed and the git SHA. If a number is not in a file with a seed
next to it, it does not exist.

**2. Seeds everywhere, defaults nowhere.**
Every experiment takes an explicit seed. No `rand::thread_rng()` in
experiment code, ever. Five seeds minimum for any claim.

**3. The test set is sealed until phase 5.**
Put a runtime guard on it. Literally:

```rust
pub enum Split { TrainPool, Val, Test }

pub fn load_split(s: Split, unseal: bool) -> Vec<ItemId> {
    if matches!(s, Split::Test) && !unseal {
        panic!("test set is sealed until phase 5; pass unseal=true deliberately");
    }
    // ...
}
```

You will thank yourself. Five phases is five chances to peek.

**4. One command reproduces any result.**
`cargo run --release -p fovea-xp -- <experiment> --seed 0`. If reproducing a
number requires you to remember something, it is not reproducible.

**5. Write the paragraph when you finish the sub-phase.**
Not at the end. Keep `NOTES.md` open. Two sentences per sub-phase about what
you did and what surprised you. Phase 5 becomes assembly instead of archaeology.

**6. Commit the configs, not just the code.**
Every run writes its full config struct to the results dir as JSON.

**7. Session-proof every long job.**
Because you are on free infrastructure, assume every process gets killed at a
random moment. Every job over 20 minutes writes a checkpoint containing enough
to resume exactly: model weights, optimizer state, step or episode counter,
and the RNG state. Resume must be tested by actually killing the process, not
by reading the code and believing it.

```rust
#[derive(Serialize, Deserialize)]
pub struct Checkpoint<S> {
    pub state: S,              // weights, optimizer, whatever the job owns
    pub step: u64,
    pub rng: [u8; 32],         // ChaCha state, so the stream continues
    pub config_hash: String,   // refuse to resume into a different config
    pub git_sha: String,
}
```

The `config_hash` check matters. Resuming a run into a changed config produces
results that are silently a mixture of two experiments, and you will not
notice until the numbers stop making sense.

---

## Repo layout

```
fovea/
├── Cargo.toml                 workspace
├── rust-toolchain.toml        pin the version
├── .cargo/config.toml         target-cpu=native
├── justfile                   command cookbook
├── NOTES.md                   running lab notebook
├── crates/
│   ├── core/                  no web types, no cli types, just the science
│   │   ├── manifest.rs        dataset index, hashing
│   │   ├── backbone.rs        burn-onnx generated, frozen
│   │   ├── embed.rs           batch inference, memmap cache
│   │   ├── degrade.rs         HR -> LR pipeline, deterministic
│   │   ├── sr.rs              edsr blocks, pixel shuffle, task-driven loss
│   │   ├── head.rs            the classifier that retrains in under a second
│   │   ├── acquire.rs         random, margin, entropy, bald, coreset
│   │   ├── features.rs        per-candidate feature extraction for the policy
│   │   ├── policy.rs          the learned policy net
│   │   ├── env.rs             the AL simulator the RL agent lives in
│   │   ├── reinforce.rs       the RL training loop
│   │   └── eval.rs            splits, dedup, confusion, calibration
│   ├── xp/                    experiment runner, seeds, results csv
│   ├── server/                axum, sqlx, sse for live curves
│   ├── web/                   leptos, hydrated to wasm
│   └── cli/                   import, train, predict, organize
├── ops/                       everything about running remotely
│   ├── kaggle_runner.ipynb    clone at a SHA, build, run, push artifacts
│   ├── modal_app.py           optional, for unattended jobs
│   ├── Dockerfile.space       phase 4 deployment to HF Spaces
│   ├── push.sh                upload artifacts to HF Hub
│   └── pull.sh                download them anywhere
├── data/                      gitignored, rebuilt from HF Hub on any machine
│   ├── raw/resisc45/          the jpegs (only needed for phases 0 and 1)
│   ├── cache/                 embeddings.f32, thumbnails, lr tiles
│   └── splits/                splits.csv, dupe_groups.csv
└── results/                   every csv, every plot, every config (committed)
```

`data/` is gitignored and reproducible. `results/` is committed, because it is
small text and it is the actual output of the project. A fresh Studio should
go from `git clone` to working in one `just pull` command.

---
---

# PHASE 00 — SET UP THE REMOTE WORKBENCH

**Week 0, about three days. Runs on: a browser.**

Do not skip this and do not do it gradually as you go. Every hour spent here
saves a day later, because the alternative is discovering at 2am in week 11
that your RL run died at hour nine and left nothing behind.

The goal of this phase is one thing: **prove the full round trip works before
you have anything real to lose.**

---

### 00.1 — Accounts and credentials

**Time: 2 hours.**

Sign up for all of these now, in one sitting, because each has a different
verification delay and you do not want to discover one at the moment you need it.

- [ ] Lightning AI, free plan. Note your monthly GPU hour allowance.
- [ ] Hugging Face. Create a **write** access token.
- [ ] Kaggle. Verify your phone number, which is required to enable GPU.
- [ ] GitHub. Create the `fovea` repo, private is fine.
- [ ] Modal, optional, only if you expect CPU quota trouble.

Store the tokens as environment variables in your Lightning Studio, not in
files, and never in the repo. Add a `.env.example` to git listing the names
without the values.

```bash
# in your Studio's ~/.bashrc
export HF_TOKEN=hf_...
export KAGGLE_USERNAME=...
export KAGGLE_KEY=...
```

**Done when:**
- [ ] All accounts active, GPU enabled on Kaggle
- [ ] `huggingface-cli whoami` works from the Studio
- [ ] Tokens in the environment, `.env.example` committed, real values not

---

### 00.2 — The Lightning Studio

**Time: 2 hours.**

Create one Studio and treat it as your workstation for the next five months.

```bash
# install rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source $HOME/.cargo/env

# things you will want
sudo apt-get update && sudo apt-get install -y pkg-config libssl-dev \
    build-essential cmake just
pip install huggingface_hub kaggle
```

Two Lightning specifics worth knowing on day one:

**Switching machine types.** A Studio can be moved between a CPU machine and a
GPU machine while keeping the same disk. This is the feature that makes the
whole plan work: you develop on CPU, flip to GPU for a phase 1 training run,
and flip back. Your code, your build cache and your data stay where they are.
Learn how to do it now, and learn how to check your remaining GPU hours.

**Studios sleep when idle.** Understand what happens to a running process when
that occurs, because it determines how you launch long jobs. Use `tmux` or
`nohup` for anything long, never a foreground process in a browser terminal.

```bash
tmux new -s rl
# start the job, then Ctrl-B D to detach
tmux attach -t rl
```

**Done when:**
- [ ] Studio created, Rust installed, `cargo --version` works
- [ ] You have switched to a GPU machine and back at least once
- [ ] You know where your remaining GPU hours are displayed
- [ ] `tmux` works and you have detached and reattached to a session
- [ ] Rust and tools reinstall documented in `ops/setup_studio.sh` so you can
      rebuild the Studio if you lose it

---

### 00.3 — Repo and git identity

**Time: 1 hour.**

```bash
git clone git@github.com:you/fovea.git
cd fovea
git config user.name "..."
git config user.email "..."
```

Add a `.gitignore` that covers `target/`, `data/`, and any credential file.
Get this right on the first commit. A 4 GB `target/` accidentally committed is
genuinely annoying to remove from history.

Set a branch convention now. Something as simple as `phase-0`, `phase-1` and so
on works fine and makes the history readable when you write it up.

**Done when:**
- [ ] Repo cloned into the Studio, push works
- [ ] `.gitignore` covers target, data, credentials
- [ ] First commit pushed

---

### 00.4 — The artifact repo on Hugging Face

**Time: 2 hours.**

Create a dataset repo, for example `you/fovea-artifacts`. This is where
everything that is too big for git lives, and it is how any machine gets to a
working state.

Layout it will grow into:

```
 fovea-artifacts/
 ├── cache/embeddings.f32
 ├── cache/embeddings.meta
 ├── cache/embeddings_sr.f32       (after phase 1)
 ├── splits/splits.csv
 ├── splits/dupe_groups.csv
 ├── checkpoints/sr_small_30k.bin
 ├── checkpoints/policy_ep2000.bin
 └── manifest.csv
```

Write the two scripts now, while there is nothing to lose if they are wrong:

```bash
# ops/push.sh
set -euo pipefail
huggingface-cli upload you/fovea-artifacts "$1" "$2" --repo-type dataset

# ops/pull.sh
set -euo pipefail
huggingface-cli download you/fovea-artifacts --repo-type dataset \
    --local-dir data/ --include "$1"
```

Then wire them into the justfile as `just push <path>` and `just pull`.

**Done when:**
- [ ] Dataset repo created
- [ ] A 10 MB dummy file pushed and pulled back successfully
- [ ] `just pull` on a fresh directory produces the expected layout
- [ ] Both scripts committed

---

### 00.5 — The Kaggle runner notebook

**Time: half a day.**

You may not need Kaggle. Build this anyway, now, because the moment you need it
is the moment you have run out of GPU hours mid-sweep and are in no mood to
debug a build.

The notebook does five things and nothing else:

```python
# 1. environment: keep the cargo cache on persistent output
import os
os.environ["CARGO_HOME"]       = "/kaggle/working/.cargo"
os.environ["CARGO_TARGET_DIR"] = "/kaggle/working/target"

# 2. rust, restored from a cached dataset if one is mounted
!bash ops/kaggle_bootstrap.sh

# 3. clone your code at a PINNED SHA, never a branch
SHA = "abc1234"
!git clone https://github.com/you/fovea /kaggle/working/fovea \
  && cd /kaggle/working/fovea && git checkout $SHA

# 4. build and run
!cd /kaggle/working/fovea && cargo build --release -p fovea-cli
!/kaggle/working/target/release/fovea-cli <command> --out /kaggle/working/out

# 5. push results straight to HF, do not rely on Kaggle to keep them
!huggingface-cli upload you/fovea-artifacts /kaggle/working/out
```

Two things that will bite you:

**Cold builds.** Burn takes several minutes to compile from scratch, and on
Kaggle you pay that every session unless you cache. Save `/kaggle/working/target`
as a notebook output, then mount that output as a Dataset in the next session
and copy it back in. First run is slow, every run after is not.

**GPU backend.** Kaggle images ship CUDA, so `burn-cuda` is the path. Verify it
builds and runs there in sub-phase 00.7, not in week 4. If it fights you, the
fallbacks in order are: Lightning's own GPU hours, Modal with a custom image,
or a few dollars on a rented box.

**Done when:**
- [ ] Notebook clones at a pinned SHA and builds successfully
- [ ] Cargo cache save-and-restore verified: second run is much faster
- [ ] Artifacts push to HF from inside the notebook
- [ ] Notebook committed to `ops/`

---

### 00.6 — The dev subset

**Time: 1 hour.**

Create a 10-class, 300-image-per-class subset (3,000 tiles) and use it for
every phase until you are producing final numbers.

```
 dev:    10 classes x 300 images  =  3,000 tiles
 full:   45 classes x 700 images  = 31,500 tiles
```

Everything runs in seconds instead of minutes, the code is identical, and you
iterate ten times faster. Switch to the full set only for numbers that go in
the writeup. This is good practice on any hardware and it is close to mandatory
when your compute is metered.

Make it a flag, not a separate code path: `--subset dev` versus `--subset full`,
resolved in one place.

**Done when:**
- [ ] Subset selection is a single flag, deterministic, seeded
- [ ] The chosen 10 classes are recorded in a committed file
- [ ] Both subsets share every line of code

---

### 00.7 — Prove the round trip

**Time: half a day. Do not skip this.**

Before writing a single line of real project code, prove the whole pipeline
works end to end with a trivial program.

Write a `fovea-cli hello` command that:
1. reads a config
2. does a tiny GPU tensor operation in Burn (a matmul is fine)
3. writes a small output file
4. prints the machine it ran on and the backend it used

Then run this loop:

```
 Lightning: write it, commit, push
     |
     v
 Kaggle:    clone at that SHA, build, run on GPU, push output to HF
     |
     v
 Lightning: pull the output from HF, confirm it is there and correct
```

If any link in that chain fails, fix it now. Every one of those failures is
much cheaper today than it is in week 11 with a half-finished RL run.

Also test the ugly cases:

- [ ] Kill a job halfway. Does the checkpoint let it resume?
- [ ] Close the browser on a `tmux` job. Is it still running when you return?
- [ ] Rebuild the Studio from `ops/setup_studio.sh`. Does everything come back?

**Done when:**
- [ ] The full round trip completes, Lightning to Kaggle to HF to Lightning
- [ ] GPU confirmed working in Burn on both platforms, with the backend printed
- [ ] Checkpoint-and-resume proven by an actual kill
- [ ] `tmux` job survives a browser close
- [ ] A one-page `ops/README.md` describing the workflow, written by you, for
      the version of you who will have forgotten all of it by week 9

---

### Phase 00 exit criteria

You have a persistent development machine, a code path, an artifact path, a
GPU overflow path, and proof that a job can die and come back. Nothing about
the project itself has been built yet, and that is correct.

---
---

# PHASE 0 — FOUNDATION AND CONTROLS

**Weeks 1-2. Runs on: Lightning CPU, with one GPU batch job for the full
embedding run.**

The purpose of this phase is to end up with three numbers and a dataset you
trust. Everything in phases 1 through 4 is measured against those numbers, so
if this phase is sloppy the whole project is built on sand.

---

### 0.1 — Repo skeleton and toolchain

**Time: half a day.**

Create the workspace with all five crates from the start, even though four of
them are empty. Retrofitting a workspace later means touching every import.

```bash
mkdir fovea && cd fovea
cargo new --lib crates/core   --name fovea-core
cargo new --bin crates/xp     --name fovea-xp
cargo new --bin crates/server --name fovea-server
cargo new --lib crates/web    --name fovea-web
cargo new --bin crates/cli    --name fovea-cli
```

Root `Cargo.toml`:

```toml
[workspace]
resolver = "2"
members = ["crates/*"]

[workspace.dependencies]
burn = { version = "*", features = ["ndarray"] }
serde = { version = "1", features = ["derive"] }
anyhow = "1"
rayon = "1"
```

Pin the toolchain in `rust-toolchain.toml` so a compiler update never
silently changes a result.

Write a `justfile` (or Makefile) now and add to it as you go. Every command you
type twice goes in here.

**Done when:**
- [ ] `cargo build --release` succeeds across the workspace
- [ ] `cargo test` runs (even with zero tests)
- [ ] `.cargo/config.toml` sets `target-cpu=native`
- [ ] Toolchain pinned, committed

---

### 0.2 — Get the data and build a manifest

**Time: half a day.**

Pull RESISC45 into your Studio. 31,500 JPEGs, 45 classes, exactly 700 per
class, 256x256 pixels, around 350 MB total. Small enough that it lives happily
on your Studio disk, which is why you do not need to work inside Kaggle just
because the data is hosted there.

```bash
# from the Studio, with KAGGLE_USERNAME and KAGGLE_KEY set
kaggle datasets download -d <resisc45-dataset-slug> -p data/raw --unzip
```

Mirror it to your own HF artifact repo once, so a rebuilt Studio can restore
everything from one place instead of two.

Expected layout:

```
data/raw/resisc45/
├── airplane/airplane_001.jpg ... airplane_700.jpg
├── airport/
├── ...
└── wetland/
```

Build a manifest. This is the spine of the whole project and everything else
joins against it.

```rust
pub struct Item {
    pub id: u32,            // stable, assigned once, never reused
    pub path: PathBuf,
    pub class: u8,          // 0..45
    pub hash: [u8; 32],     // blake3 of the file bytes
    pub width: u16,
    pub height: u16,
}
```

Write it to `data/manifest.csv`. Sort by hash before assigning IDs so the IDs
are deterministic regardless of filesystem walk order. This matters more than
it sounds like it does.

**Verify, do not assume:**
- exactly 45 distinct class names
- exactly 700 items per class
- all images decode
- all are 256x256 (RESISC45 should be uniform; assert it, and if some aren't,
  find out why before continuing)
- no duplicate hashes (if there are, note them, they are your first dupes)

**Done when:**
- [ ] `manifest.csv` with 31,500 rows, committed (it is small)
- [ ] Class histogram printed and verified as 700 x 45
- [ ] A test asserts the manifest loads and the counts are right
- [ ] Deterministic IDs verified by rebuilding the manifest twice and diffing

---

### 0.3 — Backbone import and numerical verification

**Time: 2-3 days. This is the highest-risk sub-phase in phase 0.**

Pick a frozen backbone. Recommendation in order:

1. **DINOv2 ViT-S/14** (384-d). Best linear-probe features by a wide margin,
   which matters enormously when your whole project trains linear heads.
2. **CLIP ViT-B/32 image tower** (512-d). Very strong, well documented, easy
   ONNX export.
3. **ResNet-18** (512-d). Weakest features, simplest import. Use it as a
   fallback if ONNX import fights you.

Export to ONNX once, in Python. This is a build step, not research, so it does
not violate "Rust end to end" any more than using a compiler does.

```python
# tools/export_backbone.py  (run once, commit the .onnx)
import torch
model = load_backbone().eval()
dummy = torch.randn(1, 3, 224, 224)
torch.onnx.export(model, dummy, "assets/backbone.onnx",
                  input_names=["image"], output_names=["embedding"],
                  opset_version=17, dynamic_axes={"image": {0: "batch"}})

# ALSO save a reference input/output pair for the verification test
import numpy as np
x = torch.randn(2, 3, 224, 224)
np.save("assets/ref_input.npy", x.numpy())
np.save("assets/ref_output.npy", model(x).detach().numpy())
```

Import with `burn-onnx`, which generates native Burn code.

**Now the part people skip, and then lose two weeks to.**

Write a test that proves your Rust port produces the same numbers as the
Python original:

```rust
#[test]
fn backbone_matches_python_reference() {
    let x = load_npy_f32("assets/ref_input.npy");      // [2, 3, 224, 224]
    let expected = load_npy_f32("assets/ref_output.npy");

    let got = Backbone::new().forward(x);

    let max_diff = got.iter().zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    assert!(max_diff < 1e-4, "max abs diff {max_diff} exceeds tolerance");
}
```

Separately, verify **preprocessing**, which is where the real bugs live and
which the test above does not cover (it starts from a tensor, not a JPEG):

- exact resize target (224? 256 then center crop 224?)
- interpolation method (bilinear? bicubic? antialias on or off?)
- channel order (RGB, not BGR)
- value range (0-1 before normalization, or 0-255?)
- normalization mean and std, per channel, exact constants

Write those constants into a documented struct and add a second test that runs
a real JPEG through your full Rust preprocessing and compares against the
Python pipeline's output on the same file.

**Done when:**
- [ ] `backbone.onnx` committed, or a script that reproduces it exactly
- [ ] Tensor-level verification test passes at 1e-4
- [ ] Image-level verification test passes (JPEG in, embedding out, matched)
- [ ] Preprocessing constants documented in a struct with a comment citing
      where each number came from
- [ ] Forward pass timed on your laptop: images/second recorded in NOTES.md

**Gotcha:** if `burn-onnx` chokes on an op, do not hand-patch generated code.
Either simplify the exported graph on the Python side (fold ops, disable
fancy attention kernels, export with a simpler opset) or switch backbones.
Hand-edited generated code will be regenerated and lost.

---

### 0.4 — Embedding extraction and cache

**Time: 1-2 days, plus one batch run.**

Run the frozen backbone over all 31,500 images once. Store the result in a
format you can memory-map, because phases 2 and 3 will read it constantly.

Layout:

```
data/cache/
├── embeddings.f32      raw little-endian f32, shape [31500, D], row i = item i
├── embeddings.meta     json: {n: 31500, dim: 384, backbone: "dinov2-s14",
│                              preproc_hash: "...", created: "..."}
└── thumbs/             128px jpegs for the UI later, named by item id
```

Also generate thumbnails now, while you are already decoding every image. Doing
it in a second pass later means decoding 31,500 JPEGs twice for no reason.

Key the cache by a hash of `(file hash, backbone id, preprocessing config)`.
If any of those change the cache is invalid, and you want that to be automatic
rather than a thing you remember.

Sizes, so you can stop worrying about memory:

```
31,500 x 384 floats x 4 bytes  =  48 MB
31,500 thumbnails at 128px      =  ~400 MB
the raw dataset                 =  ~350 MB
```

Nothing here is large. Memory is not a constraint anywhere in this project.

**How to run it:**

```
 dev subset (3,000)   Lightning CPU machine. A few minutes. Do this first
                      and check the output before spending GPU time.
 full set (31,500)    flip the Studio to GPU, run once, flip back.
                      Expect somewhere around an hour. Then push to HF and
                      never run it again.
```

This is the single most important artifact in the project and it is produced
exactly once. The moment it exists, push it:

```bash
just push data/cache/embeddings.f32 cache/embeddings.f32
just push data/cache/embeddings.meta cache/embeddings.meta
```

From here on, any machine anywhere gets a working project with `git clone`
followed by `just pull`. Phases 2 and 3 never touch a JPEG again.

Checkpoint the extraction itself. Writing embeddings incrementally, keyed by
item id, means a killed session costs you the last batch rather than the whole
run.

**Done when:**
- [ ] `embeddings.f32` exists for the full 31,500, with a meta file
- [ ] Pushed to the HF artifact repo, and pulled back onto a clean directory
      to prove the restore path works
- [ ] Re-running the extractor does zero work (cache hit verified)
- [ ] Extraction is resumable: kill it halfway, restart, verify it continues
- [ ] Thumbnails generated and pushed
- [ ] Timing recorded for CPU and GPU
- [ ] A test loads a random item and asserts the embedding is finite and
      non-zero

---

### 0.5 — Deduplication

**Time: 2 days.**

RESISC45 contains near-identical tiles, sometimes overlapping crops of the same
scene. If a tile lands in train and its near-twin lands in test, you get a
result that looks great and means nothing. Deduplicate before splitting.

Two stages:

**Stage 1: perceptual hash.** Compute a dHash or pHash per image, group by
Hamming distance <= 5. Catches exact duplicates and trivial variations. Cheap.

**Stage 2: embedding distance.** Cosine similarity over your cached embeddings,
threshold around 0.98. Catches semantic near-duplicates the hash misses. Do
this within class only, both for speed and because cross-class near-duplicates
are a labeling problem rather than a leakage problem.

Union-find over all pairs above threshold gives you duplicate groups.

```rust
pub struct DupeGroup { pub group_id: u32, pub members: Vec<u32> }
```

**Calibrate the threshold by looking.** Generate a contact sheet of the 50
pairs closest to your threshold from both sides and eyeball them. Too tight and
you throw away data, too loose and you leak. This is a judgement call, so make
it deliberately and write down what you chose and why.

**Done when:**
- [ ] `dupe_groups.csv` written
- [ ] Count reported: how many groups, how many items in groups, largest group
- [ ] Contact sheet reviewed by you, threshold decision recorded in NOTES.md
- [ ] Singleton items get their own group ID (simplifies the splitter)

---

### 0.6 — Splits, sealed

**Time: half a day.**

Split by **group**, not by item. Every member of a duplicate group goes to the
same split, or the deduplication was pointless.

```
train pool  60%   ~18,900   the AL agent draws from here
val         20%   ~6,300    every decision you make, all phases
test        20%   ~6,300    SEALED until phase 5
```

Stratify by class so each split has roughly 140 items per class in val and test.
Grouped stratified splitting is fiddly: sort groups by size descending and
greedily assign each to whichever split is furthest below its target for that
class. Good enough, deterministic, and easy to verify.

Write `data/splits/splits.csv` with `(item_id, split)`, commit it, and never
regenerate it.

**Assert, in a test:**
- no duplicate group spans two splits
- every item appears exactly once
- class balance within 5% of target per split
- the split file's hash matches what is recorded in the meta file

**Done when:**
- [ ] `splits.csv` committed
- [ ] All four assertions pass as tests
- [ ] The `Split::Test` runtime guard from the conventions section is in place
- [ ] You have not looked at the test set

---

### 0.7 — The degradation pipeline

**Time: 1-2 days.**

You need paired high-resolution and low-resolution tiles with known ground
truth, which is the reason for picking a dataset you downsample yourself rather
than one that arrives already blurry.

The recipe, applied in this order:

```
1. HR = the original 256x256 tile
2. slight gaussian blur, sigma ~0.6      (models optical blur)
3. bicubic downsample 256 -> 64          (4x)
4. additive gaussian noise, sigma ~2/255 (models sensor noise)
5. jpeg re-encode at quality 75          (models transmission)
6. LR = the result, 64x64
```

Make it **deterministic per image** by seeding the noise RNG from the item's
content hash. The same input always gives the same LR tile, across machines and
across runs. Without this your phase 1 results are not reproducible.

Encode the recipe as a struct that gets serialized into every results file:

```rust
#[derive(Serialize, Deserialize, Clone)]
pub struct Degradation {
    pub blur_sigma: f32,
    pub scale: u32,
    pub noise_sigma: f32,
    pub jpeg_quality: u8,
}
```

**One thing to get straight now, because it confuses everyone:**

The backbone always takes 224x224. What changes between conditions is how much
real information survived to reach it.

```
 HR condition     256 --downscale--> 224                (full detail)
 LR condition     256 --degrade--> 64 --bicubic--> 224  (detail destroyed)
 SR condition     256 --degrade--> 64 --SR--> 256 --> 224   (phase 1)
```

All three feed the same backbone at the same input size. The comparison is
about information content, not resolution of the tensor.

**Done when:**
- [ ] `degrade.rs` produces LR tiles deterministically from item hash
- [ ] Contact sheet of 20 HR/LR pairs saved and eyeballed
- [ ] Reproducibility test: degrade the same image twice, assert byte-identical
- [ ] LR tiles cached to `data/cache/lr/` (they are tiny)
- [ ] Recipe struct serializes into results

---

### 0.8 — The three baseline numbers

**Time: 2 days.**

Train a classifier head on embeddings from each condition. This is the control
that everything later is measured against.

The head, for now, is deliberately simple: a linear layer, or a 2-layer MLP with
one hidden layer of 256. Train on the full train pool with all labels, because
this is not an active learning experiment yet, it is a measurement of what
degradation costs.

Run each condition with 5 seeds and report mean and standard deviation.

```
 condition   what it measures
 ---------   ----------------------------------------------
 HR          the ceiling. nothing later beats this.
 LR-bicubic  the floor. what you get without super-resolution.
 gap         HR minus LR-bicubic. this is the headroom SR is
             competing for. if the gap is tiny, say so loudly,
             because it caps every result in phase 1.
```

That third row is the most important output of phase 0. If degradation only
costs 3 points of accuracy, then super-resolution can win at most 3 points, and
you should know that before spending four weeks on phase 1.

**Done when:**
- [ ] `results/baselines.csv` with condition, seed, val_acc, config, git SHA
- [ ] Mean and std reported for all conditions
- [ ] The gap explicitly written down in NOTES.md with a sentence about what
      it implies for phase 1
- [ ] Head training time recorded (you will optimize this in phase 2)

---

### Phase 0 exit criteria

You can answer, with a number and error bars: *how much accuracy does the
degradation cost?* Your data is deduplicated, split, sealed, and cached. Your
backbone port is verified against Python. Nothing downstream needs to touch a
JPEG again.

---
---

# PHASE 1 — SUPER-RESOLUTION THAT HAS TO EARN ITS PLACE

**Weeks 3-6. Runs on: Lightning, flipped to a GPU machine. Kaggle for overflow.**

This is the only phase that truly wants a GPU, and it is where your monthly GPU
allowance gets spent. Budget it deliberately:

```
 develop and debug        CPU machine, dev subset, tiny configs
                          costs no GPU hours at all
 the small config run     GPU, ~2-4 hours
 the lambda sweep (1.6)   GPU, 4 runs x ~2 hours = the expensive part
 the final config run     GPU, ~4-8 hours
 ------------------------------------------------------------------
 rough total              15-25 GPU hours
```

That is around one month of Lightning's free allowance, which is why the sweep
in 1.6 is the thing most likely to push you onto Kaggle. Plan for it: get the
Kaggle runner from 00.5 working before you start 1.6, not during it.

**Never leave a Studio on a GPU machine while you write code.** Flip to GPU,
launch inside `tmux`, monitor, flip back the moment it finishes. Hours spent
editing files on a GPU machine are hours you cannot spend training.

---

### 1.1 — The patch dataset

**Time: 1 day.**

Super-resolution trains on patches, not whole images. This keeps memory small
and gives you far more training examples than you have images.

```
 LR patch   32x32   randomly cropped from the 64x64 LR tile
 HR patch  128x128  the exactly corresponding region of the 256x256 HR tile
```

Getting the correspondence right is the whole job. An off-by-one in the crop
alignment produces a model that learns to shift the image slightly, which looks
almost right and destroys your PSNR.

Augmentation: horizontal flip, vertical flip, and 90-degree rotations. All eight
dihedral transforms are valid for aerial imagery, unlike natural photos, because
overhead scenes have no canonical up. This is free extra data, take it.

Build a fixed validation patch set (deterministic crops, no augmentation) so
your val PSNR is comparable across runs.

**Watch throughput.** If your dataloader can't keep up, your GPU sits idle and
you burn free quota on nothing. Measure patches per second before you start a
long run, and make sure it exceeds what the model consumes.

**Done when:**
- [ ] Loader yields aligned (LR 32x32, HR 128x128) pairs
- [ ] Alignment verified visually: upscale the LR patch, overlay on the HR
      patch, confirm they match
- [ ] Eight-way dihedral augmentation implemented and unit tested
- [ ] Fixed val patch set, deterministic
- [ ] Throughput measured in patches/sec, confirmed to exceed model demand

---

### 1.2 — EDSR-lite in Burn

**Time: 3-4 days.**

The architecture, which is deliberately simple:

```
 input LR (B, 3, 32, 32)
   |
 conv 3x3, 3 -> C                        head
   |
 [ residual block ] x N                  body
   |    where block(x) = x + 0.1 * conv3x3(relu(conv3x3(x)))
   |
 conv 3x3, C -> C
   |
 + skip from after the head              long skip connection
   |
 conv 3x3, C -> 3 * 16                   upsampler (16 = 4^2)
   |
 pixel shuffle x4
   |
 output HR (B, 3, 128, 128)
```

Two config points:

```
 small (develop with this):  N=8,  C=32
 final (train this once):    N=16, C=64
```

**No batch normalization.** EDSR removes it deliberately; it hurts SR quality
and costs memory. The 0.1 residual scaling is what replaces it for training
stability.

**Pixel shuffle.** Check whether Burn provides it. If not, it is a reshape and
a permute:

```
 input  (B, C*r*r, H, W)
 reshape to (B, C, r, r, H, W)
 permute  to (B, C, H, r, W, r)
 reshape to (B, C, H*r, W*r)
```

Get the permutation order right by testing on a tensor filled with known values
where you can check every output position by hand. A wrong permutation produces
a checkerboard artifact that is easy to see and hard to trace.

**Done when:**
- [ ] Forward pass shape test: (B,3,32,32) in, (B,3,128,128) out
- [ ] Pixel shuffle unit tested against hand-computed expected output
- [ ] Parameter count printed for both configs
- [ ] One training step runs end to end without error
- [ ] Step time measured on laptop CPU and on the GPU you plan to use

---

### 1.3 — The training loop

**Time: 2-3 days to write, then runs.**

```
 loss       L1 (not MSE; L1 gives sharper results for SR)
 optimizer  Adam, lr 1e-4
 schedule   halve lr at 50% and 75% of total steps
 batch      16
 steps      30,000 for the small config, 100,000+ for the final
```

**Checkpoint every 1,000 steps.** Kaggle kills your session at 12 hours whether
you are finished or not. A run that cannot resume is a run you cannot do.

Test resume by killing the process mid-run and restarting. Do not assume it
works because you wrote the code.

Log to CSV every N steps: `step, train_loss, val_psnr, lr, wall_seconds`.

**Estimating your run before committing to it:** run 100 steps, measure, then
multiply. If 30,000 steps is 40 hours you need to shrink the config or find a
better GPU, and you want to know that on day one of the run rather than day two.

**Done when:**
- [ ] 30,000 steps complete on the small config
- [ ] Checkpoint and resume verified by an actual kill-and-restart
- [ ] Training curve CSV written, loss visibly decreasing
- [ ] Wall-clock time recorded

---

### 1.4 — Evaluation: PSNR and SSIM

**Time: 1-2 days.**

Evaluate on full 64x64 tiles, not patches, because that is the actual use case.
Your model is fully convolutional so it handles the size change fine.

Compute PSNR and SSIM against the HR ground truth, for:

```
 bicubic upscale (the baseline)
 your SR model
```

Target: **beat bicubic by 2 dB or more.** If you are under 1 dB something is
wrong: check patch alignment first, then the pixel shuffle, then normalization.

Save a visual comparison grid: LR input, bicubic, your SR, ground truth. Include
your worst cases, not just your best ones. The failure modes tell you more than
the successes and they belong in the writeup.

**Done when:**
- [ ] PSNR and SSIM table: bicubic vs SR, on the val split
- [ ] +2 dB or better, or a documented investigation of why not
- [ ] Comparison grids saved, including deliberate failure cases
- [ ] Inference time per tile measured (this number becomes the GPU cost in
      phase 3, so get it right)

---

### 1.5 — The downstream question

**Time: 1 day.**

Here is where the project stops being a tutorial.

Take your SR outputs, run them through the frozen backbone, train a head, and
measure classification accuracy. Compare against the LR-bicubic baseline from
sub-phase 0.8.

```
 condition      val accuracy
 -------------  ------------
 HR             (the ceiling, from 0.8)
 LR-bicubic     (the floor, from 0.8)
 LR + your SR   ← this run
```

**Expect the gain to be small or absent.** This surprises people, and it is one
of the more interesting things you can learn here. Super-resolution is optimized
to make images look right to human eyes. Classifiers do not use the same cues,
and a hallucinated texture that fools a person can be worse than honest blur for
a network.

Report whatever you find. A result of "SR improved PSNR by 3 dB and downstream
accuracy by 0.4 points" is a real, publishable, useful finding, and it sets up
the next sub-phase perfectly.

**Done when:**
- [ ] Downstream accuracy for the SR condition, 5 seeds
- [ ] The three-row table filled in
- [ ] A sentence in NOTES.md about what you found and whether it surprised you

---

### 1.6 — Task-driven super-resolution

**Time: 4-5 days. This is the interesting part of phase 1.**

If SR trained for human eyes does not help the classifier, train it for the
classifier instead.

```
 loss = L1(SR(lr), hr) + lambda * CrossEntropy(classifier(SR(lr)), label)
```

The classifier is frozen. Gradients flow back through it into the SR network,
teaching the SR model to reconstruct the features the classifier actually uses
rather than the ones that minimize pixel distance.

Tune `lambda` on val. Sweep it over something like `[0, 0.01, 0.1, 1.0]`. At
lambda 0 you recover plain SR, so that sweep gives you the full curve for free.

**What you should expect to see:**

```
 lambda    PSNR        downstream accuracy
 ------    ---------   -------------------
 0         highest     lowest
 small     slightly    better
           lower
 large     noticeably  best, then it degrades as the SR output
           worse       becomes an adversarial-looking mess
```

That tradeoff curve is a genuinely nice result and it is the centerpiece of
phase 1. It also directly motivates phase 3: if super-resolving costs compute
and only sometimes helps, then deciding *when* to spend it is a real problem
worth learning a policy for.

**Done when:**
- [ ] Task-driven SR implemented, gradients verified to flow through the frozen
      classifier (check that classifier weights do not change)
- [ ] Lambda swept over at least 4 values, 3 seeds each
- [ ] The PSNR-vs-accuracy tradeoff curve plotted
- [ ] Final three-way table complete: bicubic / plain SR / task-driven SR, on
      both PSNR and downstream accuracy
- [ ] Best lambda chosen on val and recorded

---

### 1.7 — Freeze the artifacts phase 3 needs

**Time: half a day.**

Phase 3 treats super-resolution as an action with a price. Package what it
needs:

- [ ] Final SR model checkpoint, versioned, with its config
- [ ] `embeddings_sr.f32`: embeddings of every LR tile after super-resolution,
      precomputed for the whole pool. The RL agent reads these rather than
      running SR live.
- [ ] Cost per tile in milliseconds, measured, written into a config constant
- [ ] Per-item **SR gain estimate**: for items where you have labels, how much
      did the prediction confidence change after SR? This becomes a policy
      feature in phase 3.

Precomputing both embedding sets (LR and SR) for the whole pool is what keeps
the RL loop fast. The agent's "super-resolve" action becomes a row swap rather
than a forward pass.

---

### Phase 1 exit criteria

You have a trained SR model, an honest three-way comparison on both PSNR and
downstream accuracy, and a cached SR embedding for every tile in the pool. You
can state in one sentence whether super-resolution helps classification on this
data, and by how much.

---
---

# PHASE 2 — CLASSICAL ACTIVE LEARNING

**Weeks 7-9. Runs on: Lightning CPU. No GPU needed for any of it.**

You are building the leaderboard your RL agent has to beat. Build it first and
build it honestly, because a weak baseline makes a meaningless result.

---

### 2.1 — The head, made fast

**Time: 2 days.**

Everything in phases 2 and 3 depends on this being fast. Target: **under one
second to train on 2,000 embeddings**, and under 100 ms for a warm update.

```rust
pub struct Head { /* linear or 2-layer MLP over D-dim embeddings */ }

impl Head {
    pub fn train_cold(&mut self, x: &Embeddings, y: &[u8], cfg: &HeadCfg);
    pub fn train_warm(&mut self, x: &Embeddings, y: &[u8], cfg: &HeadCfg);
    pub fn predict_proba(&self, x: &Embeddings) -> Vec<Vec<f32>>;
}
```

Details that matter:

- **Class weighting.** Active learning produces lopsided label sets by
  construction. Weight the loss by inverse class frequency or your model
  collapses onto whatever you labeled first.
- **Warm start.** In the AL loop you add 10 labels to a set of 500. Retraining
  from scratch is wasteful. Continue from the previous weights with a few
  epochs. Verify that warm and cold converge to similar accuracy, or your RL
  rewards are measuring optimizer noise.
- **Deterministic init.** Seed the weight initialization per run.
- **Standardize the embeddings** once, globally, and cache the mean and std.

**Done when:**
- [ ] Cold train on 2,000 examples benchmarked, under 1 second
- [ ] Warm update benchmarked, under 100 ms
- [ ] Warm vs cold accuracy difference measured and under 1 point
- [ ] Same seed gives byte-identical weights (assert in a test)
- [ ] Class weighting implemented and tested on a deliberately imbalanced set

---

### 2.2 — The simulator

**Time: 3 days.**

```rust
pub struct AlEnv {
    pool: Vec<ItemId>,          // unlabeled
    labeled: Vec<(ItemId, u8)>,
    head: Head,
    rng: StdRng,
    label_budget: u32,
    step: u32,
}

impl AlEnv {
    pub fn reset(&mut self, seed: u64) -> Obs;
    pub fn candidates(&mut self, k: usize) -> Vec<ItemId>;  // random subsample
    pub fn step(&mut self, chosen: ItemId) -> (Obs, f32, bool);
    pub fn val_accuracy(&self) -> f32;
}
```

Design decisions to make explicitly:

**Candidate subsampling.** Do not score the whole 18,900-item pool every step.
Sample K=64 candidates uniformly and choose among those. This makes the action
space fixed-size (which phase 3 needs), makes each step cheap, and barely costs
you anything in practice.

**Batch size per step.** Real AL labels in batches. Start with 10 per step,
50 steps, 500 total labels. Note that batch acquisition has a diversity problem
that single acquisition does not, which is worth a sentence in your writeup.

**The oracle is a lookup.** You already have every label. `oracle(item) ->
manifest.class[item]`. This is what makes simulation possible.

**Fast val.** Computing full val accuracy after every step is the main cost.
Use a fixed 1,000-item subsample of val inside the loop, and full val only for
final reported numbers. Document that you did this.

**Done when:**
- [ ] 50-step run with random acquisition finishes in under 60 seconds
- [ ] Determinism test: same seed, twice, identical accuracy trajectory
- [ ] Initial labeled set construction is explicit and seeded
- [ ] Profiled: you know which part of a step costs the most time

---

### 2.3 — The six acquisition functions

**Time: 3-4 days.**

```rust
pub trait Acquire {
    fn name(&self) -> &str;
    fn score(&self, probs: &[Vec<f32>], emb: &Embeddings, ctx: &Ctx) -> Vec<f32>;
}
```

Implement all six. They are short, and having them all is what makes your
phase 3 comparison credible.

**1. Random.** The floor. If nothing beats random, your harness is broken.

**2. Least confidence.** `score = 1 - max(p)`.

**3. Margin.** `score = -(p_top1 - p_top2)`. Smallest margin wins.
*This is the one to beat.* It is stubbornly strong and it is one line.

**4. Entropy.** `score = -sum(p * log p)`.

**5. BALD.** Mutual information between prediction and model weights,
approximated with MC dropout:

```
 run T=10 forward passes with dropout active
 mean_entropy   = H(mean over T of p_t)
 expected_ent   = mean over T of H(p_t)
 score          = mean_entropy - expected_ent
```

This separates "the model is uncertain because the data is ambiguous" from
"the model is uncertain because it does not know", and you only want the second.

**6. Coreset (k-center greedy).** Ignores the model entirely, picks for
coverage:

```
 repeat until batch full:
   pick the unlabeled point whose distance to its nearest
   labeled point is largest
   add it to labeled, update distances
```

Diversity-based rather than uncertainty-based. Usually strong early, weaker
late, which is exactly the kind of structure a learned policy might exploit.

**Test each on synthetic data** where you know the right answer: a 2D toy
problem with a clear decision boundary, where margin should obviously pick
points near the boundary and coreset should obviously spread out. Debugging
acquisition functions on the real problem is miserable.

**Done when:**
- [ ] All six implemented behind the trait
- [ ] Each unit tested on synthetic data with a known correct behavior
- [ ] Numerical edge cases handled (uniform probs, one-hot probs, zero
      distances)

---

### 2.4 — The experiment runner

**Time: 2 days.**

```
 6 strategies x 5 seeds x 50 steps x 10 labels/step  =  300 runs
```

Run them in parallel with rayon, one env per thread. This is embarrassingly
parallel and your 10 cores will chew through it.

Results CSV, one row per step per run:

```
 strategy, seed, step, n_labels, val_acc, val_macro_f1,
 class_coverage, wall_ms, git_sha, config_json
```

`class_coverage` is how many of the 45 classes have at least one label. Watch
this: strategies that ignore it produce models with blind spots and it is a
useful diagnostic.

**Done when:**
- [ ] All 300 runs complete, total wall time recorded
- [ ] `results/al_baselines.csv` written
- [ ] Runs are resumable (skip completed strategy/seed combinations)

---

### 2.5 — Analysis

**Time: 2 days.**

The plot: accuracy on the y axis, number of labels on the x axis, one line per
strategy, shaded band for standard deviation over seeds.

The headline number, per strategy:

```
 labels needed to reach 90% of full-data accuracy
```

This converts a curve into a single comparable number, and it is the number you
will use to say whether your RL agent won.

**Sanity checks that must pass:**
- margin, entropy, and least-confidence all beat random
- all strategies converge toward full-data accuracy as labels increase
- variance across seeds shrinks as labels increase

If margin does not beat random, stop and fix the harness. Do not proceed to
phase 3 on a broken simulator.

**Done when:**
- [ ] Plot saved, committed
- [ ] Labels-to-90% table for all six strategies
- [ ] All three sanity checks pass
- [ ] Two paragraphs in NOTES.md on what you observed

---

### 2.6 — The cold start problem

**Time: 2 days.**

Every uncertainty-based method needs a model, and at step zero you have no
labels and therefore no model. How you bootstrap matters a lot, and this is
one of the places a learned policy has the most room to beat a heuristic.

Compare three initialization strategies for the first 50 labels:

```
 random           the obvious default
 k-means seeding  cluster the embeddings into 45 clusters, label one item
                  near each centroid
 coreset seeding  k-center greedy from an empty labeled set
```

Then run margin sampling from each starting point and compare.

This sub-phase is short but it produces a result you will reference constantly
in phase 3, because "the learned policy wins in the first 100 labels and ties
afterwards" is a very common and very reportable outcome.

**Done when:**
- [ ] Three seeding strategies implemented
- [ ] Comparison run, 5 seeds each
- [ ] Best seeding chosen and used consistently for all later experiments
- [ ] The choice documented

---

### Phase 2 exit criteria

You have a fast, deterministic AL simulator, six benchmarked baselines with
error bars, and a single number per strategy for how label-efficient it is.
You know what your RL agent needs to beat.

**This is a complete project on its own.** If you stopped here you would have
something worth writing up.

---
---

# PHASE 3 — THE LEARNED POLICY

**Weeks 10-14. Runs on: Lightning CPU in tmux. Kaggle or Modal in 12h chunks
if credits run short. No GPU needed.**

The hardest phase and the one most likely to produce a negative result. Read
sub-phase 3.8 before you start 3.1.

---

### 3.1 — Write down the MDP

**Time: 2 days, mostly thinking.**

Do this on paper before you write code. An underspecified MDP produces an agent
that trains without error and learns nothing, and you will not be able to tell
which is happening.

**State.** Split into per-candidate features and global context.

Per candidate `i` (all cheap to compute from cached embeddings and current
predictions):

```
  1  margin              p_top1 - p_top2
  2  entropy             -sum p log p
  3  max_prob            p_top1
  4  bald_score          mutual information via MC dropout
  5  dist_nearest_lab    cosine distance to nearest labeled item
  6  dist_class_centroid distance to the centroid of its predicted class
  7  local_density       mean distance to its k=10 nearest pool neighbors
  8  pred_class_freq     how many labels that predicted class already has
  9  is_super_resolved   0 or 1
 10  sr_gain_estimate    predicted confidence change if super-resolved
```

Global context, concatenated onto every candidate:

```
 11  label_budget_frac   fraction of label budget remaining
 12  gpu_budget_frac     fraction of compute budget remaining
 13  step_frac           step / total steps
 14  current_val_acc     the model's accuracy right now
 15  class_hist_entropy  how balanced the labeled set is
 16  n_labeled_norm      labels so far / total budget
```

**Normalize every feature.** Compute mean and std over a large random rollout
once, save them, and apply them consistently. Unnormalized features are the
single most common reason a policy net fails to learn.

**Action.** An index into the candidate set of K=64. Fixed size, which lets you
use a simple softmax over candidates.

**Reward.** Change in validation accuracy, on the cheap 1,000-item val
subsample:

```
 r_t = (val_acc_after - val_acc_before) * scale
```

Two decisions to make and record:
- `scale` around 100, so rewards are order-1 rather than order-0.001
- whether to divide by cost (yes, once you add the second action in 3.7)

**Episode.** 50 steps, then reset with a fresh seed and a fresh initial labeled
set. Varying the initial state across episodes is what forces the policy to
generalize rather than memorize one trajectory.

**Done when:**
- [ ] `docs/mdp.md` written, with every feature defined in one line each
- [ ] Feature extractor implemented, output shape `[K, 16]`
- [ ] Normalization constants computed from a random rollout and saved
- [ ] Unit test: features are finite, normalized to roughly zero mean and unit
      variance, and correct on a hand-constructed example

---

### 3.2 — The policy network

**Time: 2 days.**

Deliberately small. You have 16 features per candidate and maybe 100,000
training episodes worth of signal, which does not support a large network.

```
 for each candidate i:
   h_i = MLP([per_candidate_features_i ; global_features])   # 16 -> 64 -> 64 -> 1
 logits = [h_1, ..., h_K]
 pi = softmax(logits / temperature)
```

The MLP is shared across candidates, so the network is permutation-equivariant
over the candidate set, which is exactly the right inductive bias.

Needs:
- `forward(features) -> logits`
- `sample(logits) -> (action, log_prob)`
- `log_prob(logits, action)` for the gradient
- `entropy(logits)` for the exploration bonus

**Done when:**
- [ ] Forward pass tested for shape and finiteness
- [ ] Sampling produces a valid distribution (sums to 1, no NaN)
- [ ] `log_prob` verified against a manual softmax computation
- [ ] Parameter count under 10k

---

### 3.3 — REINFORCE, debugged on a toy problem first

**Time: 4-5 days.**

**Do not debug reinforcement learning on your real environment.** You will not
be able to distinguish "the algorithm is broken" from "the problem is hard".

Build a synthetic environment where the optimal policy is obvious:

```
 10 candidates per step, each with a single feature drawn from U(0,1)
 reward = the feature value of whichever candidate you picked
 optimal policy: always pick the largest feature
 a working REINFORCE reaches near-optimal in a few hundred episodes
```

If your implementation cannot solve that, it will not solve active learning.
Fix it there, where iteration takes seconds.

The update:

```
 for each episode:
   collect (state_t, action_t, reward_t) for t = 1..T
   returns:  G_t = sum_{k>=t} gamma^(k-t) * r_k        (gamma = 0.99)
   advantage: A_t = G_t - baseline
   loss = -sum_t [ log pi(a_t | s_t) * A_t ] - beta * sum_t entropy_t
```

Details that decide whether it works:

- **Baseline.** Start with a running mean of returns (simple, works). Upgrade
  to a learned value head only if variance is still killing you.
- **Entropy bonus.** `beta` around 0.01, decayed. Without it the policy
  collapses to one action within a few hundred episodes.
- **Gradient clipping.** Clip global norm to 1.0. REINFORCE gradients spike.
- **Batch episodes.** Update on 8-16 episodes at once, not one.
- **Normalize advantages** within the batch.

**Done when:**
- [ ] Toy environment solved to near-optimal, learning curve saved
- [ ] Entropy visibly decreases over training but does not hit zero
- [ ] Gradient norms logged and stable
- [ ] The same implementation runs on the real env without code changes

---

### 3.4 — Parallel environments

**Time: 2 days.**

One episode at a time wastes 15 of your 16 threads.

```
 N = 12 independent AlEnv instances, each with its own seed
 step them in parallel with rayon
 batch all N x K candidate features into one policy forward pass
 collect trajectories, update once per batch
```

Measure episodes per hour on your target machine. You need somewhere around
2,000 episodes for a first result, so if you are getting 200 per hour you have
a 10-hour run, which is fine overnight but tells you to shrink something if you
want to iterate faster.

**Done when:**
- [ ] N parallel envs stepping correctly, each independently seeded
- [ ] Episodes per hour measured and recorded
- [ ] Determinism preserved: same master seed gives the same result
- [ ] Memory usage checked (12 envs each holding a head is fine, but verify)
- [ ] Checkpoint every 100 episodes: policy weights, optimizer state, episode
      counter, RNG state. Resume tested by killing the process mid-run.
- [ ] Checkpoints pushed to HF periodically, not just written to local disk.
      A Studio you lose takes its disk with it.
- [ ] The run launches under `tmux` and survives closing the browser

**On chunking a long run.** If your training needs 10 hours and your platform
gives you 12, that is fine. If it needs 30, split it: run to a checkpoint, push,
resume in the next session. With `config_hash` verification on resume this is
safe, and it means a session cap stops being a constraint on how long a run can
be. It only constrains how long a run can go *unattended*.

---

### 3.5 — Train, then compare honestly

**Time: 4-5 days including run time.**

Train for around 2,000 episodes. Watch:

- mean episode return, which should trend up
- policy entropy, which should decrease but not collapse
- gradient norms, which should stay bounded

Then evaluate properly. The comparison has to be fair or it is worthless:

```
 same 10 held-out evaluation seeds for every strategy
 same initial labeled set per seed
 same label budget
 same candidate subsample per step (share the RNG stream)
 the policy in evaluation mode: argmax, not sampling
```

Report the same labels-to-90% number you computed in phase 2, so the comparison
is direct.

**Done when:**
- [ ] Training curves saved and stable
- [ ] Head-to-head against all six heuristics on identical seeds
- [ ] The comparison table written to `results/rl_vs_heuristics.csv`
- [ ] A one-line verdict in NOTES.md: did it win, and by how much

---

### 3.6 — The transfer test

**Time: 2 days.**

The interesting question is not whether the policy beats margin on the data it
trained on. It is whether it learned a general acquisition strategy or memorized
this specific pool.

```
 train the policy using only classes 0-29
 evaluate it on a pool containing only classes 30-44
 compare against margin sampling on the same held-out classes
```

If it transfers, you have learned something about acquisition in general. If it
does not, you have learned that the policy memorized, which is also a real
finding and belongs in the writeup.

**Done when:**
- [ ] Class-disjoint train and eval pools constructed
- [ ] Policy trained on the 30-class pool
- [ ] Evaluated on the 15 unseen classes against all heuristics
- [ ] Result recorded whichever way it goes

---

### 3.7 — The two-budget version

**Time: 5-6 days. This is the headline result.**

Now add the second action and the second budget. This is what the whole project
has been building toward.

**Action space** becomes 2K = 128:

```
 actions 0..K      "ask for a label on candidate i"
                   costs 1 label, adds (item, true_label) to the labeled set

 actions K..2K     "super-resolve candidate i"
                   costs the measured SR time from sub-phase 1.4
                   swaps its embedding row from the LR cache to the SR cache
                   returns no label, but changes the item's features for
                   every future step
```

**Two budget counters.** The episode ends when either is exhausted or the step
limit is reached. Set the GPU budget so it binds: if there is enough compute to
super-resolve everything, the agent has no decision to make.

**Reward with cost:**

```
 r_t = delta_val_acc / cost_of_action_t
```

or keep the raw accuracy delta as reward and let the budget constraints do the
work. Try both. The first is more principled, the second is often more stable.
Report which you used.

**The four-way comparison, which is your actual claim:**

```
 1  margin sampling, never super-resolve
 2  margin sampling, always super-resolve everything up front
 3  learned policy, label action only
 4  learned policy with both actions
```

If 4 beats all of 1, 2 and 3 under the same total budget, that is the result.
It says: knowing *when* to spend compute on seeing better is worth learning,
and no fixed rule captures it.

**Also inspect what it learned.** Does it super-resolve early and label late?
Does it super-resolve only high-density regions? Only when the margin is in a
particular band? This behavioral analysis is worth as much as the headline
number and it is far more interesting to read.

**Done when:**
- [ ] Two-action environment implemented and tested
- [ ] Budgets tuned so the compute constraint actually binds
- [ ] All four conditions run on identical seeds
- [ ] Behavioral analysis: when does it choose SR, plotted against step index,
      margin, and density
- [ ] The headline table written

---

### 3.8 — Ablations and Plan B

**Time: 3-4 days. Do this regardless of whether you won.**

**Read this before starting phase 3, not after.**

Learned acquisition policies lose to well-tuned margin sampling often enough
that you must decide in advance what happens if yours does. The decision is:
you write it up anyway, with the ablations that explain why. That is a better
outcome than an abandoned branch, and it is honest work.

**Feature ablation.** Retrain the policy with each feature group removed and
measure the drop. This tells you what it is actually using.

```
 all features                    baseline
 minus uncertainty (1-4)         ?
 minus geometry (5-7)            ?
 minus class balance (8, 15)     ?
 minus SR features (9, 10)       ?
 minus global context (11-16)    ?
```

**Where does it win.** Bucket the accuracy delta by step index. A very common
outcome is that the policy wins clearly in the first 100 labels and ties
afterwards, because heuristics are bad at cold start and fine once the model is
decent. That is a specific, useful, publishable claim.

**Behavioral overlap.** What fraction of the time does the policy pick the same
item margin sampling would? If it is 85%, it learned margin sampling plus a
tweak, and you should say so.

**Failure analysis.** If the policy lost, why? Reward too sparse? Too noisy
because val accuracy on 1,000 items is jittery at 10-label granularity? Episode
too short to see long-run consequences? Each of these is a concrete,
diagnosable hypothesis, and testing them is real work worth reporting.

**Done when:**
- [ ] Full feature ablation table
- [ ] Win-by-step-index analysis plotted
- [ ] Behavioral overlap with margin computed
- [ ] Either a win with an explanation, or a loss with an explanation. Both are
      acceptable outcomes. Neither is "it didn't work so I stopped."

---

### Phase 3 exit criteria

You can state, with error bars over seeds, whether a learned policy beats
margin sampling on this problem, whether it transfers to unseen classes, and
whether adding a compute-spending action changes the answer. You know which
features drive its decisions.

---
---

# PHASE 4 — THE APP

**Weeks 15-18. Runs on: Lightning CPU for development, deployed to Hugging
Face Spaces.**

Everything so far is a research repo. This turns it into software someone else
can run, which is what makes it a portfolio piece rather than a folder.

---

### 4.1 — Server and frontend skeleton

**Time: 3-4 days.**

```
 axum          the API and static serving
 leptos        SSR plus hydration, via cargo-leptos
 sqlx          SQLite with compile-time checked queries and migrations
 rust-embed    frontend assets baked into the binary
 tower-http    compression, tracing, static files
```

Get the single-binary story working **now**. A release build must produce one
file that runs on a machine with nothing installed. Retrofitting this in week 18
is genuinely painful.

**Working on a UI remotely.** Your dev server runs in the Studio, not on your
machine, so bind to `0.0.0.0` rather than `127.0.0.1` and use Lightning's port
forwarding or preview URL to reach it from your browser. Sort this out in the
first hour of 4.1; a UI you cannot see is a UI you cannot build.

**Done when:**
- [ ] `cargo leptos build --release` produces one runnable binary
- [ ] The binary serves a page on a machine with no project files present
- [ ] You can load that page in your own browser from the Studio
- [ ] Hot reload works in development, under 2 seconds for a UI change
- [ ] Tracing configured so you can see request timings

---

### 4.2 — Schema and data import

**Time: 2 days.**

```sql
items       (id, path, thumb_path, class_true, split, dupe_group)
classes     (id, name, description, color, hotkey)
labels      (item_id, class_id, source, created_at, session_id)
runs        (id, strategy, seed, config_json, started_at, git_sha)
steps       (run_id, step, n_labels, val_acc, action, item_id, cost)
predictions (run_id, item_id, class_id, prob, margin, entropy)
```

`labels.source` distinguishes human labels from oracle labels from imported
ones. You will want that distinction as soon as you have both.

**Done when:**
- [ ] Migrations run clean on an empty database
- [ ] Import command populates from `manifest.csv` and `splits.csv`
- [ ] Indexes on the columns you actually query (item_id, run_id, split)
- [ ] Query timings checked on the full 31,500 rows

---

### 4.3 — The labeling studio

**Time: 5-6 days. Spend the time here.**

This is the screen that decides whether the app is usable. Target: **200 tiles
labeled in 10 minutes, keyboard only.**

- Virtualized grid. Do not render 31,500 DOM nodes. Render a window plus a
  buffer and recycle.
- Thumbnails served from a plain route with cache headers. Never base64 inline.
- Number keys 1 through 9 for the most common classes, a searchable palette for
  the rest.
- `u` for undo, `s` for skip, arrows to move.
- Filters: unlabeled, labeled, uncertain, by predicted class.
- "More like this": nearest neighbors in embedding space, so you can clear a
  visual cluster in one action. Under 50 ms.

**Done when:**
- [ ] 200 tiles in 10 minutes, timed by you, keyboard only
- [ ] Grid stays smooth at 31,500 items
- [ ] Nearest-neighbor lookup under 50 ms
- [ ] Undo works reliably, including across page reloads
- [ ] You have actually used it to label something real

---

### 4.4 — Live training and curves

**Time: 3 days.**

Training runs in a background task and streams progress over server-sent
events. The browser shows accuracy against labels, updating live.

- SSE endpoint emitting `{step, n_labels, val_acc, elapsed_ms}`
- Chart with a proper axis, not a sparkline
- Reconnect handling, because the connection will drop
- Run history: pick any past run and view its curve

**Done when:**
- [ ] Start a run from the UI and watch the curve grow
- [ ] Reconnect after a dropped connection without losing the run
- [ ] Past runs viewable from history

---

### 4.5 — The race view

**Time: 3-4 days. This is the demo.**

Two strategies, same budget, same seed, same starting labeled set, running side
by side with both curves on one chart.

Below the chart, show what each one just picked, as tiles. Watching margin
sampling grab ambiguous borderline tiles while your policy grabs something
structurally different is the moment the whole project becomes legible to
someone who has not read a word of your writeup.

Add a small budget display: labels spent, compute spent, both draining.

**Done when:**
- [ ] Two strategies run simultaneously against identical conditions
- [ ] Both curves on one chart with a legend
- [ ] Recent picks shown as tiles for each
- [ ] Budget meters visible and correct
- [ ] It looks good enough to record a 30-second video of

---

### 4.6 — Super-resolution view and confusion matrix

**Time: 3 days.**

- Before/after slider: drag across a tile to reveal LR on one side and SR on the
  other. Simple, effective, and it makes the SR work visible.
- Confusion matrix as a heatmap. Click a cell to see the tiles in it. This turns
  an abstract number into "oh, it confuses dense residential with medium
  residential, and honestly so do I."

**Done when:**
- [ ] Slider works smoothly on any tile
- [ ] Confusion matrix renders for any completed run
- [ ] Clicking a cell shows the actual misclassified tiles
- [ ] Per-class precision and recall shown alongside

---

### 4.7 — Packaging and deployment to Spaces

**Time: 3-4 days.**

Two deliverables here: a binary someone can run, and a URL someone can click.
The URL is what actually gets your project looked at.

**The binary.**

- Single file, verified on a clean machine
- First-run flow: point at a data directory, import, embed, ready
- Config file with sensible defaults
- Clear errors when something is missing, not a panic

**The Space.** Hugging Face Spaces deploys from a Dockerfile, which suits a
single Rust binary perfectly.

```dockerfile
# ops/Dockerfile.space
FROM rust:1-slim AS build
WORKDIR /src
COPY . .
RUN cargo build --release -p fovea-server

FROM debian:stable-slim
RUN apt-get update && apt-get install -y ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/target/release/fovea-server /usr/local/bin/
# artifacts come from your HF dataset repo at startup, not baked into the image
ENV FOVEA_ARTIFACTS=you/fovea-artifacts
EXPOSE 7860
CMD ["fovea-server", "--port", "7860", "--host", "0.0.0.0"]
```

Three things specific to Spaces:

- **Port 7860.** That is the convention and the router expects it.
- **The free tier is CPU only, with modest RAM.** Which is fine, because
  inference here is a matrix multiply against cached embeddings. Do not try to
  train on a Space.
- **Read-only demo mode.** Public visitors should be able to explore a
  pre-computed run and click through the confusion matrix, but not kick off
  training. Gate the expensive routes behind a flag that is off in the Space.

**Done when:**
- [ ] Someone who is not you runs the binary and gets to a working classifier
      in under 30 minutes, following only the README
- [ ] Missing data produces a helpful message, not a stack trace
- [ ] The Space builds and serves, publicly reachable
- [ ] Demo mode works with a pre-computed run and no write access
- [ ] Cold start time on the Space measured and acceptable
- [ ] Binary size and startup time recorded

---
---

# PHASE 5 — WRITE IT DOWN

**Weeks 19-20.**

---

### 5.1 — Unseal the test set

**Time: 1 day.**

Once. Run every final configuration against the test split, with the unseal
flag, and record the numbers. If a test number differs a lot from its val
number, say so in the writeup rather than quietly reporting the better one.

**Done when:**
- [ ] All final conditions evaluated on test, one time
- [ ] Val and test both reported side by side in every table

---

### 5.2 — The report

**Time: 5-6 days.**

Structure:

1. **The question.** Two paragraphs. Budget-constrained labeling of degraded
   imagery, and whether a learned policy beats heuristics when there are two
   budgets.
2. **Setup.** Dataset, degradation recipe, splits, dedup, backbone. Enough that
   someone could rebuild it.
3. **Phase 0 results.** The cost of degradation. The ceiling and the floor.
4. **Phase 1 results.** PSNR versus downstream accuracy. The task-driven
   tradeoff curve.
5. **Phase 2 results.** The six baselines, labels-to-90%, the cold start
   comparison.
6. **Phase 3 results.** The head-to-head. The transfer test. The two-budget
   four-way comparison. The ablations.
7. **What the policy learned.** The behavioral analysis. This is the most
   interesting section, so give it room.
8. **What did not work.** Keep this section. It is what makes the rest
   believable.
9. **The tool.** Screenshots and the demo video.

**Done when:**
- [ ] Every number traceable to a CSV with a seed and a git SHA
- [ ] Negative results included, not buried
- [ ] Someone unfamiliar with the project can read it and understand the claim

---

### 5.3 — Repo and demo

**Time: 2-3 days.**

- [ ] Clean checkout runs with one documented command
- [ ] README with the headline numbers and one screenshot above the fold
- [ ] 30-second video of the race view
- [ ] All configs committed
- [ ] License chosen
- [ ] Published

---
---

# Appendix A — Crate list

| Crate | Used for | Phase |
|---|---|---|
| `burn` | tensors, autodiff, training | all |
| `burn-onnx` / `burn-import` | pretrained backbone import | 0 |
| `image` | decode, resize, jpeg encode | 0, 1 |
| `rayon` | parallel embedding, parallel envs | 0, 2, 3 |
| `blake3` | content hashing for the cache | 0 |
| `memmap2` | embedding cache | 0, 2, 3 |
| `rand` / `rand_chacha` | seeded RNG everywhere | all |
| `serde` / `serde_json` | configs, results | all |
| `csv` | results files | all |
| `anyhow` / `thiserror` | errors | all |
| `clap` | the CLI | all |
| `indicatif` | progress bars on long runs | 0, 1 |
| `tracing` | logging | all |
| `axum` | the API | 4 |
| `sqlx` | SQLite | 4 |
| `leptos` / `leptos_axum` | frontend | 4 |
| `rust-embed` | assets in the binary | 4 |
| `tower-http` | middleware | 4 |
| `criterion` | benchmarks for the head and env | 2, 3 |

---

# Appendix B — Command cookbook

Put these in a `justfile` as you go.

Every command is tagged with where it runs. `[L-cpu]` is a Lightning CPU
machine, `[L-gpu]` is the same Studio flipped to a GPU, `[K]` is the Kaggle
runner notebook, `[any]` runs anywhere.

```bash
# remote plumbing
just setup                      # [any]   install toolchain, from ops/setup_studio.sh
just pull                       # [any]   restore data/ from the HF artifact repo
just push <local> <remote>      # [any]   send an artifact to HF
just sync                       # [any]   git pull, just pull, verify checksums

# phase 0
just import                     # [L-cpu] build manifest from data/raw
just embed --subset dev         # [L-cpu] a few minutes, check it before spending gpu
just embed --subset full        # [L-gpu] the one expensive run. then push.
just dedup                      # [L-cpu] phash + embedding, write groups
just split --seed 0             # [L-cpu] grouped stratified split
just degrade                    # [L-cpu] build the LR tiles
just baselines --seeds 5        # [L-cpu] the three numbers

# phase 1  (the gpu-hungry phase; flip to gpu, run in tmux, flip back)
just sr-train --config small --steps 30000    # [L-gpu] or [K]
just sr-resume --from checkpoints/latest.bin  # [L-gpu] or [K]
just sr-eval                    # [L-cpu] psnr, ssim, comparison grids
just sr-downstream              # [L-cpu] does it help classification
just sr-task --lambda-sweep     # [K]     the expensive one, likely on kaggle
just sr-cache                   # [L-gpu] precompute SR embeddings, then push

# phase 2  (no gpu anywhere in here)
just al-bench --strategies all --seeds 5      # [L-cpu]
just al-plot                                  # [L-cpu]
just cold-start-compare                       # [L-cpu]

# phase 3  (long cpu runs, always under tmux)
just rl-toy                     # [L-cpu] sanity check the algorithm first
just rl-train --episodes 2000 --envs $(nproc) # [L-cpu] in tmux
just rl-resume --from checkpoints/policy_latest.bin
just rl-eval --seeds 10         # [L-cpu]
just rl-transfer                # [L-cpu]
just rl-two-budget              # [L-cpu]
just rl-ablate                  # [L-cpu]

# phase 4
just serve                      # [L-cpu] binds 0.0.0.0, reach via preview url
just serve-release              # [L-cpu]
just space-deploy               # [any]   push the docker build to HF Spaces

# phase 5
just final-eval --unseal-test   # [L-cpu] once, and only once
```

**The habit that keeps this from going wrong:** start every session with
`just sync`, end every session with `git push` and `just push` for anything new.
Two commands each way. If you skip them the day you are tired, you will lose
work the day the Studio does something unexpected.

---

# Appendix C — Results tables to fill in

**C.1 Baselines (phase 0.8)**

| Condition | Val acc | Std | Notes |
|---|---|---|---|
| HR | | | the ceiling |
| LR bicubic | | | the floor |
| gap | | | headroom for SR |

**C.2 Super-resolution (phase 1)**

| Method | PSNR | SSIM | Downstream acc |
|---|---|---|---|
| bicubic | | | |
| SR (L1 only) | | | |
| SR task-driven, best lambda | | | |

**C.3 Active learning baselines (phase 2)**

| Strategy | Labels to 90% | Acc @ 250 | Acc @ 500 | Std |
|---|---|---|---|---|
| random | | | | |
| least confidence | | | | |
| margin | | | | |
| entropy | | | | |
| BALD | | | | |
| coreset | | | | |

**C.4 The headline (phase 3.7)**

| Condition | Labels to 90% | Acc @ 500 | GPU spent | Std |
|---|---|---|---|---|
| margin, no SR | | | 0 | |
| margin, SR everything | | | max | |
| learned, label only | | | 0 | |
| learned, both actions | | | | |

---

# Appendix D — The six things that will actually go wrong

**0. You lose a machine and it takes work with it.**
Free-tier machines get reclaimed, reset, and rebuilt. The defence is that
nothing important exists in only one place: code in git, artifacts on HF,
results committed. If losing your Studio right now would cost you more than an
hour, something is in the wrong place. Check that feeling weekly.

**0b. A twelve-hour run dies at hour eleven.**
It will happen, more than once. Convention 7 exists for this reason. Anything
long checkpoints, pushes its checkpoint off the machine, and resumes with a
config-hash check. Test the resume path by killing things on purpose, early,
while the runs are still short and you do not care.

**1. You leak the test set.**
Five phases is five chances. Near-duplicates will do it for you even if you
behave. The runtime guard in 0.6 exists for this reason. Use it.

**2. Burn has a gap where you needed an op.**
Pixel shuffle, some autodiff coverage, dataloader throughput. None of it is
fatal, all of it costs days. Probe for the ops you need in week one by writing
a shape test for each, before you write the training loop that assumes them.

**3. The agent loses to margin sampling.**
Likelier than you think. Sub-phase 3.8 is the plan for that, and it is written
in advance on purpose. Read it before you start phase 3.

**4. Scope.**
This is three research projects and an app. Phases 0 through 2 standing alone
is already a finished, writable piece of work. Treat every phase as shippable
so that a stall in phase 3 does not erase everything before it.

---

# Appendix E — Glossary

- **Acquisition function.** The rule that picks which unlabeled item to label
  next.
- **Margin sampling.** Pick the item where the top two class probabilities are
  closest. Strong, simple, hard to beat.
- **BALD.** Bayesian Active Learning by Disagreement. Separates uncertainty
  caused by ambiguous data from uncertainty caused by an underfit model. You
  want the second.
- **Coreset.** Diversity-based selection. Pick points that cover the embedding
  space rather than points the model is unsure about.
- **Cold start.** The beginning of active learning, when you have no model and
  uncertainty-based methods have nothing to work with.
- **REINFORCE.** The simplest policy gradient method. High variance, needs a
  baseline and an entropy bonus, but easy to implement correctly.
- **Task-driven SR.** Super-resolution trained with a downstream task loss, so
  it optimizes for what the classifier needs rather than what looks good.
- **Pixel shuffle.** Rearranging channels into spatial resolution. The standard
  way to upscale in an SR network without checkerboard artifacts.
- **Labels to 90%.** How many labels a strategy needs to reach 90% of the
  accuracy you would get by labeling everything. The single number that makes
  strategies comparable.

---

# Appendix F — Remote workflow cookbook

Everything in this appendix exists because you have no local machine. Read it
once in week 0, then come back to it whenever something breaks.

## F.1 The mental model

```
   GITHUB                          HUGGING FACE HUB
   (code, results, configs)        (embeddings, checkpoints, data)
        ^     |                          ^      |
        |     v                          |      v
   +----------------+              +------------------+
   |  LIGHTNING     |  <---------> |  KAGGLE / MODAL  |
   |  your studio   |   via the    |  gpu overflow    |
   |  persistent    |   two stores  |  ephemeral      |
   +----------------+              +------------------+
                                          |
                                          v
                                   HF SPACES (the app, phase 4)
```

The two machines never talk to each other directly. They talk through git and
through the Hub. That indirection is annoying for about a day and then it is
the thing that lets you lose a machine without losing a week.

## F.2 Starting and ending a session

```bash
# start
just sync          # git pull && just pull && verify checksums
tmux new -s work

# end
git add -A && git commit -m "..." && git push
just push data/cache/<anything new> cache/<anything new>
```

Do this even when the session was short. Especially then, because short
sessions are the ones you forget to close out.

## F.3 Launching something long

```bash
tmux new -s train
just rl-train --episodes 2000 --envs $(nproc) 2>&1 | tee logs/rl_$(date +%s).log
# Ctrl-B then D to detach
# close the browser, go to sleep

# later
tmux attach -t train
tail -f logs/rl_*.log
```

Never run a long job as a foreground process in a browser terminal. The tab
will close, the connection will drop, and you will lose the run.

## F.4 Flipping between CPU and GPU

The Studio keeps its disk when you change machine type, which is the whole
reason this plan works.

```
 1. finish what you are doing, commit, push
 2. flip to a GPU machine
 3. tmux new -s train
 4. just sr-train ...
 5. watch it, or detach and check back
 6. when it finishes: push the checkpoint to HF
 7. flip back to CPU immediately
```

Step 7 is the one people forget. GPU hours spent staring at a text editor are
gone. Set a habit of checking your remaining allowance every time you flip.

## F.5 When Lightning's GPU hours run out

Expect this during the phase 1 lambda sweep. The path is already built if you
did sub-phase 00.5:

```
 1. commit and push. note the SHA.
 2. open the Kaggle runner notebook
 3. set SHA = "<that sha>"
 4. Save & Run All, so it runs headless and does not need your tab open
 5. it builds, trains, and pushes checkpoints to HF on its own
 6. back on Lightning: just pull, carry on
```

The pinned SHA matters. A notebook that clones `main` will silently run
different code than the one you meant to run, and you will not be able to
reproduce the result.

## F.6 Disk and quota hygiene

Rust eats disk. `target/` for a Burn project can reach several gigabytes, and
free-tier disks are not generous.

```bash
cargo clean -p fovea-core     # one crate, keeps the rest of the cache
du -sh target data results    # check before you are forced to
```

Do not `cargo clean` the whole workspace casually. Rebuilding Burn from scratch
costs you ten minutes every time.

Delete `data/raw/` once phases 0 and 1 are done. Nothing after that needs the
JPEGs, and it is 350 MB you can restore in a minute if you ever want it back.

## F.7 The restore test

Once a month, and definitely before you start phase 3, prove you can rebuild:

```bash
# in a fresh directory, or ideally a fresh Studio
git clone git@github.com:you/fovea.git && cd fovea
bash ops/setup_studio.sh
just pull
just al-bench --strategies margin --seeds 1
```

If that produces the same number as before, your recovery path works. If it
does not, find out why now rather than in an emergency. This test has saved
more projects than any amount of careful coding.

## F.8 What to do when a platform changes on you

Free tiers get reduced, renamed and discontinued. Over five months, expect at
least one of the services in this document to change its terms.

Because code lives in git and artifacts live on the Hub, swapping a compute
provider means writing one new runner script. Nothing about the project itself
is coupled to Lightning or Kaggle specifically. Keep it that way: no
platform-specific paths inside `crates/`, all of that confined to `ops/`.
