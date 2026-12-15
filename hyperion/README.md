# Running the LV ellipsoid on Hyperion
 
Hyperion is City's HPC cluster. This guide takes you from nothing to a parameter sweep of
left-ventricular electromechanics simulations: one simulation per core, sixteen at a time.
 
By the end you will have run a single heartbeat simulation, then a sweep in which each
simulation has different ion channel conductances, and produced a table of how those
conductances change the pressure-volume biomarkers.
 
---
 
## 0. Before you start
 
You need a Hyperion account and the Endpoint VPN client installed.
 
Work through sections 1 and 2 once. After that you only ever need sections 1, 5, 6, 7 and 8.
 
---
 
## 1. Logging in
 
Connect to the City VPN with Endpoint first. This is needed even on the City network.
 
Hyperion is reached through a jump host, so put this in `~/.ssh/config` on your own machine,
replacing `abcd123` with your City username in both places:
 
```
Host hyperion
    HostName hyperion.city.ac.uk
    ProxyJump hpc-jump00
    User abcd123
 
Host hpc-jump00
    HostName hpc-jump00.city.ac.uk
    User abcd123
```
 
Then:
 
```bash
ssh hyperion
```
 
If this times out, the VPN is the first thing to check.
 
---
 
## 2. First-time setup
 
### 2a. The proxy
 
Hyperion has no direct internet access. Everything that downloads (git, conda, pip) has to go
through City's proxy, so set that up before anything else:
 
```bash
cat >> ~/.bashrc <<'EOF'
export http_proxy=http://hpc-proxy00.city.ac.uk:3128
export https_proxy=http://hpc-proxy00.city.ac.uk:3128
EOF
source ~/.bashrc
git config --global http.proxy $http_proxy
```
 
### 2b. The code
 
```bash
cd ~
git clone https://github.com/jennyhelyanwe/physcardems.git
cd physcardems
git checkout simcardemsx-backend
```
 
### 2c. Where results go
 
Your home directory has a 100 GB quota, and simulation output fills it faster than you would
think. When the quota runs out, running simulations do not stop politely: they crash partway
through and you lose the work.
 
So send results to scratch instead, which is the large shared filesystem meant for exactly this.
Make `runs` a link to a folder there, once:
 
```bash
mkdir -p ~/sharedscratch/physcardems_runs
ln -s ~/sharedscratch/physcardems_runs ~/physcardems/runs
ls -l ~/physcardems/runs
```
 
The last line should show `runs -> /users/<your username>/sharedscratch/physcardems_runs`. If you
have no `~/sharedscratch`, use `mkdir -p /mnt/scratch/$USER/physcardems_runs` and link to that
instead.
 
Everything after this works exactly as written here. The commands still say `runs/...`, and the
files quietly land on scratch.
 
Scratch is for work in progress, not for keeping things. It is not backed up, and old files may be
cleared without warning. Copy anything you want to keep, such as figures, `results.csv` and
`samples.csv`, back to your own machine.
 
### 2d. The software
 
This installs Miniforge, builds a conda environment with the FEniCSx finite element libraries,
and installs the cardiac simulation packages at the versions everyone else is using. It takes
20 to 40 minutes, most of it conda working out which packages to download. Run it on the login
node, because compute nodes cannot reach the internet.
 
```bash
bash hyperion/install.sh
```
 
It finishes by printing the versions it installed. You should see:
 
```
dolfinx 0.10.0 | scifem 0.20.0 | pulse 0.12.0 | beat 0.10.0 | simcardemsx 0.1.1
```
 
If it stops before that, send the error to your supervisor rather than trying to install things
by hand, because the versions have to match.
 
### 2e. Every time you log in
 
```bash
source ~/physcardems_env.sh
cd ~/physcardems
```
 
Nothing will work without that first line. It is worth getting into the habit.
 
---
 
## 3. What the model is
 
`cases/lv_ellipsoid/` is a human-scale left ventricle shaped as an ellipsoid: a 73 mL cavity with
an 8.7 mm wall, muscle fibres that rotate from +60 degrees at the inner surface to -60 at the
outer, and an electrical activation sequence that spreads from the inner surface. It is a teaching
geometry, simple enough to run on one core but physiologically realistic enough to give sensible
pressures and volumes.
 
Each simulation couples four things: a model of the electrical activity and calcium handling of
every cardiac cell (ToR-ORd), a model of how calcium generates force (Land), the mechanics of the
deforming tissue, and a model of the circulation the ventricle pumps into (a Windkessel).
 
`configs/lv_ellipsoid/baseline.toml` holds every setting, with a comment on each one. Read through
it before you change anything. The settings you are most likely to want are the ion channel
conductances in `[cell.ep_scales]`, the contraction strength `Tref` in `[land.scales]`, and the
passive stiffness `stiffness_scale` in `[mechanics.material]`.
 
---
 
## 4. Your first simulation
 
One heartbeat takes about 45 minutes on one core, so this goes to the queue rather than being run
on the login node.
 
Hyperion is a supercomputer that requires jobs to be submitted to a queue, which it then centrally
manages.
 
```bash
mkdir -p configs/my_runs
cp configs/lv_ellipsoid/baseline.toml configs/my_runs/first_run.toml
# now edit first_run.toml and set t_end_ms = 800.0
```
 
Here's how to submit a job on Hyperion:
 
```bash
sbatch --export=ALL,SCRIPT=scripts/run_em_lvonly.py,CONFIG=configs/my_runs/first_run.toml \
       hyperion/run_em.slurm
```
 
Results go to `runs/lv_ellipsoid/first_run/`:
 
| File | What it is |
|---|---|
| `summary.png` | pressure-volume loop, volume and pressure traces, active tension. Refreshed as the run goes |
| `log.csv` | every quantity at every time step |
| `metrics.json` | end-diastolic and end-systolic volume, ejection fraction, peak pressure |
| `simulation.bp` | the deforming mesh, for ParaView |
 
Copy `summary.png` to your own machine to look at it:
 
```bash
# run this on your own machine, not on Hyperion
rsync -r hyperion:physcardems/runs/lv_ellipsoid/first_run/summary.png .
```
 
---
 
## 5. Sampling: making many simulations at once
 
A sweep varies several parameters at once across many simulations. Rather than stepping each
parameter in turn, which gets expensive quickly, we use Latin hypercube sampling: every sample
takes a different combination, and together they cover the space evenly.
 
Say which parameters to vary, and over what range, in a factors file. This one varies three ion
channel conductances, each from half to twice its default value, spaced logarithmically:
 
```bash
cat > configs/lv_ellipsoid/ion_channel_factors.toml <<'EOF'
[factors]
"cell.ep_scales.GKr_b" = [0.5, 2.0, "log"]
"cell.ep_scales.GNa"   = [0.5, 2.0, "log"]
"cell.ep_scales.PCa_b" = [0.5, 2.0, "log"]
EOF
```
 
`GKr_b` is the rapid delayed rectifier potassium current, which repolarises the cell and sets the
QT interval. `GNa` is the fast sodium current, which drives the upstroke and therefore conduction
speed. `PCa_b` is the L-type calcium current, which brings in the calcium that generates force.
 
Then generate the samples:
 
```bash
python3 scripts/sample_lhs_lv.py configs/lv_ellipsoid/baseline.toml ion_sweep \
    --factors configs/lv_ellipsoid/ion_channel_factors.toml \
    --n 16 --seed 1 --set time.t_end_ms=800
```
 
This writes `runs/ion_sweep/`, containing a `configs/` folder with 16 JSON config files, a
`configs.txt` listing them for the job script, and `samples.csv` recording which sample got which
values. Keep `samples.csv`: it is what you plot your results against.
 
Check one before you submit 16 jobs:
 
```bash
python3 -c "import json; print(json.load(open('runs/ion_sweep/configs/s000.json'))['cell']['ep_scales'])"
```
 
---
 
## 6. Submitting the sweep
 
```bash
sbatch --cpus-per-task=16 --export=ALL,LIST=runs/ion_sweep/configs.txt hyperion/sweep.slurm
```
 
This asks for 16 cores on one node and runs one simulation per core. Expect about an hour for a
one-beat sweep, since all 16 run at the same time.
 
Each sample has different conductances, so each needs its own single-cell model paced to steady
state before the 3D simulation can begin, which produces no output while it happens. And the first
simulation deliberately runs on its own until the finite element code has been compiled, so the
other 15 start five to ten minutes later. The job log says `forms compiled; starting the rest` when
that has happened.
 
---
 
## 7. Tracking a running job
 
```bash
squeue -u $USER
```
 
`ST` is the state: `PD` is pending (waiting for a free node), `R` is running. Once it is running,
the job's own log shows the overall progress:
 
```bash
tail -f runs/_logs/sweep_<jobid>.out
```
 
Press Ctrl-C to stop watching. That does not stop the job. To watch one simulation in detail:
 
```bash
tail -f runs/_logs/runs_ion_sweep_configs_s000.log
```
 
Each line gives the simulated time, the active tension, the cavity volume and pressure, and which
phase of the heartbeat it is in.
 
To cancel a job: `scancel <jobid>`.
 
---
 
## 8. Collecting the results
 
```bash
python3 scripts/collect_lv.py runs/ion_sweep
column -s, -t runs/ion_sweep/results.csv | less -S     # -S stops lines wrapping; q to quit
```
 
`results.csv` has one row per sample with its biomarkers (end-diastolic and end-systolic volume,
stroke volume, ejection fraction, pressures) and, at the end, the Spearman rank correlation between
each conductance and each biomarker. That correlation is the result of the experiment: it tells you
which currents the pump function is sensitive to.
 
This works on a sweep that is still running, using however many samples have finished.
 
Then copy the whole study to your own machine to plot:
 
```bash
# on your own machine
rsync -r hyperion:physcardems/runs/ion_sweep/results.csv hyperion:physcardems/runs/ion_sweep/samples.csv .
```
 
Some samples may not look physiological. A very low `GKr_b` can leave the cell unable to repolarise
properly, which shows up as a very long action potential or an abnormal pressure-volume loop.
 
---
 
## 9. Practical notes
 
**Partitions.** `normal` is the default and allows 3 days. There is also `test` (2 hours, usually
starts sooner), `week` and `month`. Add `--partition=test` to an `sbatch` line for a quick check.
 
**Disk space.** `quota -s` shows your home directory, which should stay small now that results go to
scratch. Check scratch itself with `du -sh ~/sharedscratch/physcardems_runs`. Output adds up, so
delete studies you have finished with: `rm -rf runs/<study>`.
 
**Login nodes are shared.** Short commands are fine there. Anything that takes more than a minute or
two of computing should go through `sbatch`.
 
**A finished sweep is not a successful sweep.** The sweep job reports success as long as the pool
itself ran, even if individual samples failed inside it. Check the per-sample lines in
`runs/_logs/sweep_<jobid>.out`, which give an exit code for each one. A single run submitted with
`run_em.slurm` does report its real exit code.
 
**Picking up where you left off.** Every run saves checkpoints. To continue one, set `from` in the
`[restart]` section of its config to the checkpoint path without its extension.
 
---
 
## 10. Keeping your copy up to date
 
The code changes as we fix things, so pull before you start a new piece of work, and whenever you
are asked to:
 
```bash
cd ~/physcardems
git pull
```
 
Do this on the login node, since it needs the internet through the proxy you set up in 2a.
 
You do not need to reinstall anything afterwards. physcardems was installed in editable mode, so
the new code takes effect the next time you run something. The exception is if you are told that
the package versions have changed, in which case run `bash hyperion/install.sh` again.
 
Your own work is safe. Anything in `configs/my_runs/` and everything under `runs/` is deliberately
kept out of version control, so a pull will not touch it.
 
Two things that go wrong:
 
**"untracked working tree files would be overwritten by merge".** You have a file with the same name
as one that is arriving. Move yours aside, pull, then compare:
 
```bash
mv <the file> <the file>.mine
git pull
diff <the file> <the file>.mine
```
 
**Changes you made to tracked files.** If you have edited something that is under version control,
`git pull` will refuse or try to merge. Put your changes aside, pull, then decide what to do with
them:
 
```bash
git stash
git pull
git stash pop      # brings your changes back, which may then conflict
```
 
If in doubt, ask rather than forcing it. It is easy to lose work here.
 
Avoid pulling while you have a sweep sitting in the queue. The runs start with whatever code is
there at the time, so a pull in between would leave some of your samples run with one version and
some with another.

---
 
## Getting help
 
When something fails, send these three things rather than a description:
 
1. the command you ran
2. the last 30 lines of the relevant log, from `runs/_logs/`
3. the output of `squeue -u $USER` and `sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed`
 