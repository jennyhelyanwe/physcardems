# Getting started on Hyperion: many simulations at once
 
This tutorial takes you from an empty account on City's HPC cluster to a parameter sweep: sixteen
heart simulations running side by side, each with different ion channel conductances, and a table
of how those conductances change the pump function.
 
It is the companion to [`getting_started.md`](getting_started.md), which runs one simulation on
your own laptop with Docker. The model, the configs and the scripts are the same. What changes is
the machine and the scale.
 
| | Your laptop | Hyperion |
|---|---|---|
| Software | Docker container | conda environment |
| Starting a simulation | `python3 scripts/...`, and the window has to stay open | `sbatch`, and it runs whether you are logged in or not |
| How many at once | one | as many as you ask for cores, typically 16 |
| Where results go | `runs/` on your disk | `runs/`, which points at scratch |
 
Allow about an hour for steps 1 to 3, which you do once, and then an hour for your first
simulation.
 
You need a Hyperion account and the Endpoint VPN client. Steps 1 to 3 are one-off. After that you
only need steps 1, 6, 7 and 8.
 
---
 
## Step 1: log in
 
Connect to the City VPN with Endpoint first. This is needed even when you are on the City network.
 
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
 
Everything from here on is typed on Hyperion, not on your own machine, unless a command says
otherwise.
 
---
 
## Step 2: get the code
 
Hyperion has no direct internet access. Anything that downloads, which means git, conda and pip,
has to go through City's proxy. Set that up first, or the next command will simply hang:
 
```bash
cat >> ~/.bashrc <<'EOF'
export http_proxy=http://hpc-proxy00.city.ac.uk:3128
export https_proxy=http://hpc-proxy00.city.ac.uk:3128
EOF
source ~/.bashrc
git config --global http.proxy $http_proxy
```
 
Then:
 
```bash
cd ~
git clone https://github.com/jennyhelyanwe/physcardems.git
cd physcardems
```
 
---
 
## Step 3: install the software, and say where results go
 
### Where results go
 
Your home directory has a 100 GB quota, and simulation output fills it faster than you would
think. When the quota runs out, running simulations do not stop politely: they crash partway
through, and you lose the work.
 
So send results to scratch, the large shared filesystem meant for exactly this. Make `runs` a link
to a folder there, once:
 
```bash
mkdir -p ~/sharedscratch/physcardems_runs
ln -s ~/sharedscratch/physcardems_runs ~/physcardems/runs
ls -l ~/physcardems/runs
```
 
The last line should show `runs -> /users/<your username>/sharedscratch/physcardems_runs`. If you
have no `~/sharedscratch`, use `mkdir -p /mnt/scratch/$USER/physcardems_runs` and link to that
instead.
 
Every command in this guide still says `runs/...`, and the files quietly land on scratch.
 
Scratch is for work in progress, not for keeping things. It is not backed up and old files may be
cleared, so copy anything you want to keep back to your own machine.
 
### The software
 
This installs Miniforge, builds a conda environment with the FEniCSx finite element libraries, and
installs the cardiac simulation packages at the versions everyone else is using. It takes 20 to 40
minutes, most of it conda working out what to download. Run it on the login node, because compute
nodes cannot reach the internet.
 
```bash
bash hyperion/install.sh
```
 
It finishes by printing the versions it installed:
 
```
dolfinx 0.10.0 | scifem 0.20.0 | pulse 0.12.0 | beat 0.10.0 | simcardemsx 0.1.1
```
 
If it stops before that, send the error to your supervisor rather than installing things by hand,
because the versions have to match.
 
### Every time you log in
 
```bash
source ~/physcardems_env.sh
cd ~/physcardems
```
 
Nothing works without that first line. It is worth getting into the habit.
 
---
 
## Step 4: your first simulation
 
Hyperion is shared between everyone at City, so you do not run simulations directly. You submit
them to a queue, and the cluster finds a free core and runs them for you. This means you can log
out and come back later.
 
`configs/lv_ellipsoid/baseline.toml` holds every setting, with a comment on each one. Read through
it before changing anything, and read
[`cases/lv_ellipsoid/README.md`](../cases/lv_ellipsoid/README.md) to understand what the model is
and what each parameter does.
 
Copy it, so the original stays as a reference:
 
```bash
mkdir -p configs/my_runs
cp configs/lv_ellipsoid/baseline.toml configs/my_runs/first_run.toml
```
 
In `first_run.toml`, set `t_end_ms = 800.0`, which simulates one heartbeat instead of two. Then
submit it:
 
```bash
sbatch --export=ALL,SCRIPT=scripts/run_em_lvonly.py,CONFIG=configs/my_runs/first_run.toml \
       hyperion/run_em.slurm
```
 
That prints a job number. One beat takes about 45 minutes on one core. To see how it is getting on:
 
```bash
squeue -u $USER
```
 
`ST` is the state: `PD` means pending, waiting for a free core, and `R` means running. To watch the
simulation itself, with the job number from `squeue`:
 
```bash
tail -f runs/_logs/physcardems_<jobid>.out
```
 
Each line gives the simulated time, the active tension, the cavity volume and pressure, and which
phase of the heartbeat it is in. Press Ctrl-C to stop watching, which does not stop the job. To
cancel a job, `scancel <jobid>`.
 
---
 
## Step 5: look at the results
 
Results go to `runs/lv_ellipsoid/first_run/`:
 
| File | What it is |
|---|---|
| `summary.png` | pressure-volume loop, volume and pressure traces, active tension. Refreshed as the run goes |
| `log.csv` | every quantity at every time step |
| `metrics.json` | end-diastolic and end-systolic volume, ejection fraction, peak pressure |
| `simulation.bp` | the deforming mesh, for ParaView |
 
Copy them to your own machine to look at them. Run this on your own machine, not on Hyperion:
 
```bash
rsync -r hyperion:physcardems/runs/lv_ellipsoid/first_run/summary.png .
```
 
A healthy left ventricle ejects between about 55 and 70% of its volume with each beat. Check
`metrics.json` and see where yours sits.
 
---
 
## Step 6: a parameter sweep
 
Changing one parameter at a time gets expensive quickly, and it misses the way parameters interact.
Instead we vary several at once across many simulations, using Latin hypercube sampling: each
simulation gets a different combination, and together they cover the space evenly.
 
Say what to vary, and over what range, in a factors file. This one varies three ion channel
conductances, each from half to twice its default, spaced logarithmically:
 
```bash
cat > configs/lv_ellipsoid/ion_channel_factors.toml <<'EOF'
[factors]
"cell.ep_scales.GKr_b" = [0.5, 2.0, "log"]
"cell.ep_scales.GNa"   = [0.5, 2.0, "log"]
"cell.ep_scales.PCa_b" = [0.5, 2.0, "log"]
EOF
```
 
`GKr_b` is the rapid delayed rectifier potassium current, which repolarises the cell and sets the
QT interval. `GNa` is the fast sodium current, which drives the upstroke and so the conduction
speed. `PCa_b` is the L-type calcium current, which brings in the calcium that generates force.
 
Generate the samples:
 
```bash
python3 scripts/sample_lhs_lv.py configs/lv_ellipsoid/baseline.toml ion_sweep \
    --factors configs/lv_ellipsoid/ion_channel_factors.toml \
    --n 16 --seed 1 --set time.t_end_ms=800
```
 
This writes `runs/ion_sweep/`, holding a `configs/` folder with 16 config files, a `configs.txt`
listing them for the job script, and `samples.csv` recording which sample got which values. Keep
`samples.csv`: it is what you plot your results against.
 
Look at one before submitting sixteen jobs:
 
```bash
python3 -c "import json; print(json.load(open('runs/ion_sweep/configs/s000.json'))['cell']['ep_scales'])"
```
 
Before you submit, write down what you expect each current to do to the ejection fraction, and why.
 
---
 
## Step 7: submit and track the sweep
 
```bash
sbatch --cpus-per-task=16 --export=ALL,LIST=runs/ion_sweep/configs.txt hyperion/sweep.slurm
```
 
This asks for 16 cores on one node and runs one simulation per core. Expect about an hour, since
all 16 run at the same time.
 
```bash
squeue -u $USER
tail -f runs/_logs/sweep_<jobid>.out
```
 
Two things look wrong at the start and are not. Each sample has different conductances, so each
needs its own single-cell model paced to steady state before the 3D simulation can begin, which
produces no output while it happens. And the first simulation deliberately runs on its own until
the finite element code has been compiled, so the other 15 start five to ten minutes later. The log
says `forms compiled; starting the rest` when that has happened.
 
To watch one simulation in detail:
 
```bash
tail -f runs/_logs/runs_ion_sweep_configs_s000.log
```
 
To check they are all progressing rather than one having died quietly:
 
```bash
for f in runs/_logs/runs_ion_sweep_configs_s*.log; do
  printf "%s %s\n" "$(basename $f .log | sed 's/.*_//')" "$(grep -c 'INFO:em:t=' $f)"
done
```
 
That prints a step count per sample. They should all be climbing together.
 
---
 
## Step 8: collect the results
 
```bash
python3 scripts/collect_lv.py runs/ion_sweep
column -s, -t runs/ion_sweep/results.csv | less -S     # -S stops lines wrapping; q to quit
```
 
`results.csv` has one row per sample with its biomarkers, and at the end the Spearman rank
correlation between each conductance and each biomarker. That correlation is the result of the
experiment: it tells you which currents the pump function is sensitive to, and which barely matter.
 
This works on a sweep that is still running, using however many samples have finished so far.
 
Copy it to your own machine to plot. On your own machine:
 
```bash
rsync -r hyperion:physcardems/runs/ion_sweep/results.csv hyperion:physcardems/runs/ion_sweep/samples.csv .
```
 
Some samples will not look physiological. A very low `GKr_b` can leave the cell unable to
repolarise properly, which shows up as a very long action potential or a strange pressure-volume
loop. Work out which ones, and why, before you draw conclusions from the correlations.
 
---
 
## Getting updates
 
When you are told the code has been updated, on Hyperion, in the `physcardems` folder:
 
```bash
git pull
```
 
Do this on the login node, since it needs the proxy from step 2. You do not need to reinstall
anything, because physcardems is installed in editable mode and the new code takes effect the next
time you run something. The exception is a change to the package versions, which you will be told
about, and which means running `bash hyperion/install.sh` again.
 
Your own configs in `configs/my_runs/` and everything under `runs/` are left alone by a pull.
 
Avoid pulling while a sweep is sitting in the queue. Runs start with whatever code is there at the
time, so some of your samples would use one version and some another.
 
---
 
## Troubleshooting
 
| Problem | Fix |
|---|---|
| `ssh hyperion` times out | The VPN is not connected. Open Endpoint and try again, even on the City network. |
| `git clone`, conda or pip hangs and never finishes | The proxy is not set. Run `echo $https_proxy`. If it is empty, redo step 2 and open a new terminal. |
| `ModuleNotFoundError: No module named 'physcardems'` (or `pulse`, `dolfinx`) | You forgot `source ~/physcardems_env.sh` in this terminal. |
| `sbatch: command not found` | You are on your own machine, not on Hyperion. |
| Your job stays `PD` for a long time | It is waiting for free cores. `squeue -u $USER` shows the reason in the last column. Asking for fewer cores, or `--partition=test` for short jobs, usually starts sooner. |
| `Disk quota exceeded`, or runs crash partway through | Results are going to your home directory. Check with `ls -l ~/physcardems/runs` that it is a link to scratch, and redo step 3 if it is not. |
| `git pull` says *untracked working tree files would be overwritten* | You have a file with the same name as one arriving. Move yours aside with `mv <file> <file>.mine`, pull, then compare. |
| `git pull` says *your local changes would be overwritten* | You edited a file belonging to the repository. Run `git stash`, then `git pull`. Next time make your changes in copies in `configs/my_runs/`. |
| The sweep job finished but some samples have no results | A sweep reports success as long as the pool ran. Check the per-sample exit codes in `runs/_logs/sweep_<jobid>.out`, then read that sample's own log. |
 
If you are still stuck, send:
 
1. the exact command you ran,
2. the last 30 lines of the relevant log, from `runs/_logs/`,
3. the output of `squeue -u $USER` and `sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed`.
 