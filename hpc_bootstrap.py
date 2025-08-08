#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hpc_bootstrap.py

What this does:
  - Diagnose the node (CPU, memory, SLURM, tool availability).
  - Write environment files for a CPU-only deep learning stack (PyTorch + either PyG or DGL).
  - Optionally create the conda env.
  - Emit a SLURM submit script template.
  - Run a tiny CPU-only GNN training to verify the queue + environment.

Typical usage (login node):
  python hpc_bootstrap.py --diagnose
  python hpc_bootstrap.py --write-env --framework dgl --env-name nba-gnn
  conda env create -f environment.yml
  python hpc_bootstrap.py --emit-sbatch --framework dgl --env-name nba-gnn
  sbatch submit_cpu.sbatch

Notes:
  - framework: "dgl" (safest on CPU) or "pyg".
  - If your cluster has no conda, use venv:
      python -m venv ~/.venvs/nba-gnn && source ~/.venvs/nba-gnn/bin/activate
      pip install -r requirements.txt
"""

import argparse
import os
import sys
import shutil
import subprocess
import time
from pathlib import Path

def run(cmd, check=False):
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, check=check)
        return res.stdout.strip()
    except Exception as e:
        return f"[ERR] {e}"

def diagnose():
    print("=== HPC DIAGNOSTICS ===")
    print(f"Python: {sys.executable}  {sys.version.split()[0]}")
    print(run(["uname", "-a"]))
    print("\n-- CPU --")
    out = run(["lscpu"])
    print(out if out and not out.startswith("[ERR]") else f"cpus (os.cpu_count) = {os.cpu_count()}")
    print("\n-- MEM --")
    if Path("/proc/meminfo").exists():
        print("\n".join(Path("/proc/meminfo").read_text().splitlines()[:10]))
    else:
        print(run(["free", "-h"]))
    print("\n-- SLURM --")
    print(run(["sinfo", "-o", "%P %D %C %m", "-h"]))
    print("\n-- TOOLS --")
    for t in ["conda", "mamba", "pip", "nvidia-smi", "singularity", "apptainer", "gcc", "git"]:
        path = shutil.which(t)
        print(f"{t:12s}: {path or 'NOT FOUND'}")
    print("\n-- ENV VARS --")
    for k in ["SLURM_JOB_ID", "SLURM_CPUS_PER_TASK", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
        if k in os.environ:
            print(f"{k}={os.environ[k]}")
    print("\n[OK] Diagnose complete.")

ENV_YAML_PYG = """\
name: {env_name}
channels:
  - pytorch
  - conda-forge
dependencies:
  - python=3.10
  - pip
  - pytorch
  - torchvision
  - torchaudio
  - cpuonly
  - numpy
  - scipy
  - pandas
  - scikit-learn
  - networkx
  - pyyaml
  - tqdm
  - joblib
  - psutil
  - matplotlib
  - pyarrow
  - pip:
      - torch-geometric
"""

ENV_YAML_DGL = """\
name: {env_name}
channels:
  - pytorch
  - conda-forge
dependencies:
  - python=3.10
  - pip
  - pytorch
  - torchvision
  - torchaudio
  - cpuonly
  - numpy
  - scipy
  - pandas
  - scikit-learn
  - networkx
  - pyyaml
  - tqdm
  - joblib
  - psutil
  - matplotlib
  - pyarrow
  - pip:
      - dgl==2.1.0
"""

REQ_TXT_COMMON = """\
numpy
scipy
pandas
scikit-learn
networkx
pyyaml
tqdm
joblib
psutil
matplotlib
pyarrow
"""

REQ_TXT_PYG = REQ_TXT_COMMON + """\
--index-url https://download.pytorch.org/whl/cpu
torch
torchvision
torchaudio
torch-geometric
"""

REQ_TXT_DGL = REQ_TXT_COMMON + """\
--index-url https://download.pytorch.org/whl/cpu
torch
torchvision
torchaudio
dgl==2.1.0
"""

SBATCH_TEMPLATE = """\
#!/bin/bash
#SBATCH -J nba-gnn-sanity
#SBATCH -N 1
#SBATCH -c {cpus}
#SBATCH --mem={mem_gb}G
#SBATCH -t {hours}:00:00
#SBATCH -p {partition}
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Load your site-specific module if needed (adjust/remove as appropriate):
module load anaconda || module load miniconda || true
source activate {env_name} || conda activate {env_name}

export OMP_NUM_THREADS=${{SLURM_CPUS_PER_TASK:-{cpus}}}
export MKL_NUM_THREADS=$OMP_NUM_THREADS

echo "[INFO] Python: $(which python)"
python -V

# 1) Node diagnostics
python hpc_bootstrap.py --diagnose

# 2) Tiny CPU-only GNN training (sanity check)
python hpc_bootstrap.py --sanity-train --framework {framework} --threads $OMP_NUM_THREADS
"""

def write_env_files(env_name, framework):
    yml = ENV_YAML_PYG if framework == "pyg" else ENV_YAML_DGL
    req = REQ_TXT_PYG if framework == "pyg" else REQ_TXT_DGL
    Path("environment.yml").write_text(yml.format(env_name=env_name))
    Path("requirements.txt").write_text(req)
    print("[OK] Wrote environment.yml and requirements.txt")

def create_conda():
    if not shutil.which("conda"):
        print("[ERR] conda not found. Please create env manually or use venv.", file=sys.stderr)
        sys.exit(1)
    print("[INFO] Creating conda env (this can take several minutes)...")
    cmd = ["conda", "env", "create", "-f", "environment.yml"]
    print("$ " + " ".join(cmd))
    print(run(cmd))

def emit_sbatch(env_name, framework, cpus, mem_gb, hours, partition):
    Path("logs").mkdir(exist_ok=True)
    content = SBATCH_TEMPLATE.format(env_name=env_name, framework=framework,
                                     cpus=cpus, mem_gb=mem_gb, hours=hours,
                                     partition=partition)
    Path("submit_cpu.sbatch").write_text(content)
    print("[OK] Wrote submit_cpu.sbatch")
    print("Submit with: sbatch submit_cpu.sbatch")

def sanity_train(framework, threads):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    import torch
    torch.set_num_threads(threads)
    device = torch.device("cpu")
    print(f"[INFO] Using framework={framework}, threads={threads}")

    if framework == "pyg":
        try:
            from torch_geometric.data import Data
            from torch_geometric.nn import SAGEConv
            from torch_geometric.utils import erdos_renyi_graph
        except Exception as e:
            print(f"[ERR] PyG not available: {e}", file=sys.stderr)
            sys.exit(1)

        torch.manual_seed(0)
        n = 2000
        p = 0.0025
        edge_index = erdos_renyi_graph(n, p)
        x = torch.randn(n, 16)
        y = torch.randint(0, 3, (n,))
        train_mask = torch.rand(n) < 0.8
        data = Data(x=x, edge_index=edge_index, y=y, train_mask=train_mask)

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = SAGEConv(16, 64)
                self.conv2 = SAGEConv(64, 3)
            def forward(self, x, edge_index):
                x = torch.relu(self.conv1(x, edge_index))
                return self.conv2(x, edge_index)

        model = Net().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        crit = torch.nn.CrossEntropyLoss()
        t0 = time.time()
        for epoch in range(1, 6):
            model.train()
            opt.zero_grad()
            out = model(data.x, data.edge_index)
            loss = crit(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            opt.step()
            with torch.no_grad():
                pred = out.argmax(dim=-1)
                acc = (pred[~data.train_mask] == data.y[~data.train_mask]).float().mean().item()
            print(f"epoch {epoch:02d}  loss={loss.item():.4f}  val_acc={acc:.3f}")
        print(f"[OK] Sanity train done in {time.time()-t0:.1f}s")

    else:
        try:
            import dgl
            import torch.nn as nn
            import dgl.nn as dglnn
        except Exception as e:
            print(f"[ERR] DGL not available: {e}", file=sys.stderr)
            sys.exit(1)

        torch.manual_seed(0)
        n = 2000
        m = 10000
        g = dgl.rand_graph(n, m).to(device)
        g = dgl.add_self_loop(g)
        x = torch.randn(n, 16)
        y = torch.randint(0, 3, (n,))
        train_mask = (torch.rand(n) < 0.8)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.sage1 = dglnn.SAGEConv(16, 64, "mean")
                self.sage2 = dglnn.SAGEConv(64, 3, "mean")
            def forward(self, g, x):
                x = torch.relu(self.sage1(g, x))
                return self.sage2(g, x)

        model = Net().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        crit = torch.nn.CrossEntropyLoss()
        t0 = time.time()
        for epoch in range(1, 6):
            model.train()
            opt.zero_grad()
            out = model(g, x)
            loss = crit(out[train_mask], y[train_mask])
            loss.backward()
            opt.step()
            with torch.no_grad():
                pred = out.argmax(dim=-1)
                acc = (pred[~train_mask] == y[~train_mask]).float().mean().item()
            print(f"epoch {epoch:02d}  loss={loss.item():.4f}  val_acc={acc:.3f}")
        print(f"[OK] Sanity train done in {time.time()-t0:.1f}s")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnose", action="store_true", help="print HPC diagnostics")
    ap.add_argument("--write-env", action="store_true", help="write environment.yml and requirements.txt")
    ap.add_argument("--create-conda", action="store_true", help="conda env create -f environment.yml")
    ap.add_argument("--emit-sbatch", action="store_true", help="write submit_cpu.sbatch")
    ap.add_argument("--sanity-train", action="store_true", help="run a tiny CPU-only GNN training")
    ap.add_argument("--framework", choices=["pyg", "dgl"], default="dgl")
    ap.add_argument("--env-name", default="nba-gnn")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2)//2))
    ap.add_argument("--cpus", type=int, default=32)
    ap.add_argument("--mem-gb", type=int, default=64)
    ap.add_argument("--hours", type=int, default=2)
    ap.add_argument("--partition", default="cpu")
    args = ap.parse_args()

    if args.diagnose:
        diagnose()
    if args.write_env:
        write_env_files(args.env_name, args.framework)
    if args.create_conda:
        create_conda()
    if args.emit_sbatch:
        emit_sbatch(args.env_name, args.framework, args.cpus, args.mem_gb, args.hours, args.partition)
    if args.sanity_train:
        sanity_train(args.framework, args.threads)

    if not any([args.diagnose, args.write_env, args.create_conda, args.emit_sbatch, args.sanity_train]):
        print("Nothing to do. Use -h for help.")

if __name__ == "__main__":
    main()
