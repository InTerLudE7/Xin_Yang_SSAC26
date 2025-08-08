#!/bin/bash
#SBATCH --partition=general
#SBATCH --job-name=gnn_sanity
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --export=ALL

set -euo pipefail

APPT=/usr/bin/apptainer          # use system apptainer; don't load modules
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export PYTHONNOUSERSITE=1        # keep site-packages clean

# prefer $SCRATCH; fallback to $HOME (keeps venv out of /scratch purge)
SCR="${SCRATCH:-$HOME}"
IMG_DIR="$SCR/containers"
IMG="$IMG_DIR/python_3_10_slim.sif"
VENV_DIR="$SCR/venvs/nba-gnn"
REQ_LOCK="$VENV_DIR/requirements_lock.txt"

mkdir -p "$IMG_DIR" "$VENV_DIR"

echo "[INFO] Threads=$OMP_NUM_THREADS"
echo "[INFO] Image=$IMG"
echo "[INFO] Venv  =$VENV_DIR"

# 0) optional rebuild
if [[ "${REBUILD_ENV:-0}" == "1" ]]; then
  echo "[INFO] REBUILD_ENV=1 -> removing venv..."
  rm -rf "$VENV_DIR"
fi

# 1) pull base Python image once
if [ ! -f "$IMG" ]; then
  echo "[INFO] Pulling docker://python:3.10-slim (one-time)..."
  "$APPT" pull "$IMG" docker://python:3.10-slim
fi

# 2) create venv if missing
if [ ! -f "$VENV_DIR/bin/python" ]; then
  echo "[INFO] Creating venv..."
  "$APPT" exec --bind "$SCR:$SCR" "$IMG" bash -lc "python -m venv $VENV_DIR"
fi

# 3) pinned requirements (NumPy<2 and DGL<2 => no graphbolt)
cat > "$REQ_LOCK" <<'REQ'
--extra-index-url https://download.pytorch.org/whl/cpu

# Core
torch==2.0.1+cpu
numpy==1.26.4
scipy==1.11.4
pydantic>=2,<3

# DGL w/o GraphBolt (no torchdata needed)
dgl==1.1.3

# Data / utils (compatible with numpy 1.26.x)
pandas==2.2.2
pyarrow==16.1.0
pyyaml==6.0.1
scikit-learn==1.5.2
networkx==3.3
tqdm==4.66.4
joblib==1.4.2
psutil==5.9.8
matplotlib==3.9.0
requests==2.32.3
fsspec==2024.6.1
jinja2==3.1.4

# typing helpers for pydantic v2
typing_inspection>=0.4
annotated_types>=0.6
typing_extensions>=4.12.2
REQ

# 4) install idempotently
echo "[INFO] Installing pinned packages (idempotent)..."
"$APPT" exec --bind "$SCR:$SCR" "$IMG" bash -lc "
  set -e
  source $VENV_DIR/bin/activate
  python -V
  pip install --upgrade pip setuptools wheel
  pip install --no-cache-dir -r $REQ_LOCK
"

# 5) verify imports once
echo "[INFO] Verifying imports..."
"$APPT" exec --bind "$SCR:$SCR" "$IMG" bash -lc "
  source $VENV_DIR/bin/activate
  python - <<'PY'
mods = ['torch','dgl','pandas','yaml','pydantic','pyarrow','networkx','sklearn','scipy','numpy']
for m in mods:
    __import__(m)
import numpy, torch
print('[OK] Imports passed:', ', '.join(mods))
print('numpy=', numpy.__version__, ' torch=', torch.__version__)
PY
"

# 6) tiny CPU-only DGL GraphSAGE sanity (no NumPy bridge)
echo "[INFO] Running DGL GraphSAGE sanity..."
"$APPT" exec --bind "$SCR:$SCR" "$IMG" bash -lc "
  source $VENV_DIR/bin/activate
  python - <<'PY'
import time, torch
import torch.nn as nn
import dgl
import dgl.nn as dglnn

torch.set_num_threads(int('${OMP_NUM_THREADS}'))
device = torch.device('cpu')

# Build random edges using *torch* only (avoid .numpy())
n, m = 2000, 10000
src = torch.randint(0, n, (m,), dtype=torch.int64, device=device)
dst = torch.randint(0, n, (m,), dtype=torch.int64, device=device)
g = dgl.graph((src, dst), num_nodes=n, idtype=torch.int64, device=device)
g = dgl.add_self_loop(g)

x = torch.randn(n, 16, device=device)
y = torch.randint(0, 3, (n,), device=device)
train_mask = (torch.rand(n, device=device) < 0.8)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.s1 = dglnn.SAGEConv(16, 64, 'mean')
        self.s2 = dglnn.SAGEConv(64, 3, 'mean')
    def forward(self, g, x):
        x = torch.relu(self.s1(g, x))
        return self.s2(g, x)

model = Net().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
crit = nn.CrossEntropyLoss()

t0 = time.time()
for epoch in range(1, 6):
    model.train(); opt.zero_grad()
    out = model(g, x)
    loss = crit(out[train_mask], y[train_mask])
    loss.backward(); opt.step()
    with torch.no_grad():
        pred = out.argmax(dim=-1)
        acc = (pred[~train_mask]==y[~train_mask]).float().mean().item()
    print(f'epoch {epoch:02d}  loss={loss.item():.4f}  val_acc={acc:.3f}')
print(f'[OK] Sanity done in {time.time()-t0:.1f}s')
PY
"

echo "[OK] Job finished."

