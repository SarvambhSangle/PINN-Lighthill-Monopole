"""
Resume training Helmholtz PINN for +20,000 iterations and produce plots.

Loads (first match):
  - pinn_moopole_adam.pt
  - pinn_monopole_adam.pt
  - helmholtz_pinn.pt
Handles either a raw state_dict or a dict checkpoint with optimizer/scheduler.

Outputs (resumed):
  - helmholtz_field_resumed.png
  - helmholtz_pinn_vs_hankel_slice_resumed.png
  - helmholtz_loss_resumed.png
  - helmholtz_pinn_resumed.pt
"""

import os, math, time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.special import hankel2

# --------------------------
# Device & seeds
# --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
torch.manual_seed(1234)
if device.type == "cuda":
    torch.cuda.manual_seed_all(1234)

# --------------------------
# Physics (keep exactly as your current run)
# --------------------------
c = 1.0
omega = 16.0 * math.pi
k = omega / c
A = 0.001
x0, y0 = 0.5, 0.5       # keep center as in your saved model
sigma = 0.10

# --------------------------
# Domain + sponge + source (same as your script)
# --------------------------
def sponge_weight(xy):  # xy in [0,1]^2
    d = 0.12
    x = xy[:, 0:1]; y = xy[:, 1:2]
    sx = (1 - torch.exp(-((x/d)**2))) * (1 - torch.exp(-(((1-x)/d)**2)))
    sy = (1 - torch.exp(-((y/d)**2))) * (1 - torch.exp(-(((1-y)/d)**2)))
    return torch.clip(sx * sy, 0, 1)

def source_hat(xy):     # returns (ReS, ImS)
    r2 = (xy[:, 0:1]-x0)**2 + (xy[:, 1:2]-y0)**2
    G = torch.exp(-r2 / (2.0*sigma*sigma))
    return torch.zeros_like(G), (omega * A) * G

# --------------------------
# Network: (x,y)->(ReP, ImP)  (same width/depth as your current run)
# --------------------------
class FNN(nn.Module):
    def __init__(self, widths):
        super().__init__()
        layers = []
        for i in range(len(widths)-2):
            layers += [nn.Linear(widths[i], widths[i+1]), nn.Tanh()]
        layers += [nn.Linear(widths[-2], widths[-1])]
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
    def forward(self, x):
        return self.net(x)

model = FNN([2, 100, 100, 100, 100, 100, 2]).to(device)

# --------------------------
# Autograd helpers
# --------------------------
def grad_u(u, x):
    return torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]

def laplacian(u, x):
    gu = grad_u(u, x)
    u_x = gu[:, 0:1]; u_y = gu[:, 1:2]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0][:, 0:1]
    u_yy = torch.autograd.grad(u_y, x, torch.ones_like(u_y), create_graph=True)[0][:, 1:2]
    return u_xx + u_yy

# --------------------------
# Sampling (same as your script)
# --------------------------
def sample_domain(N):
    return np.random.rand(N, 2).astype(np.float32)

def sample_boundary(N):
    s = np.random.randint(0, 4, size=(N,))
    xy = np.zeros((N, 2), dtype=np.float32)
    idx = (s==0); xy[idx,0]=0.0; xy[idx,1]=np.random.rand(np.sum(idx))
    idx = (s==1); xy[idx,0]=1.0; xy[idx,1]=np.random.rand(np.sum(idx))
    idx = (s==2); xy[idx,0]=np.random.rand(np.sum(idx)); xy[idx,1]=0.0
    idx = (s==3); xy[idx,0]=np.random.rand(np.sum(idx)); xy[idx,1]=1.0
    n = np.zeros_like(xy)
    n[s==0] = np.array([[-1.0,  0.0]])
    n[s==1] = np.array([[ 1.0,  0.0]])
    n[s==2] = np.array([[ 0.0, -1.0]])
    n[s==3] = np.array([[ 0.0,  1.0]])
    return xy, n.astype(np.float32)

Nd, Nb = 30000, 6000
batch_size = 8192

XY_d = torch.from_numpy(sample_domain(Nd)).float().to(device)
XY_b, N_b = sample_boundary(Nb)
XY_b = torch.from_numpy(XY_b).float().to(device)
N_b = torch.from_numpy(N_b).float().to(device)

# --------------------------
# Residuals (same as your script)
# --------------------------
def pde_residual(xy):
    xy = xy.requires_grad_(True)
    out = model(xy)
    ReP, ImP = out[:,0:1], out[:,1:2]
    ReL, ImL = laplacian(ReP, xy), laplacian(ImP, xy)
    ReS, ImS = source_hat(xy); ReS, ImS = ReS.to(device), ImS.to(device)
    ReR = ReL - k*k*ReP - ReS
    ImR = ImL - k*k*ImP - ImS
    sp = sponge_weight(xy)
    return (sp * ReR)**2 + (sp * ImR)**2

def bc_residual(xy, n):
    xy = xy.requires_grad_(True)
    out = model(xy)
    ReP, ImP = out[:,0:1], out[:,1:2]
    gRe = grad_u(ReP, xy); gIm = grad_u(ImP, xy)
    dnRe = (gRe * n).sum(dim=1, keepdim=True)
    dnIm = (gIm * n).sum(dim=1, keepdim=True)
    # Sommerfeld: ∂P/∂n - i k P = 0  →  Re: dnRe + k*ImP = 0,  Im: dnIm - k*ReP = 0
    ReR = dnRe + k * ImP
    ImR = dnIm - k * ReP
    return ReR**2 + ImR**2

# --------------------------
# Optimizer / scheduler
# --------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10000, 17000], gamma=0.3)  # for +20k iters

# --------------------------
# Load checkpoint (supports raw state_dict or dict)
# --------------------------
candidates = ["pinn_moopole_adam.pt", "pinn_monopole_adam.pt", "helmholtz_pinn.pt"]
loaded = False
for ckpt_path in candidates:
    if os.path.exists(ckpt_path):
        try:
            ckpt = torch.load(ckpt_path, map_location=device)
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                model.load_state_dict(ckpt["model_state_dict"])
                if "optimizer_state_dict" in ckpt:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                print(f"Loaded checkpoint dict from: {ckpt_path}")
            else:
                model.load_state_dict(ckpt)
                print(f"Loaded raw state_dict from: {ckpt_path}")
            loaded = True
            break
        except Exception as e:
            print(f"Failed to load {ckpt_path}: {e}")
if not loaded:
    print("WARNING: No checkpoint found. Training will proceed from random init.")

# --------------------------
# Resume training (+20,000 iters)
# --------------------------
extra_iters = 20000
print_every = 500
loss_hist = []
print(f"Resuming training for +{extra_iters} iterations…")
start = time.time()

for it in range(1, extra_iters+1):
    optimizer.zero_grad()
    # PDE minibatch
    idx = np.random.choice(Nd, size=min(batch_size, Nd), replace=False)
    pde_loss = pde_residual(XY_d[idx]).mean()
    # BC loss
    bc_loss = bc_residual(XY_b, N_b).mean()
    # Combine
    loss = 5.0 * pde_loss + 1.0 * bc_loss
    loss.backward()
    optimizer.step()
    scheduler.step()
    loss_hist.append(loss.item())
    if it % print_every == 0 or it == 1:
        elapsed = (time.time() - start)/60
        print(f"[{it:5d}] loss={loss.item():.3e} | pde={pde_loss.item():.3e} | bc={bc_loss.item():.3e} | {elapsed:.1f} min")

# Save resumed model
torch.save({"model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict()}, "helmholtz_pinn_resumed.pt")
print("Saved: helmholtz_pinn_resumed.pt")

# --------------------------
# Save loss curve
# --------------------------
plt.figure(figsize=(6,4))
plt.semilogy(np.maximum(np.array(loss_hist), 1e-16))
plt.xlabel("Iteration (+resume)"); plt.ylabel("Loss (log)")
plt.grid(True); plt.tight_layout()
plt.savefig("helmholtz_loss_resumed.png", dpi=160)
print("Saved: helmholtz_loss_resumed.png")

# --------------------------
# Field plot |P|(x,y) after resume
# --------------------------
nx = ny = 220
xs = np.linspace(0,1,nx); ys = np.linspace(0,1,ny)
Xg, Yg = np.meshgrid(xs, ys)
xy = np.stack([Xg.ravel(), Yg.ravel()], axis=-1).astype(np.float32)
xy_t = torch.from_numpy(xy).float().to(device)
with torch.no_grad():
    out = model(xy_t).cpu().numpy()
ReP = out[:,0].reshape(ny, nx)
ImP = out[:,1].reshape(ny, nx)
mag = np.sqrt(ReP**2 + ImP**2)

plt.figure(figsize=(7,6.5))
plt.pcolormesh(Xg, Yg, mag, cmap="RdYlBu", shading="auto")
plt.plot([x0],[y0],'r*',ms=12,label="Monopole")
plt.colorbar(label="|P| (Helmholtz)")
plt.gca().set_aspect('equal','box')
plt.xlabel("x"); plt.ylabel("y"); plt.title("Helmholtz PINN (resumed): |P|")
plt.legend(); plt.tight_layout()
plt.savefig("helmholtz_field_resumed.png", dpi=220)
print("Saved: helmholtz_field_resumed.png")

# --------------------------
# Slice comparison after resume
# --------------------------
xs_line = np.linspace(0.02, 0.98, 500)
ys_line = np.full_like(xs_line, 0.5)
xy_line = np.stack([xs_line, ys_line], axis=-1).astype(np.float32)
xy_line_t = torch.from_numpy(xy_line).float().to(device)
with torch.no_grad():
    out_line = model(xy_line_t).cpu().numpy()
p_line = out_line[:,0] + 1j*out_line[:,1]
p_line_real = np.real(p_line)

r = np.sqrt((xs_line - x0)**2 + (ys_line - y0)**2)
r[r==0] = 1e-8
G_h = (1j/4) * hankel2(0, k*r)
analytic = np.real(G_h)
scale = np.dot(p_line_real, analytic) / (np.dot(analytic, analytic) + 1e-16)
analytic_scaled = scale * analytic

plt.figure(figsize=(8,4))
plt.plot(xs_line, p_line_real, label="PINN (Re P)", lw=2)
plt.plot(xs_line, analytic_scaled, "--", label="Analytic Hankel (scaled)", lw=2)
plt.xlabel("x  (y=0.5)"); plt.ylabel("pressure (arb.)")
plt.title("Helmholtz PINN vs Analytic (resumed, slice)")
plt.legend(); plt.tight_layout()
plt.savefig("helmholtz_pinn_vs_hankel_slice_resumed.png", dpi=180)
print("Saved: helmholtz_pinn_vs_hankel_slice_resumed.png")
