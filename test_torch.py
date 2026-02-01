"""
PyTorch PINN: Lighthill-analogy monopole (GPU-ready)

Outputs:
  - pinn_monopole_pytorch_circular.png
  - loss_history_pytorch.png
  - optional: pinn_vs_analytic_slice.png (requires scipy)
  - checkpoint: pinn_monopole_model.pt
"""

import os
import time
import math
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# Device + reproducibility
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
torch.manual_seed(1234)
if device.type == "cuda":
    torch.cuda.manual_seed_all(1234)

# ----------------------------
# Problem constants (paper-like)
# ----------------------------
c = 1.0
A = 0.001                 # SOURCE_AMPLITUDE like paper
omega = 16.0 * np.pi      # SOURCE_OMEGA
src_x, src_y = 0.5, 0.5
sigma = 0.15              # wider Gaussian
TMAX = 0.5

# ----------------------------
# Normalization helpers
# Map x,y in [0,1] -> [-1,1]; t in [0,TMAX] -> [-1,1]
# ----------------------------
def normalize_xy_t(xy_t):
    # input numpy array shape (N,3)
    X = np.empty_like(xy_t, dtype=np.float32)
    X[:, 0] = 2.0 * xy_t[:, 0] - 1.0
    X[:, 1] = 2.0 * xy_t[:, 1] - 1.0
    X[:, 2] = 2.0 * xy_t[:, 2] / TMAX - 1.0
    return X

def to_tensor(x):
    return torch.from_numpy(x).float().to(device)

# ----------------------------
# Envelope (Eq. 27 in paper)
# E(t) = 0.5*(1 - cos(omega * t / 2)) for t <= 2*pi/omega else 1
# We'll implement both numpy and torch versions
# ----------------------------
cutoff = 2.0 * math.pi / omega

def envelope_np(t):
    return np.where(t <= cutoff, 0.5 * (1.0 - np.cos(omega * t / 2.0)), 1.0)

def envelope_torch(t):
    return torch.where(t <= cutoff, 0.5 * (1.0 - torch.cos(omega * t / 2.0)), torch.ones_like(t))

# ----------------------------
# Neural network (FNN)
# ----------------------------
class FNN(nn.Module):
    def __init__(self, layers):
        super().__init__()
        nets = []
        for i in range(len(layers)-1):
            nets.append(nn.Linear(layers[i], layers[i+1]))
            if i < len(layers)-2:
                nets.append(nn.Tanh())
        self.net = nn.Sequential(*nets)
        # Xavier init
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)

# ----------------------------
# PDE / residual helpers (PyTorch autograd)
# ----------------------------
def d2_dt2(p, x):
    # p: (N,1), x: (N,3) with grad enabled
    grad_p = torch.autograd.grad(p, x, torch.ones_like(p), create_graph=True)[0]
    p_t = grad_p[:, 2:3]
    p_tt = torch.autograd.grad(p_t, x, torch.ones_like(p_t), create_graph=True)[0][:, 2:3]
    return p_tt

def d2_dx2(p, x):
    grad_p = torch.autograd.grad(p, x, torch.ones_like(p), create_graph=True)[0]
    p_x = grad_p[:, 0:1]
    p_xx = torch.autograd.grad(p_x, x, torch.ones_like(p_x), create_graph=True)[0][:, 0:1]
    return p_xx

def d2_dy2(p, x):
    grad_p = torch.autograd.grad(p, x, torch.ones_like(p), create_graph=True)[0]
    p_y = grad_p[:, 1:2]
    p_yy = torch.autograd.grad(p_y, x, torch.ones_like(p_y), create_graph=True)[0][:, 1:2]
    return p_yy

def dS0_dt_torch(x):
    # x is (N,3) in original coordinate values (not normalized) OR pass t separately
    # We'll assume x passed with real coordinates scaled to domain [0,1],t in [0,TMAX]
    xt = x
    t = xt[:, 2:3]
    r2 = (xt[:, 0:1] - src_x)**2 + (xt[:, 1:2] - src_y)**2
    gaussian = torch.exp(-r2 / (2.0 * sigma**2))
    env = envelope_torch(t)
    # envelope derivative
    env_dot = torch.where(t <= cutoff, 0.5 * (omega / 2.0) * torch.sin(omega * t / 2.0), torch.zeros_like(t))
    dSdt = A * (omega * torch.cos(omega * t) * env + torch.sin(omega * t) * env_dot) * gaussian
    return dSdt

# ----------------------------
# Sampling of collocation, boundary, initial points
# ----------------------------
def sample_domain(N):
    x = np.random.rand(N,1)
    y = np.random.rand(N,1)
    t = np.random.rand(N,1) * TMAX
    xy_t = np.hstack((x,y,t)).astype(np.float32)
    return xy_t

def sample_boundary(N):
    # sample points on the 4 spatial boundaries for random t
    t = np.random.rand(N,1) * TMAX
    side = np.random.randint(0,4,size=(N,))
    x = np.zeros((N,1), dtype=np.float32)
    y = np.zeros((N,1), dtype=np.float32)
    x[side==0] = 0.0
    y[side==0] = np.random.rand((side==0).sum(),1)
    x[side==1] = 1.0
    y[side==1] = np.random.rand((side==1).sum(),1)
    y[side==2] = 0.0
    x[side==2] = np.random.rand((side==2).sum(),1)
    y[side==3] = 1.0
    x[side==3] = np.random.rand((side==3).sum(),1)
    xy_t = np.hstack((x,y,t)).astype(np.float32)
    return xy_t

def sample_initial(N):
    # t=0, random x,y
    x = np.random.rand(N,1)
    y = np.random.rand(N,1)
    t = np.zeros((N,1), dtype=np.float32)
    xy_t = np.hstack((x,y,t)).astype(np.float32)
    return xy_t

# ----------------------------
# Hyperparams (bigger model + more samples)
# ----------------------------
Nd = 40000   # domain collocation
Nb = 4000    # boundary
Ni = 4000    # initial conditions

layers = [3] + [100]*6 + [1]
model = FNN(layers).to(device)

# optimizer
adam_lr = 5e-4
adam_iters = 100000
print_every = 1000

optimizer = torch.optim.Adam(model.parameters(), lr=adam_lr)

# For LBFGS refinement later
lbfgs_max_iter = 500

# ----------------------------
# Prepare samples (we keep them in CPU numpy for new sampling each epoch optionally)
# But we'll create tensors once and reuse to save time
# ----------------------------
XYT_d = sample_domain(Nd)
XYT_b = sample_boundary(Nb)
XYT_i = sample_initial(Ni)

# Also store un-normalized copies for source evaluation (we used these arrays; model sees normalized tensors)
XYT_d_t = torch.from_numpy(XYT_d).float().to(device)
XYT_b_t = torch.from_numpy(XYT_b).float().to(device)
XYT_i_t = torch.from_numpy(XYT_i).float().to(device)

# normalized versions to feed to network (we will create per batch tensors requiring grad)
XYT_d_norm = to_tensor(normalize_xy_t(XYT_d))
XYT_b_norm = to_tensor(normalize_xy_t(XYT_b))
XYT_i_norm = to_tensor(normalize_xy_t(XYT_i))

# initial p true (p=0) and p_t true (0)
p0_true = torch.zeros((Ni,1), device=device)
pt0_true = torch.zeros((Ni,1), device=device)

# boundary p true (Dirichlet = 0)
pb_true = torch.zeros((Nb,1), device=device)

# ----------------------------
# Training (Adam)
# ----------------------------
loss_history = []
start_time = time.time()
print("Starting Adam training on device:", device)
for epoch in range(1, adam_iters+1):
    optimizer.zero_grad()
    # domain PDE residual
    X = XYT_d_norm.clone().detach().requires_grad_(True)
    p = model(X)
    # convert normalized input X back to real coords for source eval
    # invert normalization: x = (Xn+1)/2, y=(Yn+1)/2, t = ((Tn+1)/2)*TMAX
    X_real = torch.empty_like(X)
    X_real[:,0:1] = (X[:,0:1] + 1.0) * 0.5
    X_real[:,1:2] = (X[:,1:2] + 1.0) * 0.5
    X_real[:,2:3] = (X[:,2:3] + 1.0) * 0.5 * TMAX

    p_tt = d2_dt2(p, X)
    p_xx = d2_dx2(p, X)
    p_yy = d2_dy2(p, X)
    lap = p_xx + p_yy
    rhs = dS0_dt_torch(X_real)
    f = p_tt - (c**2) * lap - rhs
    loss_pde = torch.mean(f**2)

    # boundary loss (Dirichlet p=0)
    Xb = XYT_b_norm.clone().detach().requires_grad_(False)
    pb = model(Xb)
    loss_b = torch.mean((pb - pb_true)**2)

    # initial condition losses p(x,y,0)=0 and p_t(x,y,0)=0
    Xi = XYT_i_norm.clone().detach().requires_grad_(True)
    pi = model(Xi)
    # p_t
    grad_pi = torch.autograd.grad(pi, Xi, torch.ones_like(pi), create_graph=True)[0]
    pi_t = grad_pi[:,2:3]
    loss_ic_p = torch.mean((pi - p0_true)**2)
    loss_ic_pt = torch.mean((pi_t - pt0_true)**2)

    loss = loss_pde + 1.0*loss_b + 1.0*loss_ic_p + 1.0*loss_ic_pt
    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())

    if epoch % print_every == 0 or epoch == 1:
        elapsed = time.time() - start_time
        print(f"Epoch {epoch:6d} Loss {loss.item():.4e} (pde {loss_pde.item():.4e} bc {loss_b.item():.4e} icp {loss_ic_p.item():.4e} icpt {loss_ic_pt.item():.4e}) elapsed {elapsed:.1f}s")

# ----------------------------
# Save checkpoint before L-BFGS
# ----------------------------
torch.save(model.state_dict(), "pinn_monopole_model_adam.pt")
print("Saved checkpoint pinn_monopole_model_adam.pt")

# ----------------------------
# L-BFGS refinement
# ----------------------------
print("Starting L-BFGS refinement...")
# define closure that uses full dataset (might be memory heavy)
optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=lbfgs_max_iter, tolerance_grad=1e-8, tolerance_change=1e-12, history_size=50)

def closure():
    optimizer_lbfgs.zero_grad()
    # PDE residual
    X = XYT_d_norm.clone().detach().requires_grad_(True)
    p = model(X)
    X_real = torch.empty_like(X)
    X_real[:,0:1] = (X[:,0:1] + 1.0) * 0.5
    X_real[:,1:2] = (X[:,1:2] + 1.0) * 0.5
    X_real[:,2:3] = (X[:,2:3] + 1.0) * 0.5 * TMAX

    p_tt = d2_dt2(p, X)
    p_xx = d2_dx2(p, X)
    p_yy = d2_dy2(p, X)
    lap = p_xx + p_yy
    rhs = dS0_dt_torch(X_real)
    f = p_tt - (c**2) * lap - rhs
    loss_pde = torch.mean(f**2)

    # boundary
    Xb = XYT_b_norm.clone().detach()
    pb = model(Xb)
    loss_b = torch.mean((pb - pb_true)**2)

    # initial
    Xi = XYT_i_norm.clone().detach().requires_grad_(True)
    pi = model(Xi)
    grad_pi = torch.autograd.grad(pi, Xi, torch.ones_like(pi), create_graph=True)[0]
    pi_t = grad_pi[:,2:3]
    loss_ic_p = torch.mean((pi - p0_true)**2)
    loss_ic_pt = torch.mean((pi_t - pt0_true)**2)

    loss = loss_pde + 1.0*loss_b + 1.0*loss_ic_p + 1.0*loss_ic_pt
    loss.backward()
    return loss

optimizer_lbfgs.step(closure)
torch.save(model.state_dict(), "pinn_monopole_model.pt")
print("Saved final model pinn_monopole_model.pt")

# ----------------------------
# Plot loss history
# ----------------------------
plt.figure(figsize=(6,4))
plt.semilogy(np.maximum(loss_history, 1e-16))
plt.xlabel("Iteration (Adam)")
plt.ylabel("Loss (log)")
plt.grid()
plt.tight_layout()
plt.savefig("loss_history_pytorch.png", dpi=150)
print("Saved loss_history_pytorch.png")

# ----------------------------
# Predict & plot pressure field at t_slice
# ----------------------------
t_slice = 0.25
nx = ny = 200
xs = np.linspace(0,1,nx)
ys = np.linspace(0,1,ny)
Xg, Yg = np.meshgrid(xs, ys)
grid = np.vstack((Xg.ravel(), Yg.ravel(), np.full(Xg.size, t_slice))).T.astype(np.float32)
grid_norm = normalize_xy_t(grid)
grid_t = to_tensor(grid_norm).requires_grad_(False)
with torch.no_grad():
    pred = model(grid_t).cpu().numpy().reshape(nx, ny)

plt.figure(figsize=(7,7))
plt.pcolormesh(Xg, Yg, pred, shading='auto', cmap='RdYlBu')
plt.colorbar(label="Acoustic pressure p")
plt.plot(src_x, src_y, 'r*', markersize=12, label='Monopole source')
plt.xlabel("x"); plt.ylabel("y")
plt.title(f"PINN Pressure Field at t = {t_slice}")
plt.gca().set_aspect('equal', 'box')
plt.legend()
plt.tight_layout()
plt.savefig("pinn_monopole_pytorch_circular3.png", dpi=200)
print("Saved pinn_monopole_pytorch_circular.png")

# ----------------------------
# Optional analytic comparison along horizontal line y = 0.5 (requires scipy)
# ----------------------------
try:
    from scipy.special import hankel2
    k = omega / c
    # evaluation line
    xs_line = np.linspace(0.02, 0.98, 400)
    rs = np.sqrt((xs_line - src_x)**2 + (src_y - src_y)**2)
    rs[rs==0] = 1e-8
    G = hankel2(0, k*rs) * np.exp(1j * omega * t_slice) / (4j)
    p_analytic = (A * 1j * omega) * G
    p_analytic_real = np.real(p_analytic)

    pts = np.vstack((xs_line, np.full_like(xs_line, src_y), np.full_like(xs_line, t_slice))).T.astype(np.float32)
    pts_norm = to_tensor(normalize_xy_t(pts))
    with torch.no_grad():
        p_pinn_line = model(pts_norm).cpu().numpy().ravel()

    plt.figure(figsize=(8,4))
    plt.plot(xs_line, p_pinn_line, label='PINN')
    plt.plot(xs_line, p_analytic_real, '--', label='Analytic (Hankel, scaled)')
    plt.xlabel("x (y=0.5)")
    plt.ylabel("p")
    plt.legend()
    plt.title("PINN vs analytic along y=0.5")
    plt.tight_layout()
    plt.savefig("pinn_vs_analytic_slice.png", dpi=150)
    print("Saved pinn_vs_analytic_slice.png")
except Exception as e:
    print("Analytic comparison skipped (scipy not installed or failed):", e)

print("Done.")
