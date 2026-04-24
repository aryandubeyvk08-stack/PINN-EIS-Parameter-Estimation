 eis_pinn.py
# PINN-style parameter identification for EIS (PyTorch)
# - Synthetic data: Randles (Rs + Rct||Cdl) + infinite Warburg (~1/sqrt(jw))
# - Small neural net predicts Re/Im of Z(ω)
# - Trainable circuit params constrained positive via softplus
# - KK-check via Hilbert transform (approx on uniform log-frequency grid)
# - Parametric bootstrap to estimate parameter uncertainties

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from math import pi
import json, time
from numpy.fft import fft, ifft

# ----------------- Settings -----------------
device = torch.device("cpu")  # change to "cuda" if available & desired
torch.set_default_dtype(torch.float64)  # use double for stability
np.random.seed(0); torch.manual_seed(0)

# ----------------- Synthetic model -----------------
def impedance_model(omega, Rs, Rct, Cdl, sigma):
    # omega: numpy array (rad/s)
    j = 1j
    Z_ct = 1.0 / (1.0/Rct + j*omega*Cdl)      # parallel Rct || Cdl
    Z_w = sigma * (1 - 1j) / np.sqrt(omega + 1e-30)  # infinite Warburg approx
    Z = Rs + Z_ct + Z_w
    return Z

def generate_synthetic(params, freqs_hz, noise_r=0.01, noise_i=0.01):
    omega = 2*pi*freqs_hz
    Z = impedance_model(omega, params['Rs'], params['Rct'], params['Cdl'], params['sigma'])
    zr = Z.real.copy(); zi = Z.imag.copy()
    zr_noisy = zr + noise_r * np.abs(zr) * np.random.randn(*zr.shape)
    zi_noisy = zi + noise_i * np.abs(zi) * np.random.randn(*zi.shape)
    return zr_noisy, zi_noisy, zr, zi

# True values (used to generate synthetic data)
true_params = {'Rs': 0.5, 'Rct': 50.0, 'Cdl': 1e-3, 'sigma': 20.0}
freqs = np.logspace(-1, 5, 80)  # 0.1 Hz to 100 kHz
zr_noisy, zi_noisy, zr_clean, zi_clean = generate_synthetic(true_params, freqs, noise_r=0.02, noise_i=0.02)
omega = 2*np.pi*freqs

# ----------------- Neural net + trainable params -----------------
class SmallNN(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2)  # outputs: real, imag
        )
    def forward(self, x):
        return self.net(x)

class CircuitParams(nn.Module):
    def __init__(self, init):
        super().__init__()
        # parameterize unconstrained and apply softplus for positivity
        self.u_Rs = nn.Parameter(torch.log(torch.tensor(init['Rs'] + 1e-8)))
        self.u_Rct = nn.Parameter(torch.log(torch.tensor(init['Rct'] + 1e-8)))
        self.u_Cdl = nn.Parameter(torch.log(torch.tensor(init['Cdl'] + 1e-12)))
        self.u_sigma = nn.Parameter(torch.log(torch.tensor(init['sigma'] + 1e-8)))
        self.softplus = nn.Softplus()

    def forward(self):
        Rs = self.softplus(self.u_Rs)
        Rct = self.softplus(self.u_Rct)
        Cdl = self.softplus(self.u_Cdl)
        sigma = self.softplus(self.u_sigma)
        return Rs, Rct, Cdl, sigma

# prepare tensors
omega_t = torch.tensor(omega, device=device).unsqueeze(1)  # (N,1)
log_omega_t = torch.log(omega_t)
zr_t = torch.tensor(zr_noisy, device=device).unsqueeze(1)
zi_t = torch.tensor(zi_noisy, device=device).unsqueeze(1)

# initialize models
nn_model = SmallNN(hidden=64).to(device)
init_guess = {'Rs': 1.0, 'Rct': 30.0, 'Cdl': 5e-4, 'sigma': 10.0}
params_model = CircuitParams(init_guess).to(device)

mse = nn.MSELoss()
optimizer = optim.Adam(list(nn_model.parameters()) + list(params_model.parameters()), lr=1e-3)

# ----------------- Training -----------------
def train(nn_model, params_model, epochs=200000, print_every=500):
    history = []
    for ep in range(epochs):
        optimizer.zero_grad()
        out = nn_model(log_omega_t)
        zr_pred = out[:,0].unsqueeze(1)
        zi_pred = out[:,1].unsqueeze(1)

        Rs, Rct, Cdl, sigma = params_model()
        # compute analytic Z using torch complex ops
        omega_flat = omega_t.squeeze(1)
        omega_c = omega_flat  # float real tensor
        s = 1j * omega_c
        # torch operations will coerce to complex128 because dtype is float64
        Zct = 1.0 / (1.0/Rct + s*Cdl)
        Zw = sigma * (1 - 1j) / torch.sqrt(omega_c + 1e-30)
        Z_analytic = Rs + Zct + Zw
        zr_analytic = Z_analytic.real.unsqueeze(1)
        zi_analytic = Z_analytic.imag.unsqueeze(1)

        data_loss = mse(zr_pred, zr_t) + mse(zi_pred, zi_t)
        phys_loss = mse(zr_analytic, zr_pred) + mse(zi_analytic, zi_pred)
        reg = 1e-8*(Rs**2 + Rct**2 + Cdl**2 + sigma**2)
        loss = data_loss + phys_loss + reg
        loss.backward()
        optimizer.step()
        history.append(loss.item())
        if (ep+1) % print_every == 0 or ep==0:
            Rs_v, Rct_v, Cdl_v, sigma_v = [p.item() for p in params_model()]
            print(f"Epoch {ep+1}/{epochs} loss={loss.item():.6e} Rs={Rs_v:.4f} Rct={Rct_v:.3f} Cdl={Cdl_v:.3e} sigma={sigma_v:.3f}")
    return history

start = time.time()
history = train(nn_model, params_model, epochs=200000, print_every=500)
end = time.time()
print("Training time (s):", end-start)

Rs_fit, Rct_fit, Cdl_fit, sigma_fit = [p.item() for p in params_model()]
print("True params:", true_params)
print("Fitted params: Rs=%.4f, Rct=%.3f, Cdl=%.3e, sigma=%.3f" % (Rs_fit, Rct_fit, Cdl_fit, sigma_fit))

# ----------------- KK-check (approx via Hilbert transform) -----------------
def hilbert_transform(x):
    N = len(x)
    Xf = fft(x)
    h = np.zeros(N)
    if N % 2 == 0:
        h[0] = 1
        h[1:N//2] = 2
        h[N//2] = 1
    else:
        h[0] = 1
        h[1:(N+1)//2] = 2
    x_analytic = ifft(Xf * h)
    ht = np.imag(x_analytic)
    return ht

logf = np.log(freqs)
Nfft = 256
logf_uniform = np.linspace(logf.min(), logf.max(), Nfft)
Im_interp = np.interp(logf_uniform, logf, zi_noisy)
HT = hilbert_transform(Im_interp)
Re_from_HT = HT
Re_interp = np.interp(logf_uniform, logf, zr_noisy)
kk_rmse = np.sqrt(np.mean((Re_interp - Re_from_HT)**2))
print("Approx KK RMSE:", kk_rmse)

# ----------------- Simple parametric bootstrap -----------------
def fit_on_noisy(zr_obs, zi_obs, epochs=800):
    # new model instances
    nn_m = SmallNN(hidden=64).to(device)
    params_m = CircuitParams(init_guess).to(device)
    opt = optim.Adam(list(nn_m.parameters()) + list(params_m.parameters()), lr=1e-3)
    zr_t_local = torch.tensor(zr_obs, device=device).unsqueeze(1)
    zi_t_local = torch.tensor(zi_obs, device=device).unsqueeze(1)
    for ep in range(epochs):
        opt.zero_grad()
        out = nn_m(log_omega_t)
        zr_p = out[:,0].unsqueeze(1)
        zi_p = out[:,1].unsqueeze(1)
        Rs, Rct, Cdl, sigma = params_m()
        omega_flat = omega_t.squeeze(1)
        s = 1j * omega_flat
        Zct = 1.0 / (1.0/Rct + s*Cdl)
        Zw = sigma * (1 - 1j) / torch.sqrt(omega_flat + 1e-30)
        Z_analytic = Rs + Zct + Zw
        zr_a = Z_analytic.real.unsqueeze(1)
        zi_a = Z_analytic.imag.unsqueeze(1)
        loss = mse(zr_p, zr_t_local) + mse(zi_p, zi_t_local) + mse(zr_p, zr_a) + mse(zi_p, zi_a)
        loss.backward()
        opt.step()
    return [p.item() for p in params_m()]

nboot = 30
boot_params = []
for i in range(nboot):
    zr_b = zr_clean + 0.02 * np.abs(zr_clean) * np.random.randn(*zr_clean.shape)
    zi_b = zi_clean + 0.02 * np.abs(zi_clean) * np.random.randn(*zi_clean.shape)
    est = fit_on_noisy(zr_b, zi_b, epochs=600)
    boot_params.append(est)
    if (i+1)%10==0:
        print(f"Bootstrap {i+1}/{nboot} done")

boot_arr = np.array(boot_params)
param_means = np.mean(boot_arr, axis=0)
param_stds = np.std(boot_arr, axis=0)
print("Bootstrap mean ± std:")
names = ['Rs', 'Rct', 'Cdl', 'sigma']
for i,nm in enumerate(names):
    print(f"{nm}: {param_means[i]:.4f} ± {param_stds[i]:.4f}")

# ----------------- Plots -----------------
Z_fit = impedance_model(omega, Rs_fit, Rct_fit, Cdl_fit, sigma_fit)
Z_true = impedance_model(omega, true_params['Rs'], true_params['Rct'], true_params['Cdl'], true_params['sigma'])

fig, axes = plt.subplots(1,3, figsize=(15,4))
axes[0].plot(Z_true.real, -Z_true.imag, label='True')
axes[0].scatter(zr_noisy, -zi_noisy, s=8, label='Noisy data')
axes[0].plot(Z_fit.real, -Z_fit.imag, '--', label='Fitted')
axes[0].set_xlabel("Z' (Ohm)"); axes[0].set_ylabel("-Z'' (Ohm)"); axes[0].set_title('Nyquist'); axes[0].legend(); axes[0].grid(True)

axes[1].loglog(freqs, np.abs(Z_true), label='True')
axes[1].loglog(freqs, np.abs(zr_noisy + 1j*zi_noisy), '.', label='Noisy data', markersize=4)
axes[1].loglog(freqs, np.abs(Z_fit), '--', label='Fitted')
axes[1].set_xlabel('Frequency (Hz)'); axes[1].set_ylabel('|Z| (Ohm)'); axes[1].set_title('Bode Magnitude'); axes[1].legend(); axes[1].grid(True)

axes[2].semilogx(freqs, np.angle(Z_true, deg=True), label='True')
axes[2].semilogx(freqs, np.angle(zr_noisy + 1j*zi_noisy, deg=True), '.', label='Noisy data', markersize=4)
axes[2].semilogx(freqs, np.angle(Z_fit, deg=True), '--', label='Fitted')
axes[2].set_xlabel('Frequency (Hz)'); axes[2].set_ylabel('Phase (deg)'); axes[2].set_title('Bode Phase'); axes[2].legend(); axes[2].grid(True)

plt.tight_layout()
plt.show()

# ----------------- Save results -----------------
results = {
    "true_params": true_params,
    "fitted_params": {"Rs": float(Rs_fit), "Rct": float(Rct_fit), "Cdl": float(Cdl_fit), "sigma": float(sigma_fit)},
    "bootstrap_mean": dict(zip(names, param_means.tolist())),
    "bootstrap_std": dict(zip(names, param_stds.tolist())),
    "kk_rmse": float(kk_rmse)
}
with open("eis_pinn_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved results to eis_pinn_results.json")
