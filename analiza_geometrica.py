
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  
#desenam direct in fisier

import matplotlib.patches
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = Path(__file__).parent / "rezultate"
OUT.mkdir(exist_ok=True)

linii: list[str] = []


def scrie(text: str = "") -> None:
    #functie care salveaza toate rezultatele intr un fisier txt
    print(text)
    linii.append(text)



def produs_scalar(a: torch.Tensor, b: torch.Tensor) -> float:
    
    return (a * b).sum().item()


def norma_l2(v: torch.Tensor) -> float:
    
    return math.sqrt((v**2).sum().item())


def norma_l1(v: torch.Tensor) -> float:
    
    return v.abs().sum().item()


def cos_unghi(a: torch.Tensor, b: torch.Tensor) -> float:
    
    return produs_scalar(a, b) / (norma_l2(a) * norma_l2(b))


def in_grade(cos_theta: float) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_theta))))



print("=== Partea 0: rulăm demo-ul LNN neschimbat (liquid_demo.py) ===")
import liquid_demo as demo  # noqa: E402  


y = demo.Y_test.squeeze(-1).double()          
y_hat = demo.test_preds.squeeze(-1).double()  
n = y.numel()


scrie("\n=== Partea 1: setul de date ca matrice ===")
X = demo.X.squeeze(-1)  
Y = demo.Y.squeeze(-1)  
m, p = X.shape
scrie(f"X este o matrice cu {m} linii și {p} coloane: X ∈ M_{{{m},{p}}}(R)")
scrie(f"  o linie   = o observație: {p} citiri consecutive ale senzorului")
scrie(f"  o coloană = o variabilă: citirea de la pasul de timp j al ferestrei (j = 1..{p})")
scrie(f"Y este vectorul țintelor, Y ∈ R^{Y.numel()}: valoarea de la pasul {p + 1}, cea de prezis")
scrie(f"Împărțire: primele {demo.split} linii pentru antrenare, ultimele {m - demo.split} pentru test")


gliseaza = torch.equal(X[1:, :-1], X[:-1, 1:])
tinta_e_ultima_coloana = torch.equal(Y[:-1], X[1:, -1])
scrie(f"Verificare fereastră glisantă: X[i+1, j] = X[i, j+1] pentru orice i, j -> {gliseaza}")
scrie(f"Verificare țintă: Y[i] = X[i+1, {p}] (ținta liniei i e ultima citire a liniei i+1) -> {tinta_e_ultima_coloana}")

scrie("Colțul din stânga-sus al lui X (primele 4 linii, primele 6 coloane):")
for i in range(4):
    scrie("  [" + "  ".join(f"{v:+.3f}" for v in X[i, :6].tolist()) + "  ...]")


X_curat = torch.stack([demo.clean_wave[i : i + p] for i in range(m)])
sv_curat = torch.linalg.svdvals(X_curat.double())
sv = torch.linalg.svdvals(X.double())
energie_2 = (sv[:2] ** 2).sum() / (sv**2).sum()
scrie(f"Bonus: rang(X) = {torch.linalg.matrix_rank(X.double()).item()}; fără zgomot, rangul ar fi "
      f"{(sv_curat > 1e-3 * sv_curat[0]).sum().item()}")
scrie(f"       primele 2 valori singulare ale lui X poartă {100 * energie_2:.2f}% din „energia” matricei")


scrie("\n=== Partea 2: eroarea e = y - ŷ, măsurată cu două norme ===")
e = y - y_hat
d_E = norma_l2(e)  
d_M = norma_l1(e)  
scrie(f"y, ŷ și e sunt vectori din R^{n}")
scrie(f"Distanța euclidiană  d_E(y, ŷ) = ||y - ŷ||_2 = {d_E:.4f}")
scrie(f"Distanța Manhattan   d_M(y, ŷ) = ||y - ŷ||_1 = {d_M:.4f}")


mse_din_norma = d_E**2 / n
scrie(f"Legătura cu MSELoss: d_E^2 / n = {mse_din_norma:.5f}; demo-ul a raportat Test MSE = {demo.test_loss.item():.5f}")
assert abs(mse_din_norma - demo.test_loss.item()) < 1e-6, "d_E^2/n ar trebui să fie exact MSE-ul demo-ului"
scrie(f"Eroarea medie pe o predicție: MAE = d_M / n = {d_M / n:.4f};  RMSE = d_E / radical(n) = {d_E / math.sqrt(n):.4f}")


scrie(f"Inegalitatea normelor: {d_E:.4f} <= {d_M:.4f} <= radical({n}) * {d_E:.4f} = {math.sqrt(n) * d_E:.4f}")
scrie(f"  cât de egal e împărțită eroarea: ||e||_1 / (radical(n) * ||e||_2) = {d_M / (math.sqrt(n) * d_E):.3f}"
      "  (1 = perfect egal)")


varf = torch.zeros(n, dtype=torch.float64)
varf[0] = 1.0                                               
uniform = torch.full((n,), 1.0 / n, dtype=torch.float64)    
scrie("Doi vectori eroare cu aceeași normă L1 (eroare totală 1):")
scrie(f"  vârf    (1, 0, ..., 0):      ||.||_1 = {norma_l1(varf):.3f}   ||.||_2 = {norma_l2(varf):.3f}")
scrie(f"  uniform (1/{n}, ..., 1/{n}): ||.||_1 = {norma_l1(uniform):.3f}   ||.||_2 = {norma_l2(uniform):.3f}")
scrie(f"  L1 îi vede egali; L2 vede vârful de radical({n}) = {norma_l2(varf) / norma_l2(uniform):.1f} ori mai mare")


i_varf = n // 2
y_hat_stricat = y_hat.clone()
y_hat_stricat[i_varf] += 1.0
d_E2, d_M2 = norma_l2(y - y_hat_stricat), norma_l1(y - y_hat_stricat)
scrie(f"Experiment: adăugăm 1.0 la o singură predicție (poziția {i_varf + 1} din {n}):")
scrie(f"  d_M: {d_M:.3f} -> {d_M2:.3f}  ({100 * (d_M2 / d_M - 1):+.0f}%)")
scrie(f"  d_E: {d_E:.3f} -> {d_E2:.3f}  ({100 * (d_E2 / d_E - 1):+.0f}%)")
scrie(f"  MSE: {d_E**2 / n:.5f} -> {d_E2**2 / n:.5f}  (de {d_E2**2 / d_E**2:.1f} ori mai mare)")


abs_sortat = e.abs().sort(descending=True).values
parte_l1 = abs_sortat.cumsum(0) / abs_sortat.sum()                # cota din ||e||_1
parte_l2 = (abs_sortat**2).cumsum(0) / (abs_sortat**2).sum()      # cota din ||e||_2^2 (adică din MSE)
scrie(f"Cele mai mari 5 greșeli din {n} dau {100 * parte_l1[4]:.0f}% din ||e||_1, dar {100 * parte_l2[4]:.0f}% din ||e||_2^2")


scrie("\n=== Partea 3: unghiul dintre ŷ și y ===")


torch.manual_seed(42)
zgomot = 0.08 * torch.randn_like(demo.clean_wave)
assert torch.equal(demo.clean_wave + zgomot, demo.noisy_wave), "nu am reprodus datele demo-ului"
model = demo.LiquidNet(input_size=1, hidden_size=16, output_size=1)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

istoric: list[dict] = []   # o linie pe epocă
predictii: dict[int, torch.Tensor] = {}


def masoara(epoca: int) -> None:
    """Măsurători pe setul de test. Doar citim modelul (no_grad), nu-i schimbăm nimic."""
    with torch.no_grad():
        pred = model(demo.X_test).squeeze(-1).double()
    predictii[epoca] = pred
    c = cos_unghi(y, pred)
    istoric.append({
        "epoca": epoca,
        "cos_theta": c,
        "theta_grade": in_grade(c),
        "d_euclid": norma_l2(y - pred),
        "d_manhattan": norma_l1(y - pred),
        "mse_test": norma_l2(y - pred) ** 2 / n,
        "norma_pred": norma_l2(pred),
    })


masoara(0)  
#modelul neantrenat, cel cu care incepe epoca 1
for epoch in range(1, demo.epochs + 1):
    model.train()
    optimizer.zero_grad()
    loss = criterion(model(demo.X_train), demo.Y_train)
    loss.backward()
    optimizer.step()
    masoara(epoch)

dif_max = (predictii[demo.epochs] - y_hat).abs().max().item()
assert dif_max < 1e-6, f"antrenarea refăcută diferă de demo (diferență maximă {dif_max})"
scrie(f"Antrenarea refăcută dă aceleași predicții ca demo-ul neschimbat (diferență maximă {dif_max:.1e})")


y_ideal = demo.clean_wave[demo.split + demo.seq_len :].double()
cos_ideal = cos_unghi(y, y_ideal)

scrie(f"\n{'epoca':>6} {'cos θ':>8} {'θ (grade)':>10} {'||ŷ||_2':>9} {'d_E':>8} {'d_M':>8}")
for ep in (0, 1, 5, 10, 30, 60, 90, 120, 150):
    r = istoric[ep]
    scrie(f"{ep:>6} {r['cos_theta']:>8.4f} {r['theta_grade']:>10.2f} {r['norma_pred']:>9.3f}"
          f" {r['d_euclid']:>8.3f} {r['d_manhattan']:>8.3f}")
scrie(f"{'ideal':>6} {cos_ideal:>8.4f} {in_grade(cos_ideal):>10.2f} {norma_l2(y_ideal):>9.3f}"
      f" {norma_l2(y - y_ideal):>8.3f} {norma_l1(y - y_ideal):>8.3f}   (unda fără zgomot)")
scrie(f"||y||_2 = {norma_l2(y):.3f}")


p0 = predictii[0]
unu = torch.ones(n, dtype=torch.float64)
scrie(f"\nModelul neantrenat prezice o constantă: min {p0.min().item():+.4f}, max {p0.max().item():+.4f}")
scrie(f"  cos(y, (1,...,1)) = {cos_unghi(y, unu):+.4f};  cos(y, ŷ(0)) = {istoric[0]['cos_theta']:+.4f}")


c150 = istoric[demo.epochs]["cos_theta"]
dreapta = norma_l2(y) ** 2 + norma_l2(y_hat) ** 2 - 2 * norma_l2(y) * norma_l2(y_hat) * c150
scrie(f"\nTeorema cosinusului (epoca {demo.epochs}): ||y - ŷ||^2 = {d_E**2:.6f};"
      f"  ||y||^2 + ||ŷ||^2 - 2||y||·||ŷ||·cos θ = {dreapta:.6f}")


k = produs_scalar(y_hat, y) / produs_scalar(y, y)
r = y_hat - k * y
err_amplitudine = (1 - k) ** 2 * norma_l2(y) ** 2
err_directie = norma_l2(r) ** 2
scrie(f"Proiecția lui ŷ pe y: ŷ = k*y + r, cu k = {k:.4f} și <r, y> = {produs_scalar(r, y):.1e}")
scrie(f"  ||e||^2 = (1-k)^2·||y||^2 + ||r||^2 = {err_amplitudine:.4f} + {err_directie:.4f} = "
      f"{err_amplitudine + err_directie:.4f}   (direct: {d_E**2:.4f})")
scrie(f"  {100 * err_amplitudine / d_E**2:.1f}% din eroarea pătratică vine din amplitudine (k ≠ 1), "
      f"{100 * err_directie / d_E**2:.1f}% din direcție")
scrie("\n=== Partea 4: comparație cu modele de referință (baseline) ===")
y_const = torch.full_like(y, demo.Y_train.double().mean().item())
y_persist = demo.X_test[:, -1, 0].double()

modele_ref = [
    ("Predictor constant (media train)", y_const),
    ("Baseline persistență (ŷ_t+1 = x_t)", y_persist),
    (f"LNN — 16 neuroni (epoca {demo.epochs})", y_hat),
    ("Limită ideală (unda fără zgomot)", y_ideal),
]

scrie(
    f"{'Model / Referință':<36} {'MSE':>9} {'RMSE':>8} {'MAE':>8}"
    f" {'d_E':>7} {'d_M':>8} {'θ (grade)':>10}"
)
mse_ref: dict[str, float] = {}
for nume, pred in modele_ref:
    err = y - pred
    de = norma_l2(err)
    dm = norma_l1(err)
    mse = de**2 / n
    rmse = de / math.sqrt(n)
    mae = dm / n
    th = in_grade(cos_unghi(y, pred))
    mse_ref[nume] = mse
    scrie(
        f"{nume:<36} {mse:>9.5f} {rmse:>8.4f} {mae:>8.4f}"
        f" {de:>7.3f} {dm:>8.3f} {th:>9.2f}°"
    )

reducere_mse = 100.0 * (
    1.0
    - mse_ref[f"LNN — 16 neuroni (epoca {demo.epochs})"]
    / mse_ref["Baseline persistență (ŷ_t+1 = x_t)"]
)
scrie(f"Reducere MSE față de baseline-ul de persistență: {reducere_mse:.1f}%")
scrie(
    f"Generalizare (epoca {demo.epochs}):"
    f" Training Loss = {demo.loss.item():.5f} vs. Test MSE = {demo.test_loss.item():.5f}"
)


with open(OUT / "metrici_pe_epoci.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(istoric[0].keys()))
    writer.writeheader()
    writer.writerows(istoric)

#Culori, realitatea -> albastru, predictia antrenata->portocaliu, cea neantrenata->verde albastrui
ALBASTRU, PORTOCALIU, AQUA = "#257de0", "#f47230", "#00b894" 
TEXT, TEXT2, GRILA = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2, "axes.edgecolor": "#b3b3b3",
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRILA, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})
E_FIN = demo.epochs
epoci = [r["epoca"] for r in istoric]


fig, ax = plt.subplots(figsize=(8, 3.8))
pas = range(1, n + 1)
ax.plot(pas, y_ideal, color="#9c9c9c", lw=1.2, ls="--", label="unda fără zgomot")
ax.plot(pas, y, color=ALBASTRU, lw=2, marker="o", ms=3.5, label="y: valorile reale (cu zgomot)")
ax.plot(pas, predictii[E_FIN], color=PORTOCALIU, lw=2, label=f"ŷ după {E_FIN} de epoci")
ax.plot(pas, predictii[0], color=AQUA, lw=2, label="ŷ neantrenat (epoca 0)")
ax.set_xlabel(f"poziția în setul de test (componenta vectorului din R^{n})")
ax.set_ylabel("valoarea senzorului")
ax.set_title("Predicția LNN față de realitate, pe setul de test")
ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.18))
fig.savefig(OUT / "fig1_predictii_vs_real.png")
plt.close(fig)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
theta = [r["theta_grade"] for r in istoric]
ax1.plot(epoci, theta, color=ALBASTRU, lw=2)
ax1.axhline(in_grade(cos_ideal), color="#9c9c9c", lw=1.2, ls="--")
ax1.annotate(f"limita dată de zgomot: {in_grade(cos_ideal):.1f}°", xy=(40, in_grade(cos_ideal)),
             xytext=(0, 5), textcoords="offset points", color=TEXT2, fontsize=9)
for ep in (0, E_FIN):
    ax1.plot(ep, theta[ep], "o", color=ALBASTRU, ms=6, mec="white", mew=1.5)
ax1.annotate(f"epoca 0: {theta[0]:.1f}°", xy=(0, theta[0]), xytext=(8, -3), textcoords="offset points", fontsize=9)
ax1.annotate(f"epoca {E_FIN}: {theta[E_FIN]:.1f}°", xy=(E_FIN, theta[E_FIN]), xytext=(-4, 22),
             textcoords="offset points", ha="right", fontsize=9)
ax1.set_ylabel("unghiul θ dintre ŷ și y (grade)")
ax1.set_ylim(bottom=0)
ax1.set_title("Predicția se rotește spre realitate pe măsură ce rețeaua învață")

ax2.plot(epoci, [r["d_manhattan"] for r in istoric], color=PORTOCALIU, lw=2)
ax2.plot(epoci, [r["d_euclid"] for r in istoric], color=ALBASTRU, lw=2)
ax2.annotate("Manhattan: ||y − ŷ||₁", xy=(90, istoric[90]["d_manhattan"]), xytext=(6, 8),
             textcoords="offset points", fontsize=9)
ax2.annotate("euclidiană: ||y − ŷ||₂", xy=(90, istoric[90]["d_euclid"]), xytext=(6, 7),
             textcoords="offset points", fontsize=9)
ax2.set_xlabel("epoca (0 = modelul neantrenat)")
ax2.set_ylabel("distanța dintre y și ŷ")
ax2.set_ylim(bottom=0)
ax2.set_title("Cele două distanțe scad împreună")
fig.tight_layout()
fig.savefig(OUT / "fig3_unghi_si_distante_pe_epoci.png")
plt.close(fig)


def deseneaza_triunghi(ax, pred: torch.Tensor, titlu: str) -> None:
    ny, npred = norma_l2(y), norma_l2(pred)
    th = math.acos(max(-1.0, min(1.0, cos_unghi(y, pred))))
    varf_y, varf_p = (ny, 0.0), (npred * math.cos(th), npred * math.sin(th))
    sageata = dict(arrowstyle="-|>", lw=2, shrinkA=0, shrinkB=0, mutation_scale=10)
    ax.add_patch(matplotlib.patches.Arc((0, 0), 2.0, 2.0, theta1=0, theta2=math.degrees(th),
                                        color=TEXT2, lw=1))
    ax.plot([varf_p[0], varf_y[0]], [varf_p[1], varf_y[1]], color=TEXT2, lw=1.5, ls="--")
    ax.annotate("", xy=varf_y, xytext=(0, 0), arrowprops=dict(color=ALBASTRU, **sageata))
    ax.annotate("", xy=varf_p, xytext=(0, 0), arrowprops=dict(color=PORTOCALIU, **sageata))
    ax.set_title(titlu, fontsize=10)
    ax.text(0.03, 0.96, f"θ = {math.degrees(th):.1f}°\n||ŷ||₂ = {npred:.2f}\n||e||₂ = {norma_l2(y - pred):.2f}",
            transform=ax.transAxes, va="top", fontsize=9, color=TEXT)
    ax.set_xlim(-1.2, 6.9)
    ax.set_ylim(-0.5, 4.6)
    ax.set_aspect("equal")
    ax.set_xlabel("direcția lui y")


fig, axe = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
fig.subplots_adjust(wspace=0.06)
EP_MIJLOC = 60
deseneaza_triunghi(axe[0], predictii[0], "Epoca 0 (neantrenat)")
deseneaza_triunghi(axe[1], predictii[EP_MIJLOC], f"Epoca {EP_MIJLOC}")
deseneaza_triunghi(axe[2], predictii[E_FIN], f"Epoca {E_FIN} (antrenat)")
axe[0].set_ylabel("perpendicular pe y")
fig.legend(handles=[
    plt.Line2D([], [], color=ALBASTRU, lw=2, label=f"y (realitatea), ||y||₂ = {norma_l2(y):.2f}"),
    plt.Line2D([], [], color=PORTOCALIU, lw=2, label="ŷ (predicția)"),
    plt.Line2D([], [], color=TEXT2, lw=1.5, ls="--", label="e = y − ŷ (eroarea)"),
    plt.Line2D([], [], color=TEXT2, lw=1, label="unghiul θ"),
], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
fig.savefig(OUT / "fig4_triunghiul_y_yhat_e.png")
plt.close(fig)


fig, ax = plt.subplots(figsize=(7, 4))
rang = range(1, n + 1)
ax.plot(rang, 100 * parte_l2, color=ALBASTRU, lw=2)
ax.plot(rang, 100 * parte_l1, color=PORTOCALIU, lw=2)
ax.plot([1, n], [100 / n, 100], color="#9c9c9c", lw=1.2, ls="--")
j = 29  
ax.annotate("cota din ||e||₂² (MSE)", xy=(j + 1, 100 * parte_l2[j]), xytext=(-8, 8),
            textcoords="offset points", ha="right", fontsize=9)
ax.annotate("cota din ||e||₁", xy=(j + 1, 100 * parte_l1[j]), xytext=(10, -16),
            textcoords="offset points", fontsize=9)
ax.annotate("dacă toate greșelile ar fi egale", xy=(n * 0.62, 62), xytext=(8, -12),
            textcoords="offset points", color=TEXT2, fontsize=9)
ax.set_xlabel(f"cele mai mari k greșeli (din {n}), de la cea mai mare")
ax.set_ylabel("cota din eroarea totală (%)")
ax.set_xlim(1, n)
ax.set_ylim(0, 101)
ax.set_title("L² pune mai multă greutate pe greșelile mari decât L¹")
fig.savefig(OUT / "fig2_l1_vs_l2_cote.png")
plt.close(fig)

(OUT / "rezumat.txt").write_text("\n".join(linii) + "\n", encoding="utf-8")
print(f"\nSalvat în {OUT}: rezumat.txt, metrici_pe_epoci.csv și 4 figuri (fig1–fig4).")
