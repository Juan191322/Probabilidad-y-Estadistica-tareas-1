"""
============================================================
PROBABILIDAD Y ESTADÍSTICA
Funciones de Probabilidad Conjunta y Distribuciones
============================================================
Genera las 8 figuras que el archivo .tex incluye.
Ejecutar en el mismo directorio donde se compilará el .tex
============================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import binom, poisson, norm, expon
from scipy.integrate import dblquad, quad
import warnings
warnings.filterwarnings('ignore')

# ── Estilo global ───────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Serif',
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'figure.facecolor': 'white',
    'axes.facecolor': '#fafafa',
    'axes.grid': True,
    'grid.alpha': 0.35,
    'grid.linestyle': '--',
})

separador = "=" * 65

# ============================================================
print(separador)
print("  PARTE I: FUNCIONES DE PROBABILIDAD CONJUNTA")
print(separador)

# ============================================================
# CASO DISCRETO – APLICACIÓN 1
# Dos líneas de producción (defectos por hora)
# X: defectos Línea 1,  Y: defectos Línea 2
# ============================================================
print("\n── Caso Discreto | Aplicación 1 ──")
print("Defectos en dos líneas de producción")

joint_d1 = np.array([
    [0.20, 0.10, 0.05],   # X=0
    [0.15, 0.12, 0.08],   # X=1
    [0.10, 0.12, 0.08],   # X=2
])
vals = np.array([0, 1, 2])

print(f"\nSuma total (verificación): {joint_d1.sum():.4f}")

fx1 = joint_d1.sum(axis=1)   # marginal X
fy1 = joint_d1.sum(axis=0)   # marginal Y
print(f"f_X: {fx1}")
print(f"f_Y: {fy1}")

EX1    = np.dot(vals, fx1)
EY1    = np.dot(vals, fy1)
EX2_1  = np.dot(vals**2, fx1)
EY2_1  = np.dot(vals**2, fy1)
VarX1  = EX2_1 - EX1**2
VarY1  = EY2_1 - EY1**2
EXY1   = sum(vals[i]*vals[j]*joint_d1[i,j]
             for i in range(3) for j in range(3))
CovXY1 = EXY1 - EX1*EY1
rho1   = CovXY1 / np.sqrt(VarX1 * VarY1)

print(f"E[X]={EX1:.4f}  E[Y]={EY1:.4f}")
print(f"Var(X)={VarX1:.4f}  Var(Y)={VarY1:.4f}")
print(f"E[XY]={EXY1:.4f}  Cov(X,Y)={CovXY1:.4f}  ρ={rho1:.4f}")
print(f"Independencia: f(0,0)={joint_d1[0,0]:.4f}  "
      f"fX(0)·fY(0)={fx1[0]*fy1[0]:.4f}  → Dependientes")

# ── Figura 1 ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
fig.suptitle('Caso Discreto – Aplicación 1: Líneas de Producción',
             fontsize=13, fontweight='bold', y=1.01)

# Mapa de calor
im = axes[0].imshow(joint_d1, cmap='YlOrRd', vmin=0, vmax=0.22)
axes[0].set_xticks([0,1,2]); axes[0].set_yticks([0,1,2])
axes[0].set_xticklabels(['0','1','2'])
axes[0].set_yticklabels(['0','1','2'])
axes[0].set_xlabel('Y (Línea 2)'); axes[0].set_ylabel('X (Línea 1)')
axes[0].set_title('Distribución Conjunta $f(x,y)$')
for i in range(3):
    for j in range(3):
        axes[0].text(j, i, f'{joint_d1[i,j]:.2f}',
                     ha='center', va='center', fontsize=13, fontweight='bold')
plt.colorbar(im, ax=axes[0], shrink=0.85)

# Marginal X
axes[1].bar(vals, fx1, color='steelblue', edgecolor='black', alpha=0.82, width=0.5)
axes[1].set_xticks(vals); axes[1].set_xlabel('x'); axes[1].set_ylabel('$f_X(x)$')
axes[1].set_title(f'Marginal X\n$E[X]={EX1:.3f}$,  $\\sigma_X={np.sqrt(VarX1):.3f}$')
for xi, pi in zip(vals, fx1):
    axes[1].text(xi, pi+0.008, f'{pi:.3f}', ha='center', fontsize=10)

# Marginal Y
axes[2].bar(vals, fy1, color='tomato', edgecolor='black', alpha=0.82, width=0.5)
axes[2].set_xticks(vals); axes[2].set_xlabel('y'); axes[2].set_ylabel('$f_Y(y)$')
axes[2].set_title(f'Marginal Y\n$E[Y]={EY1:.3f}$,  $\\sigma_Y={np.sqrt(VarY1):.3f}$')
for yi, pi in zip(vals, fy1):
    axes[2].text(yi, pi+0.008, f'{pi:.3f}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig('fig_conjunta_discreta1.png', dpi=150, bbox_inches='tight')
plt.close()
print("→ fig_conjunta_discreta1.png guardada")

# ============================================================
# CASO DISCRETO – APLICACIÓN 2
# Fallas en sistemas hidráulico (X) y eléctrico (Y)
# ============================================================
print("\n── Caso Discreto | Aplicación 2 ──")
print("Fallas semanales: Sistema Hidráulico (X) y Eléctrico (Y)")

joint_d2 = np.array([
    [0.30, 0.10, 0.05],
    [0.20, 0.15, 0.05],
    [0.05, 0.05, 0.05],
])

print(f"\nSuma total: {joint_d2.sum():.4f}")

fx2 = joint_d2.sum(axis=1)
fy2 = joint_d2.sum(axis=0)
print(f"f_X: {fx2}")
print(f"f_Y: {fy2}")

EX2     = np.dot(vals, fx2)
EY2     = np.dot(vals, fy2)
EX2_sq  = np.dot(vals**2, fx2)
EY2_sq  = np.dot(vals**2, fy2)
VarX2   = EX2_sq - EX2**2
VarY2   = EY2_sq - EY2**2
EXY2    = sum(vals[i]*vals[j]*joint_d2[i,j]
              for i in range(3) for j in range(3))
CovXY2  = EXY2 - EX2*EY2
rho2    = CovXY2 / np.sqrt(VarX2 * VarY2)

# Probabilidad condicional P(X=0 | Y=0)
PX0_dado_Y0 = joint_d2[0,0] / fy2[0]

print(f"E[X]={EX2:.4f}  E[Y]={EY2:.4f}")
print(f"Var(X)={VarX2:.4f}  Var(Y)={VarY2:.4f}")
print(f"Cov(X,Y)={CovXY2:.4f}  ρ={rho2:.4f}")
print(f"P(X=0|Y=0) = f(0,0)/fY(0) = {PX0_dado_Y0:.4f}")

# ── Figura 2 ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
fig.suptitle('Caso Discreto – Aplicación 2: Fallas en Sistemas Industriales',
             fontsize=13, fontweight='bold', y=1.01)

im2 = axes[0].imshow(joint_d2, cmap='Blues', vmin=0, vmax=0.32)
axes[0].set_xticks([0,1,2]); axes[0].set_yticks([0,1,2])
axes[0].set_xticklabels(['0','1','2'])
axes[0].set_yticklabels(['0','1','2'])
axes[0].set_xlabel('Y (Sistema Eléctrico)')
axes[0].set_ylabel('X (Sistema Hidráulico)')
axes[0].set_title('Distribución Conjunta $f(x,y)$')
for i in range(3):
    for j in range(3):
        axes[0].text(j, i, f'{joint_d2[i,j]:.2f}',
                     ha='center', va='center', fontsize=13, fontweight='bold')
plt.colorbar(im2, ax=axes[0], shrink=0.85)

axes[1].bar(vals, fx2, color='royalblue', edgecolor='black', alpha=0.82, width=0.5)
axes[1].set_xticks(vals); axes[1].set_xlabel('x'); axes[1].set_ylabel('$f_X(x)$')
axes[1].set_title(f'Marginal X\n$E[X]={EX2:.3f}$,  $\\sigma_X={np.sqrt(VarX2):.3f}$')
for xi, pi in zip(vals, fx2):
    axes[1].text(xi, pi+0.008, f'{pi:.3f}', ha='center', fontsize=10)

axes[2].bar(vals, fy2, color='cornflowerblue', edgecolor='black', alpha=0.82, width=0.5)
axes[2].set_xticks(vals); axes[2].set_xlabel('y'); axes[2].set_ylabel('$f_Y(y)$')
axes[2].set_title(f'Marginal Y\n$E[Y]={EY2:.3f}$,  $\\sigma_Y={np.sqrt(VarY2):.3f}$')
for yi, pi in zip(vals, fy2):
    axes[2].text(yi, pi+0.008, f'{pi:.3f}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig('fig_conjunta_discreta2.png', dpi=150, bbox_inches='tight')
plt.close()
print("→ fig_conjunta_discreta2.png guardada")

# ============================================================
# CASO CONTINUO – APLICACIÓN 1
# f(x,y) = 2·e^{-x}·e^{-2y},  x>0, y>0
# X~Exp(1): vida útil componente A
# Y~Exp(2): vida útil componente B
# ============================================================
print("\n── Caso Continuo | Aplicación 1 ──")
print("f(x,y) = 2·exp(-x)·exp(-2y),  x,y > 0")

def f_c1(y, x): return 2*np.exp(-x)*np.exp(-2*y)

total_c1, _ = dblquad(f_c1, 0, 15, 0, 15)
print(f"Integral total (verificación): {total_c1:.6f}")

# Marginales: f_X(x) = e^(-x), f_Y(y) = 2e^(-2y)
EX_c1 = 1.0;   VarX_c1 = 1.0    # Exp(λ=1)
EY_c1 = 0.5;   VarY_c1 = 0.25   # Exp(λ=2)
print(f"E[X]={EX_c1}  E[Y]={EY_c1}")
print(f"Var(X)={VarX_c1}  Var(Y)={VarY_c1}")

P_X_gt1  = np.exp(-1)
P_Y_gt05 = np.exp(-1)          # e^{-2·0.5}
P_joint, _ = dblquad(f_c1, 1, 20, 0.5, 20)
print(f"P(X>1)    = e^(-1)   = {P_X_gt1:.6f}")
print(f"P(Y>0.5)  = e^(-1)   = {P_Y_gt05:.6f}")
print(f"P(X>1, Y>0.5) numérico = {P_joint:.6f}   teórico = {P_X_gt1*P_Y_gt05:.6f}")
print(f"Independientes: X e Y son independientes (f factoriza)")

# ── Figura 3 ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
fig.suptitle('Caso Continuo – Aplicación 1: Vida Útil de Componentes',
             fontsize=13, fontweight='bold', y=1.01)

# Curvas de nivel de f(x,y)
xg = np.linspace(0, 5, 250)
yg = np.linspace(0, 4, 250)
Xg, Yg = np.meshgrid(xg, yg)
Zg = 2*np.exp(-Xg)*np.exp(-2*Yg)
cp = axes[0].contourf(Xg, Yg, Zg, levels=20, cmap='magma_r')
axes[0].contour(Xg, Yg, Zg, levels=10, colors='k', linewidths=0.4, alpha=0.5)
plt.colorbar(cp, ax=axes[0], shrink=0.85)
axes[0].set_xlabel('x (años, comp. A)'); axes[0].set_ylabel('y (años, comp. B)')
axes[0].set_title('$f(x,y)=2e^{-x}e^{-2y}$\n(curvas de nivel)')

# Marginal X
xp = np.linspace(0, 6, 300)
axes[1].plot(xp, np.exp(-xp), 'b-', linewidth=2.2, label='$f_X(x)=e^{-x}$')
axes[1].fill_between(xp[xp>=1], np.exp(-xp[xp>=1]),
                      alpha=0.35, color='blue', label=f'P(X>1)={P_X_gt1:.4f}')
axes[1].axvline(1, color='navy', linestyle='--', alpha=0.7)
axes[1].set_xlabel('x (años)'); axes[1].set_ylabel('$f_X(x)$')
axes[1].set_title(f'Marginal X ~ Exp(1)\n$E[X]=1$ año')
axes[1].legend(fontsize=9); axes[1].set_xlim(0, 6)

# Marginal Y
yp = np.linspace(0, 4, 300)
axes[2].plot(yp, 2*np.exp(-2*yp), 'r-', linewidth=2.2, label='$f_Y(y)=2e^{-2y}$')
axes[2].fill_between(yp[yp>=0.5], 2*np.exp(-2*yp[yp>=0.5]),
                      alpha=0.35, color='red', label=f'P(Y>0.5)={P_Y_gt05:.4f}')
axes[2].axvline(0.5, color='darkred', linestyle='--', alpha=0.7)
axes[2].set_xlabel('y (años)'); axes[2].set_ylabel('$f_Y(y)$')
axes[2].set_title(f'Marginal Y ~ Exp(2)\n$E[Y]=0.5$ años')
axes[2].legend(fontsize=9); axes[2].set_xlim(0, 4)

plt.tight_layout()
plt.savefig('fig_conjunta_continua1.png', dpi=150, bbox_inches='tight')
plt.close()
print("→ fig_conjunta_continua1.png guardada")

# ============================================================
# CASO CONTINUO – APLICACIÓN 2
# f(x,y) = 3x,  0 ≤ y ≤ x ≤ 1
# Control de calidad: fracción de impurezas en materiales A y B
# ============================================================
print("\n── Caso Continuo | Aplicación 2 ──")
print("f(x,y) = 3x,  0 ≤ y ≤ x ≤ 1")

def f_c2(y, x): return 3*x

total_c2, _ = dblquad(f_c2, 0, 1, 0, lambda x: x)
print(f"Integral total (verificación): {total_c2:.6f}")

# Marginales analíticas
# f_X(x) = 3x²     → E[X] = 3/4
# f_Y(y) = (3/2)(1-y²)  → E[Y] = 3/8
EX_c2 = 3/4
EY_c2 = 3/8

EX2_c2, _ = dblquad(lambda y,x: x**2 * 3*x, 0,1, 0, lambda x:x)
EY2_c2, _ = dblquad(lambda y,x: y**2 * 3*x, 0,1, 0, lambda x:x)
VarX_c2 = EX2_c2 - EX_c2**2   # = 3/5 - 9/16 = 3/80
VarY_c2 = EY2_c2 - EY_c2**2

EXY_c2, _ = dblquad(lambda y,x: x*y * 3*x, 0,1, 0, lambda x:x)
CovXY_c2  = EXY_c2 - EX_c2*EY_c2
rho_c2    = CovXY_c2 / np.sqrt(VarX_c2 * VarY_c2)

# P(X>0.6, Y<0.3): región válida porque x>0.6>0.3>y satisface y≤x
P_c2_analitico = 0.9 * (0.5 - 0.6**2/2)   # 0.9*(0.5-0.18) = 0.288
P_c2_numerico, _ = dblquad(f_c2, 0.6, 1, 0, 0.3)

print(f"E[X]={EX_c2:.4f}  E[Y]={EY_c2:.4f}")
print(f"Var(X)={VarX_c2:.4f}  Var(Y)={VarY_c2:.4f}")
print(f"Cov(X,Y)={CovXY_c2:.4f}  ρ={rho_c2:.4f}")
print(f"P(X>0.6,Y<0.3) analítico={P_c2_analitico:.4f}  numérico={P_c2_numerico:.4f}")

# ── Figura 4 ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
fig.suptitle('Caso Continuo – Aplicación 2: Fracción de Impurezas',
             fontsize=13, fontweight='bold', y=1.01)

# Región y densidad
n = 200
xr = np.linspace(0, 1, n)
yr = np.linspace(0, 1, n)
Xr, Yr = np.meshgrid(xr, yr)
Zr = np.where(Yr <= Xr, 3*Xr, np.nan)
cp2 = axes[0].contourf(Xr, Yr, Zr, levels=20, cmap='hot_r')
axes[0].plot([0,1],[0,1], 'k--', linewidth=1.5, label='$y=x$ (frontera)')
axes[0].fill_between([0.6,1], [0,0], [0.3,0.3], alpha=0.35, color='cyan',
                      label=f'$P={P_c2_analitico:.3f}$')
axes[0].set_xlabel('x (Material A)'); axes[0].set_ylabel('y (Material B)')
axes[0].set_title('$f(x,y)=3x,\\ 0\\leq y\\leq x\\leq 1$')
axes[0].legend(fontsize=8); plt.colorbar(cp2, ax=axes[0], shrink=0.85)
axes[0].set_xlim(0,1); axes[0].set_ylim(0,1)

# Marginal X
xp2 = np.linspace(0, 1, 300)
axes[1].plot(xp2, 3*xp2**2, 'g-', linewidth=2.2)
axes[1].fill_between(xp2, 3*xp2**2, alpha=0.3, color='green')
axes[1].set_xlabel('x'); axes[1].set_ylabel('$f_X(x)$')
axes[1].set_title(f'Marginal X\n$f_X(x)=3x^2$,  $E[X]={EX_c2:.4f}$')

# Marginal Y
yp2 = np.linspace(0, 1, 300)
axes[2].plot(yp2, 1.5*(1-yp2**2), 'm-', linewidth=2.2)
axes[2].fill_between(yp2, 1.5*(1-yp2**2), alpha=0.3, color='purple')
axes[2].set_xlabel('y'); axes[2].set_ylabel('$f_Y(y)$')
axes[2].set_title(f'Marginal Y\n$f_Y(y)=\\frac{{3}}{{2}}(1-y^2)$,  $E[Y]={EY_c2:.4f}$')

plt.tight_layout()
plt.savefig('fig_conjunta_continua2.png', dpi=150, bbox_inches='tight')
plt.close()
print("→ fig_conjunta_continua2.png guardada")

# ============================================================
print("\n" + separador)
print("  PARTE II: DISTRIBUCIONES DE PROBABILIDAD")
print(separador)

# ============================================================
# DISTRIBUCIÓN BINOMIAL
# ============================================================
print("\n── Distribución BINOMIAL ──")

# Ejercicio Teórico 1: n=20, p=0.04
n1, p1 = 20, 0.04
Xb1 = binom(n1, p1)
print(f"\nEjercicio 1: X ~ B({n1}, {p1})")
print(f"  E[X] = np = {n1*p1:.4f}")
print(f"  Var(X) = np(1-p) = {n1*p1*(1-p1):.4f}")
print(f"  P(X=0) = {Xb1.pmf(0):.6f}")
print(f"  P(X=1) = {Xb1.pmf(1):.6f}")
print(f"  P(X=2) = {Xb1.pmf(2):.6f}")
print(f"  P(X≤2) = {Xb1.cdf(2):.6f}")

# Ejercicio Teórico 2: n=15, p=0.08
n2, p2 = 15, 0.08
Xb2 = binom(n2, p2)
print(f"\nEjercicio 2: X ~ B({n2}, {p2})")
print(f"  E[X] = {n2*p2:.4f},  Var(X) = {n2*p2*(1-p2):.4f}")
print(f"  P(X=0) = {Xb2.pmf(0):.6f}")
print(f"  P(X=1) = {Xb2.pmf(1):.6f}")
print(f"  P(X=2) = {Xb2.pmf(2):.6f}")
print(f"  P(X=3) = {Xb2.pmf(3):.6f}")
print(f"  P(X≤3) [sistema funciona] = {Xb2.cdf(3):.6f}")

# ── Figura 5 ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Distribución Binomial – Validación Python',
             fontsize=13, fontweight='bold')

datos_bin = [
    (n1, p1, 'steelblue',
     f'X~B({n1},{p1})  –  Defectos en muestra\n'
     f'$E[X]={n1*p1:.2f}$, $\\sigma={np.sqrt(n1*p1*(1-p1)):.3f}$'),
    (n2, p2, 'darkorange',
     f'X~B({n2},{p2})  –  Sensores fallidos\n'
     f'$E[X]={n2*p2:.2f}$, $\\sigma={np.sqrt(n2*p2*(1-p2)):.3f}$'),
]

for ax, (n, p, color, titulo) in zip(axes, datos_bin):
    k_max = 12
    k = np.arange(0, k_max+1)
    pmf_vals = binom.pmf(k, n, p)
    cdf_vals = binom.cdf(k, n, p)

    ax.bar(k, pmf_vals, color=color, edgecolor='black',
           alpha=0.75, width=0.55, label='PMF $P(X=k)$', zorder=3)
    ax2 = ax.twinx()
    ax2.step(k, cdf_vals, 'k-', linewidth=2, where='mid', label='CDF $F(k)$')
    ax2.set_ylabel('$F(k)$  (CDF)', color='black'); ax2.set_ylim(0, 1.12)
    ax2.tick_params(axis='y', labelcolor='black')

    ax.set_xlabel('k'); ax.set_ylabel('$P(X=k)$', color=color)
    ax.tick_params(axis='y', labelcolor=color)
    ax.set_title(titulo); ax.set_xticks(k)

    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labs1+labs2, fontsize=9, loc='upper right')

plt.tight_layout()
plt.savefig('fig_binomial.png', dpi=150, bbox_inches='tight')
plt.close()
print("→ fig_binomial.png guardada")

# ============================================================
# DISTRIBUCIÓN POISSON
# ============================================================
print("\n── Distribución POISSON ──")

# Ejercicio 1: λ=2 (defectos/metro de soldadura)
lam_p1 = 2.0
Xp1 = poisson(lam_p1)
print(f"\nEjercicio 1: X ~ Poisson({lam_p1})")
print(f"  E[X] = Var(X) = {lam_p1}")
for k in range(6):
    print(f"  P(X={k}) = {Xp1.pmf(k):.6f}")
print(f"  P(X≤3) = {Xp1.cdf(3):.6f}")
print(f"  P(X>4) = {1-Xp1.cdf(4):.6f}")

# Ejercicio 2: λ=0.5 (averías/turno)
lam_p2 = 0.5
Xp2 = poisson(lam_p2)
print(f"\nEjercicio 2: X ~ Poisson({lam_p2})")
print(f"  P(X=0) = {Xp2.pmf(0):.6f}")
print(f"  P(X=1) = {Xp2.pmf(1):.6f}")
print(f"  P(X≥2) = {1-Xp2.cdf(1):.6f}")

# ── Figura 6 ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Distribución de Poisson – Validación Python',
             fontsize=13, fontweight='bold')

datos_pois = [
    (lam_p1, 'forestgreen',
     f'X~Pois({lam_p1})  –  Defectos/metro soldadura\n'
     f'$E[X]=\\lambda={lam_p1}$, $\\sigma={np.sqrt(lam_p1):.3f}$'),
    (lam_p2, 'purple',
     f'X~Pois({lam_p2})  –  Averías/turno industrial\n'
     f'$E[X]=\\lambda={lam_p2}$, $\\sigma={np.sqrt(lam_p2):.3f}$'),
]
for ax, (lam, color, titulo) in zip(axes, datos_pois):
    k = np.arange(0, 11)
    pmf_vals = poisson.pmf(k, lam)
    cdf_vals = poisson.cdf(k, lam)

    ax.bar(k, pmf_vals, color=color, edgecolor='black',
           alpha=0.75, width=0.55, label='PMF', zorder=3)
    ax2 = ax.twinx()
    ax2.step(k, cdf_vals, 'k-', linewidth=2, where='mid', label='CDF')
    ax2.set_ylabel('$F(k)$  (CDF)', color='black'); ax2.set_ylim(0, 1.12)

    ax.set_xlabel('k'); ax.set_ylabel('$P(X=k)$', color=color)
    ax.tick_params(axis='y', labelcolor=color)
    ax.set_title(titulo)

    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labs1+labs2, fontsize=9, loc='upper right')

plt.tight_layout()
plt.savefig('fig_poisson.png', dpi=150, bbox_inches='tight')
plt.close()
print("→ fig_poisson.png guardada")

# ============================================================
# DISTRIBUCIÓN NORMAL
# ============================================================
print("\n── Distribución NORMAL ──")

# Ejercicio 1: X ~ N(50, 0.5²) – diámetro de eje CNC
mu1, sig1 = 50.0, 0.5
Xn1 = norm(mu1, sig1)
P_rango1   = Xn1.cdf(50.5) - Xn1.cdf(49.5)
P_gt508    = 1 - Xn1.cdf(50.8)
P_lt49     = Xn1.cdf(49.0)
z_50p5     = (50.5 - mu1)/sig1
print(f"\nEjercicio 1: X ~ N({mu1}, {sig1}²)")
print(f"  P(49.5≤X≤50.5) = P(-1≤Z≤1) = {P_rango1:.6f}")
print(f"  P(X>50.8) = P(Z>{(50.8-mu1)/sig1:.1f}) = {P_gt508:.6f}")
print(f"  P(X<49)   = P(Z<{(49-mu1)/sig1:.1f}) = {P_lt49:.6f}")

# Ejercicio 2: X ~ N(450, 30²) – resistencia a tracción
mu2, sig2 = 450.0, 30.0
Xn2 = norm(mu2, sig2)
P_gt500  = 1 - Xn2.cdf(500)
P_rango2 = Xn2.cdf(480) - Xn2.cdf(420)
x_p95    = Xn2.ppf(0.95)   # percentil 95
print(f"\nEjercicio 2: X ~ N({mu2}, {sig2}²)")
print(f"  P(X>500) = P(Z>{(500-mu2)/sig2:.3f}) = {P_gt500:.6f}")
print(f"  P(420≤X≤480) = {P_rango2:.6f}")
print(f"  Percentil 95 (P(X>x)=0.05): x = {x_p95:.4f} MPa")

# ── Figura 7 ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Distribución Normal – Validación Python',
             fontsize=13, fontweight='bold')

# Eje 1 – Diámetro de eje
xp = np.linspace(48, 52, 500)
ax = axes[0]
ax.plot(xp, Xn1.pdf(xp), 'b-', linewidth=2.5, label='$f(x)$')
x_fill = np.linspace(49.5, 50.5, 200)
ax.fill_between(x_fill, Xn1.pdf(x_fill), alpha=0.4, color='steelblue',
                label=f'P[49.5,50.5]={P_rango1:.4f}')
x_fill2 = np.linspace(50.8, 52, 150)
ax.fill_between(x_fill2, Xn1.pdf(x_fill2), alpha=0.45, color='red',
                label=f'P(X>50.8)={P_gt508:.4f}')
ax.axvline(mu1, color='black', linestyle='--', alpha=0.5, label=f'μ={mu1}')
ax.set_xlabel('Diámetro (mm)'); ax.set_ylabel('$f(x)$')
ax.set_title(f'$X\\sim N({mu1},\\,{sig1}^2)$\nDiámetro de eje CNC')
ax.legend(fontsize=8.5)

# Eje 2 – Resistencia
xp2 = np.linspace(330, 570, 500)
ax2 = axes[1]
ax2.plot(xp2, Xn2.pdf(xp2), 'g-', linewidth=2.5, label='$f(x)$')
x_fill3 = np.linspace(420, 480, 200)
ax2.fill_between(x_fill3, Xn2.pdf(x_fill3), alpha=0.4, color='green',
                 label=f'P[420,480]={P_rango2:.4f}')
x_fill4 = np.linspace(500, 570, 150)
ax2.fill_between(x_fill4, Xn2.pdf(x_fill4), alpha=0.45, color='red',
                 label=f'P(X>500)={P_gt500:.4f}')
ax2.axvline(x_p95, color='purple', linestyle='--',
            label=f'$P_{{95}}={x_p95:.1f}$ MPa')
ax2.set_xlabel('Resistencia (MPa)'); ax2.set_ylabel('$f(x)$')
ax2.set_title(f'$X\\sim N({mu2},\\,{sig2}^2)$\nResistencia a la tracción')
ax2.legend(fontsize=8.5)

plt.tight_layout()
plt.savefig('fig_normal.png', dpi=150, bbox_inches='tight')
plt.close()
print("→ fig_normal.png guardada")

# ============================================================
# DISTRIBUCIÓN EXPONENCIAL
# ============================================================
print("\n── Distribución EXPONENCIAL ──")

# Ejercicio 1: λ=0.2  (vida útil motor, años)
lam_e1 = 0.2
P_gt5      = np.exp(-lam_e1*5)
P_2_a_8    = np.exp(-lam_e1*2) - np.exp(-lam_e1*8)
mediana_e1 = np.log(2)/lam_e1
# Propiedad sin memoria: P(X>7|X>2) = P(X>5)
P_sm = np.exp(-lam_e1*5)
print(f"\nEjercicio 1: X ~ Exp({lam_e1})  [E[X]=1/λ={1/lam_e1} años]")
print(f"  E[X]={1/lam_e1:.4f},  Var(X)={1/lam_e1**2:.4f}")
print(f"  P(X>5)       = e^(-1)     = {P_gt5:.6f}")
print(f"  P(2<X<8)     = {P_2_a_8:.6f}")
print(f"  Mediana      = ln(2)/λ    = {mediana_e1:.4f} años")
print(f"  P(X>7|X>2)   = P(X>5)    = {P_sm:.6f}  (propiedad sin memoria)")

# Ejercicio 2: λ=3  (tiempo entre llegadas a inspección, minutos)
lam_e2 = 3.0
P_lt05   = 1 - np.exp(-lam_e2*0.5)
P_gt1    = np.exp(-lam_e2*1)
mediana_e2 = np.log(2)/lam_e2
print(f"\nEjercicio 2: X ~ Exp({lam_e2})  [E[X]={1/lam_e2:.4f} min]")
print(f"  E[X]={1/lam_e2:.4f},  Var(X)={1/lam_e2**2:.4f}")
print(f"  P(X<0.5) = {P_lt05:.6f}")
print(f"  P(X>1)   = {P_gt1:.6f}")
print(f"  Mediana  = {mediana_e2:.4f} min")

# ── Figura 8 ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Distribución Exponencial – Validación Python',
             fontsize=13, fontweight='bold')

# Eje 1 – Vida útil motor
xp_e1 = np.linspace(0, 25, 500)
pdf_e1 = lam_e1*np.exp(-lam_e1*xp_e1)
ax = axes[0]
ax.plot(xp_e1, pdf_e1, 'b-', linewidth=2.5, label=f'$f(x)={lam_e1}e^{{-{lam_e1}x}}$')
ax.fill_between(xp_e1[xp_e1>=5], pdf_e1[xp_e1>=5],
                alpha=0.35, color='steelblue', label=f'P(X>5)={P_gt5:.4f}')
mask = (xp_e1 >= 2) & (xp_e1 <= 8)
ax.fill_between(xp_e1[mask], pdf_e1[mask],
                alpha=0.35, color='green', label=f'P(2<X<8)={P_2_a_8:.4f}')
ax.axvline(mediana_e1, color='purple', linestyle='--',
           label=f'Mediana={mediana_e1:.2f}')
ax.set_xlabel('x (años)'); ax.set_ylabel('$f(x)$')
ax.set_title(f'$X\\sim\\mathrm{{Exp}}({lam_e1})$\nVida útil motor eléctrico')
ax.legend(fontsize=8.5)

# Eje 2 – Tiempo entre llegadas
xp_e2 = np.linspace(0, 2.5, 500)
pdf_e2 = lam_e2*np.exp(-lam_e2*xp_e2)
ax2 = axes[1]
ax2.plot(xp_e2, pdf_e2, 'r-', linewidth=2.5, label=f'$f(x)={lam_e2}e^{{-{lam_e2}x}}$')
ax2.fill_between(xp_e2[xp_e2<=0.5], pdf_e2[xp_e2<=0.5],
                 alpha=0.35, color='orange', label=f'P(X<0.5)={P_lt05:.4f}')
ax2.fill_between(xp_e2[xp_e2>=1], pdf_e2[xp_e2>=1],
                 alpha=0.35, color='red', label=f'P(X>1)={P_gt1:.4f}')
ax2.axvline(mediana_e2, color='purple', linestyle='--',
            label=f'Mediana={mediana_e2:.3f}')
ax2.set_xlabel('x (minutos)'); ax2.set_ylabel('$f(x)$')
ax2.set_title(f'$X\\sim\\mathrm{{Exp}}({lam_e2})$\nTiempo entre llegadas a inspección')
ax2.legend(fontsize=8.5)

plt.tight_layout()
plt.savefig('fig_exponencial.png', dpi=150, bbox_inches='tight')
plt.close()
print("→ fig_exponencial.png guardada")

# ── Resumen final ────────────────────────────────────────────
print("\n" + separador)
print("  TODAS LAS FIGURAS GENERADAS EXITOSAMENTE")
print(separador)
figuras = [
    'fig_conjunta_discreta1.png',
    'fig_conjunta_discreta2.png',
    'fig_conjunta_continua1.png',
    'fig_conjunta_continua2.png',
    'fig_binomial.png',
    'fig_poisson.png',
    'fig_normal.png',
    'fig_exponencial.png',
]
for f in figuras:
    print(f"  ✓ {f}")
print(separador)