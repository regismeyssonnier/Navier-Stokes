import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.ndimage import convolve

# ============================================================
# PARTIE 1 : CRÉATION D'UN TOURBILLON EN SPIRALE
# ============================================================

# Grille 2D
N = 200
x = np.linspace(-5, 5, N)
y = np.linspace(-5, 5, N)
X, Y = np.meshgrid(x, y)
R = np.sqrt(X**2 + Y**2)
Theta = np.arctan2(Y, X)

# Champ de vitesse : tourbillon spiralant
# Combinaison d'une rotation solide et d'un écoulement radial
vortex_strength = 3.0
spiral_strength = 1.5

# Vitesse azimutale (rotation)
v_theta = vortex_strength * R / (1 + R**2)

# Vitesse radiale (spirale vers l'intérieur)
v_r = -spiral_strength * R / (1 + R**2)

# Conversion en coordonnées cartésiennes
Vx = v_r * np.cos(Theta) - v_theta * np.sin(Theta)
Vy = v_r * np.sin(Theta) + v_theta * np.cos(Theta)

# Masquer les vitesses trop grandes près du centre
mask = R < 0.1
Vx[mask] = 0
Vy[mask] = 0

# ============================================================
# PARTIE 2 : VISUALISATION DU TOURBILLON SPIRALANT
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# --- Sous-figure 1 : Champ de vecteurs ---
ax1 = axes[0]
skip = 8
ax1.quiver(X[::skip, ::skip], Y[::skip, ::skip], 
           Vx[::skip, ::skip], Vy[::skip, ::skip],
           color='royalblue', alpha=0.7, scale=40)
ax1.set_title('Champ de vitesse : tourbillon spiralant', fontsize=14)
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_aspect('equal')
ax1.grid(True, alpha=0.3)

# --- Sous-figure 2 : Lignes de courant ---
ax2 = axes[1]
# Tracer quelques lignes de courant en partant de points éloignés
theta_start = np.linspace(0, 2*np.pi, 12, endpoint=False)
r_starts = [4.5, 3.5, 2.5, 1.5]
colors = plt.cm.plasma(np.linspace(0, 1, len(r_starts)))

for j, r0 in enumerate(r_starts):
    for th0 in theta_start:
        x0, y0 = r0 * np.cos(th0), r0 * np.sin(th0)
        # Intégration simple des lignes de courant
        points_x, points_y = [x0], [y0]
        for _ in range(500):
            xi, yi = points_x[-1], points_y[-1]
            ri = np.sqrt(xi**2 + yi**2)
            if ri < 0.05 or ri > 5:
                break
            thi = np.arctan2(yi, xi)
            vri = -spiral_strength * ri / (1 + ri**2)
            vthi = vortex_strength * ri / (1 + ri**2)
            vxi = vri * np.cos(thi) - vthi * np.sin(thi)
            vyi = vri * np.sin(thi) + vthi * np.cos(thi)
            dt_line = 0.05 / np.sqrt(vxi**2 + vyi**2)
            points_x.append(xi + vxi * dt_line)
            points_y.append(yi + vyi * dt_line)
        ax2.plot(points_x, points_y, color=colors[j], alpha=0.6, linewidth=1)

ax2.set_title('Lignes de courant : spirales convergentes', fontsize=14)
ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_aspect('equal')
ax2.grid(True, alpha=0.3)
ax2.set_xlim(-5, 5)
ax2.set_ylim(-5, 5)

# --- Sous-figure 3 : Vorticité (rotation locale) ---
ax3 = axes[2]
# Calcul de la vorticité : omega = dv_y/dx - dv_x/dy
dVy_dx = np.gradient(Vy, x, axis=1)
dVx_dy = np.gradient(Vx, y, axis=0)
vorticity = dVy_dx - dVx_dy

im = ax3.imshow(vorticity, extent=[-5, 5, -5, 5], origin='lower', 
                cmap='RdBu_r', vmin=-5, vmax=5, aspect='equal')
ax3.set_title('Vorticité (tourbillon local)', fontsize=14)
ax3.set_xlabel('X')
ax3.set_ylabel('Y')
plt.colorbar(im, ax=ax3, label='Vorticité (s⁻¹)')

plt.suptitle('Tourbillon spiralant : un écoulement de Navier-Stokes', 
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================================
# PARTIE 3 : LE TERME NON LINÉAIRE (v·∇)v CALCULÉ EXPLICITEMENT
# ============================================================

# Calcul des gradients de vitesse
dVx_dx = np.gradient(Vx, x, axis=1)
dVx_dy = np.gradient(Vx, y, axis=0)
dVy_dx = np.gradient(Vy, x, axis=1)
dVy_dy = np.gradient(Vy, y, axis=0)

# Terme non linéaire : (v·∇)v
nonlinear_x = Vx * dVx_dx + Vy * dVx_dy
nonlinear_y = Vx * dVy_dx + Vy * dVy_dy

# Terme visqueux : ν Δv (on prend ν = 0.1)
nu = 0.1
laplacian_vx = np.gradient(np.gradient(Vx, x, axis=1), x, axis=1) + \
               np.gradient(np.gradient(Vx, y, axis=0), y, axis=0)
laplacian_vy = np.gradient(np.gradient(Vy, x, axis=1), x, axis=1) + \
               np.gradient(np.gradient(Vy, y, axis=0), y, axis=0)

viscous_x = nu * laplacian_vx
viscous_y = nu * laplacian_vy

# ============================================================
# PARTIE 4 : VISUALISATION TERME NON LINÉAIRE vs VISQUEUX
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Module du terme non linéaire
nl_magnitude = np.sqrt(nonlinear_x**2 + nonlinear_y**2)
im0 = axes[0].imshow(nl_magnitude, extent=[-5, 5, -5, 5], origin='lower',
                     cmap='hot', aspect='equal')
axes[0].set_title('|(v·∇)v| : Force non linéaire', fontsize=14)
axes[0].set_xlabel('X'); axes[0].set_ylabel('Y')
plt.colorbar(im0, ax=axes[0], label='Accélération (m/s²)')

# Module du terme visqueux
visc_magnitude = np.sqrt(viscous_x**2 + viscous_y**2)
im1 = axes[1].imshow(visc_magnitude, extent=[-5, 5, -5, 5], origin='lower',
                     cmap='Blues', aspect='equal')
axes[1].set_title('|νΔv| : Force visqueuse (lissage)', fontsize=14)
axes[1].set_xlabel('X'); axes[1].set_ylabel('Y')
plt.colorbar(im1, ax=axes[1], label='Accélération (m/s²)')

# Rapport non linéaire / visqueux (local)
ratio = np.divide(nl_magnitude, visc_magnitude + 1e-10)
ratio = np.clip(ratio, 0, 5)
im2 = axes[2].imshow(ratio, extent=[-5, 5, -5, 5], origin='lower',
                     cmap='RdYlGn_r', aspect='equal', vmin=0, vmax=5)
axes[2].set_title('Rapport |NL| / |Visqueux|', fontsize=14)
axes[2].set_xlabel('X'); axes[2].set_ylabel('Y')
cbar = plt.colorbar(im2, ax=axes[2], label='Rapport')
cbar.set_ticks([0, 1, 2, 3, 4, 5])

plt.suptitle('Compétition Non-linéarité vs Viscosité dans le tourbillon spiralant',
             fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================================
# PARTIE 5 : TENTATIVE DE "DÉCROISAGE EN SPIRALE"
# ============================================================

print("="*60)
print("TENTATIVE DE DÉCROISAGE EN SPIRALE")
print("="*60)

# Passage en coordonnées polaires (la "spirale" simplifiée)
# En polaires : v = (v_r, v_θ)
# Le terme non linéaire en polaires a une forme spéciale

# Calcul des dérivées en coordonnées polaires
dv_r_dr = np.gradient(v_r.flatten(), R.flatten()).reshape(N, N)
dv_theta_dr = np.gradient(v_theta.flatten(), R.flatten()).reshape(N, N)
dv_r_dtheta = np.gradient(v_r, Theta[0,:], axis=1)
dv_theta_dtheta = np.gradient(v_theta, Theta[0,:], axis=1)

# Terme non linéaire en coordonnées polaires
# (v·∇)v en polaires : 
#   composante radiale : v_r * ∂v_r/∂r + (v_θ/r) * ∂v_r/∂θ - v_θ²/r
#   composante tangentielle : v_r * ∂v_θ/∂r + (v_θ/r) * ∂v_θ/∂θ + v_r*v_θ/r
R_safe = R + 1e-10  # éviter division par zéro

nl_r = v_r * dv_r_dr + (v_theta / R_safe) * dv_r_dtheta - v_theta**2 / R_safe
nl_theta = v_r * dv_theta_dr + (v_theta / R_safe) * dv_theta_dtheta + v_r * v_theta / R_safe

# Les termes "croisés" en polaires
cross_term_r = - v_theta**2 / R_safe
cross_term_theta = v_r * v_theta / R_safe

# Visualisation des termes croisés en polaires
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

im0 = axes[0].imshow(nl_r, extent=[-5, 5, -5, 5], origin='lower',
                     cmap='RdBu_r', aspect='equal')
axes[0].set_title('Terme NL radial (coords polaires)', fontsize=13)
plt.colorbar(im0, ax=axes[0])

im1 = axes[1].imshow(nl_theta, extent=[-5, 5, -5, 5], origin='lower',
                     cmap='RdBu_r', aspect='equal')
axes[1].set_title('Terme NL tangentiel (coords polaires)', fontsize=13)
plt.colorbar(im1, ax=axes[1])

# Le terme qui "décroise" le mieux : la force centripète
im2 = axes[2].imshow(cross_term_r, extent=[-5, 5, -5, 5], origin='lower',
                     cmap='coolwarm', aspect='equal')
axes[2].set_title('Terme centripète : -v_θ²/r', fontsize=13)
axes[2].set_xlabel('X'); axes[2].set_ylabel('Y')
plt.colorbar(im2, ax=axes[2])

plt.suptitle('Décroisage partiel en coordonnées polaires (spirales)',
             fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()

print("""
RÉSULTAT DU DÉCROISAGE EN SPIRALE :
--------------------------------------
✅ En coordonnées polaires, la structure est PLUS CLAIRE :
   - Le terme -v_θ²/r apparaît explicitement (force centripète)
   - Les couplages sont réduits MAIS PAS ÉLIMINÉS

❌ Il reste des termes croisés :
   - v_r * ∂v_θ/∂r  (transport radial du moment angulaire)
   - (v_θ/r) * ∂v_r/∂θ  (asymétries azimutales)
   
💡 CONCLUSION : La spirale simplifie le problème, 
   mais ne l'élimine pas. La turbulence 3D ajoute 
   l'étirement (stretching) qui est le vrai coupable.
""")

# ============================================================
# PARTIE 6 : ANIMATION DU TOURBILLON
# ============================================================

print("Création de l'animation du tourbillon...")
fig_anim, ax_anim = plt.subplots(figsize=(8, 8))

# Création de particules pour visualiser le mouvement
n_particles = 500
particles_r = np.random.uniform(0.5, 4.5, n_particles)
particles_theta = np.random.uniform(0, 2*np.pi, n_particles)
particles_x = particles_r * np.cos(particles_theta)
particles_y = particles_r * np.sin(particles_theta)

scat = ax_anim.scatter(particles_x, particles_y, c=particles_theta, 
                       cmap='hsv', s=20, alpha=0.8, vmin=0, vmax=2*np.pi)
ax_anim.set_xlim(-5, 5)
ax_anim.set_ylim(-5, 5)
ax_anim.set_aspect('equal')
ax_anim.set_title('Tourbillon spiralant : particules entraînées', fontsize=14)
ax_anim.set_xlabel('X')
ax_anim.set_ylabel('Y')
ax_anim.grid(True, alpha=0.3)

def update(frame):
    global particles_x, particles_y, particles_r, particles_theta
    
    dt_anim = 0.05
    for _ in range(5):  # Sous-pas pour précision
        # Calculer les vitesses aux positions actuelles
        r = np.sqrt(particles_x**2 + particles_y**2)
        theta = np.arctan2(particles_y, particles_x)
        
        # Éviter le centre
        r_safe = np.maximum(r, 0.05)
        
        v_theta_i = vortex_strength * r_safe / (1 + r_safe**2)
        v_r_i = -spiral_strength * r_safe / (1 + r_safe**2)
        
        # Conversion en cartésien
        vx_i = v_r_i * np.cos(theta) - v_theta_i * np.sin(theta)
        vy_i = v_r_i * np.sin(theta) + v_theta_i * np.cos(theta)
        
        # Mise à jour des positions
        particles_x += vx_i * dt_anim
        particles_y += vy_i * dt_anim
    
    # Mise à jour des couleurs selon l'angle
    theta_now = np.arctan2(particles_y, particles_x)
    
    scat.set_offsets(np.c_[particles_x, particles_y])
    scat.set_array(theta_now % (2*np.pi))
    
    return scat,

ani = FuncAnimation(fig_anim, update, frames=200, interval=50, blit=True)

print("\n✨ Animation prête !")
print("💡 Observe comment les particules spiralent vers le centre.")
print("   C'est le terme (v·∇)v qui crée ce mouvement complexe.")
print("   En polaires, on 'décroise' partiellement, mais pas complètement.")
print("   En 3D, l'étirement des tourbillons rend le décroisage impossible.")

plt.show()