# -*- coding: latin -*-

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ============================================================
# PARAMÈTRES PHYSIQUES
# ============================================================
alpha = 0.01          # diffusivité thermique
Lx, Ly, Lz = 1.0, 1.0, 1.0   # dimensions du cube (mètres)
Nx, Ny, Nz = 30, 30, 30      # nombre de points dans chaque direction

dx = Lx / (Nx - 1)
dy = Ly / (Ny - 1)
dz = Lz / (Nz - 1)

# Critère de stabilité CFL pour la 3D
# dt <= dx^2 / (6 * alpha)  (le 6 vient des 3 dimensions * 2)
dt = 0.9 * (dx**2) / (6 * alpha)  # facteur 0.9 pour la sécurité
print(f"Pas de temps dt = {dt:.6f}")

# Nombre de pas de temps
Nt = 200
snapshot_interval = 20  # on sauvegarde tous les 20 pas

# ============================================================
# CONDITION INITIALE : boule chaude au centre
# ============================================================
u = np.zeros((Nx, Ny, Nz))

# Centre du cube
cx, cy, cz = Nx//2, Ny//2, Nz//2
# Rayon de la boule chaude (en nombre de points de grille)
radius = 5

# Création de la grille 3D
x = np.arange(Nx)
y = np.arange(Ny)
z = np.arange(Nz)
X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

# Distance au centre
dist = np.sqrt((X - cx)**2 + (Y - cy)**2 + (Z - cz)**2)

# Température initiale : 100°C dans la boule, 0 ailleurs
u[dist <= radius] = 100.0

# ============================================================
# FONCTION POUR UN PAS DE TEMPS (méthode explicite)
# ============================================================
def step_heat_3d(u, alpha, dx, dy, dz, dt):
    """
    Un pas de temps de l'équation de la chaleur 3D
    u_new = u + alpha*dt * (d²u/dx² + d²u/dy² + d²u/dz²)
    """
    u_new = u.copy()
    
    # Dérivées secondes par différences finies centrées
    # d²u/dx² ≈ (u[i+1,j,k] - 2*u[i,j,k] + u[i-1,j,k]) / dx²
    
    u_new[1:-1, 1:-1, 1:-1] = u[1:-1, 1:-1, 1:-1] + alpha * dt * (
        (u[2:, 1:-1, 1:-1] - 2*u[1:-1, 1:-1, 1:-1] + u[:-2, 1:-1, 1:-1]) / dx**2 +
        (u[1:-1, 2:, 1:-1] - 2*u[1:-1, 1:-1, 1:-1] + u[1:-1, :-2, 1:-1]) / dy**2 +
        (u[1:-1, 1:-1, 2:] - 2*u[1:-1, 1:-1, 1:-1] + u[1:-1, 1:-1, :-2]) / dz**2
    )
    
    return u_new

# ============================================================
# SIMULATION COMPLÈTE
# ============================================================
snapshots = [u.copy()]  # sauvegarde l'état initial

u_current = u.copy()
for step in range(Nt):
    u_current = step_heat_3d(u_current, alpha, dx, dy, dz, dt)
    
    # Conditions aux bords : température fixe à 0 (déjà vrai car on touche pas aux bords)
    # Les bords restent à 0 car on ne met à jour que [1:-1, 1:-1, 1:-1]
    
    if (step + 1) % snapshot_interval == 0:
        snapshots.append(u_current.copy())
        print(f"Pas {step+1}/{Nt} - Temp max: {u_current.max():.2f}°C")

# ============================================================
# VISUALISATION 3D
# ============================================================
fig = plt.figure(figsize=(15, 5))

# On affiche 4 instants : initial, 1/3, 2/3, final
indices = [0, len(snapshots)//3, 2*len(snapshots)//3, -1]
times = [i * snapshot_interval * dt for i in indices]
times[-1] = Nt * dt

for plot_idx, snap_idx in enumerate(indices):
    ax = fig.add_subplot(1, 4, plot_idx + 1, projection='3d')
    
    snap = snapshots[snap_idx]
    
    # On affiche les points où la température est > 1°C
    threshold = 1.0
    mask = snap > threshold
    x_idx, y_idx, z_idx = np.where(mask)
    
    # Normalisation pour la couleur
    temps = snap[mask]
    colors = temps / temps.max()
    
    scatter = ax.scatter(x_idx, y_idx, z_idx, 
                         c=temps, cmap='hot', 
                         s=5, alpha=0.6, 
                         vmin=0, vmax=100)
    
    ax.set_title(f't = {times[plot_idx]:.3f}s\nTmax = {snap.max():.1f}°C')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_xlim(0, Nx-1)
    ax.set_ylim(0, Ny-1)
    ax.set_zlim(0, Nz-1)

plt.suptitle('Équation de la chaleur 3D - Diffusion d\'une boule chaude', fontsize=14)
plt.colorbar(scatter, ax=fig.axes, label='Température (°C)', shrink=0.5)
plt.tight_layout()
plt.show()

# ============================================================
# COURBE DE DÉCROISSANCE DE LA TEMPÉRATURE MAXIMALE
# ============================================================
max_temps = [snap.max() for snap in snapshots]
time_values = [i * snapshot_interval * dt for i in range(len(snapshots))]

plt.figure(figsize=(10, 5))
plt.plot(time_values, max_temps, 'r-o', markersize=4)
plt.xlabel('Temps (s)')
plt.ylabel('Température maximale (°C)')
plt.title('Décroissance de la température maximale au cours du temps')
plt.grid(True)
plt.show()