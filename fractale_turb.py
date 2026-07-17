import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONSTRUCTION D'UNE CASCADE TURBULENTE FRACTALE
# ============================================================

def generate_turbulent_cascade(n_iterations=5):
    """
    Génère une cascade turbulente simplifiée avec structure fractale.
    Chaque tourbillon père génère des tourbillons fils plus petits.
    """
    fig, axes = plt.subplots(1, min(n_iterations+1, 6), figsize=(18, 4))
    
    # Niveaux d'énergie (loi de Kolmogorov : E(k) ~ k^(-5/3))
    energy_levels = [1.0, 0.4, 0.16, 0.064, 0.025, 0.01]
    
    for iteration in range(min(n_iterations+1, 6)):
        ax = axes[iteration]
        
        # Taille de champ pour cette itération
        size = 200  # taille fixe pour l'affichage
        
        # Créer un champ vide pour cette itération
        field = np.zeros((size, size))
        
        # Nombre de tourbillons à cette échelle
        n_vortices = 4**iteration if iteration > 0 else 1
        
        # Taille caractéristique des tourbillons à cette itération
        vortex_scale = size / (2**(iteration+2))
        
        for v in range(n_vortices):
            # Position pseudo-aléatoire déterministe (effet fractal)
            np.random.seed(v * 137 + iteration * 1000)
            cx = np.random.uniform(vortex_scale*2, size - vortex_scale*2)
            cy = np.random.uniform(vortex_scale*2, size - vortex_scale*2)
            
            # Créer un tourbillon
            x = np.arange(size) - cx
            y = np.arange(size) - cy
            X, Y = np.meshgrid(x, y)
            R = np.sqrt(X**2 + Y**2)
            theta = np.arctan2(Y, X)
            
            # Tourbillon avec rotation et spirale
            vortex = (np.sin(3*theta - R/vortex_scale*5) * 
                     np.exp(-R**2/(2*vortex_scale**2)))
            field += vortex * energy_levels[min(iteration, len(energy_levels)-1)]
        
        # Normalisation pour l'affichage
        field = field / (np.max(np.abs(field)) + 1e-10)
        
        # Afficher
        im = ax.imshow(field, cmap='RdBu_r', aspect='equal', 
                       vmin=-1, vmax=1, origin='lower')
        ax.set_title(f'Niveau {iteration}\n{4**iteration} tourbillons\néchelle {vortex_scale:.0f} px', 
                     fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.colorbar(im, ax=axes.tolist(), label='Intensité du tourbillon', shrink=0.6)
    plt.suptitle('Cascade turbulente : fractale de tourbillons', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

generate_turbulent_cascade(5)

# ============================================================
# VISUALISATION DE LA DIMENSION FRACTALE
# ============================================================

def box_counting_dimension(image, scales):
    """
    Calcule la dimension fractale par box-counting.
    """
    counts = []
    for scale in scales:
        # Diviser l'image en boîtes de taille scale
        n_boxes = 0
        for i in range(0, image.shape[0], scale):
            for j in range(0, image.shape[1], scale):
                box = image[i:min(i+scale, image.shape[0]), 
                           j:min(j+scale, image.shape[1])]
                if np.any(np.abs(box) > 0.1):
                    n_boxes += 1
        counts.append(n_boxes)
    
    # Régression linéaire log-log
    log_scales = np.log(1.0 / np.array(scales))
    log_counts = np.log(counts)
    
    coeffs = np.polyfit(log_scales, log_counts, 1)
    dimension = coeffs[0]
    
    return dimension, log_scales, log_counts

# Créer un champ de dissipation (zones où le gradient est fort)
size = 256
x = np.linspace(-4, 4, size)
y = np.linspace(-4, 4, size)
X, Y = np.meshgrid(x, y)
R = np.sqrt(X**2 + Y**2)
Theta = np.arctan2(Y, X)

# Champ avec structures multi-échelles (fractal-like)
field = (np.sin(5*R) * np.cos(8*Theta) * np.exp(-R/3) + 
         np.sin(15*R) * np.cos(20*Theta) * np.exp(-R/2) * 0.5 +
         np.sin(40*R) * np.cos(60*Theta) * np.exp(-R) * 0.25)

# Seuillage pour créer un ensemble fractal-like
dx = x[1] - x[0]
dy = y[1] - y[0]
dissipation = np.abs(np.gradient(field, dx, axis=0)) + np.abs(np.gradient(field, dy, axis=1))
threshold = np.percentile(dissipation, 85)
dissipation_set = (dissipation > threshold).astype(float)

# Calcul de la dimension fractale
scales = [2, 4, 8, 16, 32, 64]
dim, log_s, log_c = box_counting_dimension(dissipation_set, scales)

# Affichage
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].imshow(dissipation_set, cmap='hot', aspect='equal', origin='lower')
axes[0].set_title(f'Ensemble de dissipation intense\n(analogue à la zone de turbulence)', 
                  fontsize=13)
axes[0].set_xlabel('X')
axes[0].set_ylabel('Y')

# Régression pour l'affichage
coeffs = np.polyfit(log_s, log_c, 1)
axes[1].scatter(log_s, log_c, s=80, color='red', zorder=5)
axes[1].plot(log_s, np.polyval(coeffs, log_s), 'b--', linewidth=2, 
            label=f'Pente = {dim:.2f}')
axes[1].set_xlabel('log(1/échelle)', fontsize=12)
axes[1].set_ylabel('log(N boîtes)', fontsize=12)
axes[1].set_title(f'Box-counting : Dimension fractale D ≈ {dim:.2f}', fontsize=13)
axes[1].legend(fontsize=12)
axes[1].grid(True, alpha=0.3)

plt.suptitle('Géométrie fractale de la turbulence', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()

print("""
╔══════════════════════════════════════════════════════════════╗
║           FRACTALES ET NAVIER-STOKES                       ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  🌀 La turbulence crée une cascade de tourbillons           ║
║     qui se répète à toutes les échelles                     ║
║                                                              ║
║  📐 La zone de dissipation intense forme un                 ║
║     ensemble FRACTAL de dimension D ≈ 2.6-2.7              ║
║                                                              ║
║  💥 Si une singularité existe, elle doit être               ║
║     AUTO-SIMILAIRE (fractale parfaite)                      ║
║                                                              ║
║  🔍 Les chercheurs traquent cette solution fractale         ║
║     qui pourrait résoudre le problème du millénaire         ║
║                                                              ║
║  ❓ Question ouverte : La nature fractale de la             ║
║     turbulence est-elle une aide ou un obstacle ?           ║
║     - Aide : elle simplifie la description                  ║
║     - Obstacle : elle empêche toute solution lisse          ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
""")