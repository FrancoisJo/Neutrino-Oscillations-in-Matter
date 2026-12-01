"""
Neutrino oscillation probabilities in matter
2026
François Jonas
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy
import scipy.linalg
from scipy.constants import m_p


# In the present convention: e = 0, mu = 1, tau = 2

# Mixing angles in radians, experimentally determined
theta12 = np.deg2rad(33.68)
theta13 = np.deg2rad(8.52)
theta23 = np.deg2rad(48.5)

c12 = np.cos(theta12)
s12 = np.sin(theta12)

c13 = np.cos(theta13)
s13 = np.sin(theta13)

c23 = np.cos(theta23)
s23 = np.sin(theta23)

'''E_GeV = 0.4         # GeV
E = E_GeV * 1e9       # eV'''

L_km = 58             # km
km_to_eV_inv = 5.0677e9
L = L_km * km_to_eV_inv   # eV^-1

E0 = 1.7e6            # eV
Ef = 25e6             # eV

m_p_gram = m_p * 1e3     # Proton mass in g
hbar_c = 1.973e-7

# Electron density in cm^-3
rho = 2.85                # g/cm^3
Ye = 0.49                 # Dimensionless
G_F = 1.166e-23           # eV^-2
Ne_cm3 = Ye * rho / m_p_gram   # cm^-3

# Conversion from cm^3 to eV^3
cm_to_eV_inv = 1e-2 / hbar_c       # 1 cm in eV^-1
Ne_eV3 = Ne_cm3 / cm_to_eV_inv**3  # eV^3

# MSW potential
V0 = np.sqrt(2) * G_F * Ne_eV3      # eV

print(V0)


def PMNS(anti):

    delta = np.deg2rad(177)

    if anti:
        delta = -delta

    # Rotation matrices
    U23 = np.array([
        [1,     0,     0],
        [0,   c23,   s23],
        [0,  -s23,   c23]
    ], dtype=complex)

    U13 = np.array([
        [c13, 0, s13*np.exp(-1j*delta)],
        [0,   1, 0],
        [-s13*np.exp(1j*delta), 0, c13]
    ], dtype=complex)

    U12 = np.array([
        [c12,  s12, 0],
        [-s12, c12, 0],
        [0,    0,   1]
    ], dtype=complex)

    # Total PMNS matrix
    U = U23 @ U13 @ U12

    return U


def p(alpha, beta, L_km, E, anti, InvMasse, V0):

    # Mass hierarchy in eV^2
    dm21 = 7.49e-5
    dm31 = 2.534e-3

    if InvMasse:
        dm31 = -2.534e-3

    V = V0
    delta = np.deg2rad(177)

    # Antiparticles
    if anti:
        V = -V
        delta = -delta

    U = PMNS(anti)
    U_adj = U.conj().T

    Hvacmasse = np.array([
        [0, 0, 0],
        [0, dm21/(2*E), 0],
        [0, 0, dm31/(2*E)]
    ], dtype=complex)

    Hv = np.array([
        [V, 0, 0],
        [0, 0, 0],
        [0, 0, 0]
    ], dtype=complex)

    Hvacsav = U @ Hvacmasse @ U_adj
    H_tot = Hvacsav + Hv

    vals, U_tilde = scipy.linalg.eigh(H_tot)
    km_to_eV_inv = 5.0677e9

    L = L_km * km_to_eV_inv   # eV^-1

    amplitude = np.sum(
        U_tilde[beta, :]
        * np.conj(U_tilde[alpha, :])
        * np.exp(-1j * vals * L)
    )

    return np.abs(amplitude)**2


E_vals = np.linspace(E0, Ef, 1000)

A = L_km / (E_vals * 1e-9)  # km/GeV

anti_vals = [False, True]
InvMasse_vals = [False, True]

data = {}

for i in range(3):
    for j in range(3):
        for anti in anti_vals:
            for InvMasse in InvMasse_vals:

                key = (i, j, anti, InvMasse)

                y = np.array([
                    p(i, j, L_km, E, anti, InvMasse, V0)
                    for E in E_vals
                ])

                data[key] = y


compteur = True

if compteur == True:
    incert = 10**-14

    for anti in anti_vals:
        for InvMasse in InvMasse_vals:

            # Sum over j for each fixed alpha
            for i in range(3):
                Ptot = sum(
                    data[(i, j, anti, InvMasse)]
                    for j in range(3)
                )

                compteur_erreur = np.sum(np.abs(Ptot - 1) > incert)

                print(
                    f"alpha={i}, anti={anti}, "
                    f"InvMasse={InvMasse} : "
                    f"{compteur_erreur} errors at {incert}"
                )


courbes = [
    (0, 0, True, False),
    (0, 0, True, True)
]

flavour = {
    0: r'e',
    1: r'\mu',
    2: r'\tau'
}

fig, ax = plt.subplots(figsize=(10, 6))

for (i, j, anti, InvMasse) in courbes:

    barre = r'\bar' if anti else ''

    label = (
        rf'$P({barre}{{\nu}}_{flavour[i]} '
        rf'\to {barre}{{\nu}}_{flavour[j]})$'
    )

    ordre = (
        'Inverted Mass Ordering'
        if InvMasse
        else 'Normal Mass Ordering'
    )

    ax.plot(
        E_vals,
        data[(i, j, anti, InvMasse)],
        label=f'{label} ({ordre})'
    )

ax.set_xlabel(r'$E$ (MeV)')
ax.set_ylabel(r'Probability')
ax.set_title(r'Neutrino oscillations in matter')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
