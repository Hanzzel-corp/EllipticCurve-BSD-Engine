import sympy as sp
import mpmath as mp
import numpy as np
from functools import lru_cache

# ============================================================
# Configuración global de precisión
# ============================================================

mp.mp.dps = 80   # dígitos de precisión para mpmath

# ============================================================
# 1. Curva elíptica: y^2 = x^3 + A*x + B
#    Puedes cambiar A, B para testear otras curvas
# ============================================================

A = -1
B = 1
# Ejemplo rango 1 clásico (para probar):
# A, B = -1, 0   # curva y^2 + y = x^3 - x requiere forma general

def discriminant(A, B):
    return -16 * (4*A**3 + 27*B**2)

def is_nonsingular(A, B):
    return discriminant(A, B) != 0

print("Discriminante:", discriminant(A, B))
print("Curva no singular:", is_nonsingular(A, B))

# ============================================================
# 2. Número de puntos modulo p
# ============================================================

def count_points_mod_p(A, B, p):
    """
    Cuenta #E(F_p) para la curva y^2 = x^3 + A x + B (mod p).
    Versión naive O(p^2). Suficiente para p no muy grandes.
    """
    count = 1  # por el punto al infinito
    for x in range(p):
        rhs = (x**3 + A*x + B) % p
        # y^2 = rhs
        for y in range(p):
            if (y*y) % p == rhs:
                count += 1
    return count

# ============================================================
# 3. Cálculo de a_p = p + 1 - #E(F_p), con cache
# ============================================================

@lru_cache(maxsize=None)
def ap(A, B, p):
    return p + 1 - count_points_mod_p(A, B, p)

# ============================================================
# 4. L(E, s) truncada via suma logarítmica
# ============================================================

def log_L_E_s(A, B, s, primes):
    """
    Devuelve log(L(E,s)) truncada: -sum_p log(1 - a_p p^{-s} + p^{1-2s})
    """
    logL = mp.mpf('0')
    for p in primes:
        a = ap(A, B, p)
        # factor local (buena reducción, simplificado)
        z = 1 - a * p**(-s) + p**(1 - 2*s)
        logL -= mp.log(z)
    return logL

def L_E_s(A, B, s, primes):
    """
    L(E,s) = exp(log_L(E,s))
    """
    logL = log_L_E_s(A, B, s, primes)
    return mp.e**logL

# ============================================================
# 5. Estimación numérica de L(E,1)
# ============================================================

def estimate_L1(A, B, limit=5000):
    primes = list(sp.primerange(2, limit))
    return L_E_s(A, B, s=1, primes=primes)

# ============================================================
# 6. Estimar orden de anulación en s=1 por ajuste polinómico
# ============================================================

def estimate_order_and_leading_coeff(A, B, limit=5000, h=1e-3):
    """
    Estima orden de anulación r y coeficiente líder c_r de la expansión:
        L(E, 1 + t) ≈ c0 + c1 t + c2 t^2 + ...
    a partir de muestras numéricas.
    """
    primes = list(sp.primerange(2, limit))

    # Puntos simétricos alrededor de 1
    ts = np.array([-2*h, -h, 0.0, h, 2*h], dtype=float)
    L_vals = []

    for t in ts:
        s = 1.0 + t
        val = L_E_s(A, B, s, primes)
        L_vals.append(float(val))  # convertimos a float para polyfit

    # Ajuste polinómico en t
    # grado máximo 4 (con 5 puntos)
    coeffs = np.polyfit(ts, L_vals, deg=4)
    # polyfit devuelve polinomio en forma: c4 t^4 + c3 t^3 + c2 t^2 + c1 t + c0
    # Invertimos orden para tener [c0, c1, c2, c3, c4]
    coeffs = coeffs[::-1]

    # Detectar orden de anulación
    tol = 1e-6
    r_est = 0
    for k, ck in enumerate(coeffs):
        if abs(ck) > tol:
            r_est = k
            leading_coeff = ck
            break
    else:
        # Si todos son muy pequeños, asumimos r_est >= len(coeffs)
        r_est = len(coeffs)
        leading_coeff = coeffs[-1]

    return r_est, leading_coeff, coeffs, ts, L_vals

# ============================================================
# 7. "Hooks" para invariantes BSD (stub por ahora)
# ============================================================

def real_period_approx(A, B):
    """
    Aproximación muy grosera del periodo real Ω_E.
    Para hacerlo bien, se debe pasar a forma de Weierstrass,
    encontrar raíces reales y usar integrales elípticas.

    Aquí dejamos un stub/placeholder.
    """
    return mp.mpf('1.0')  # Placeholder

def regulator_approx(A, B):
    """
    Regulador de Néron–Tate.
    Necesita puntos generadores del subgrupo libre.
    Stub por ahora.
    """
    return mp.mpf('1.0')  # Placeholder

def tamagawa_factor(A, B, p):
    """
    Factor de Tamagawa c_p.
    Depende del tipo de reducción en p.
    Stub: devolvemos 1 por defecto.
    """
    return 1

def torsion_order_approx(A, B):
    """
    Orden del subgrupo de torsión E(Q)_tors.
    Se puede calcular por fuerza bruta en muchos casos,
    pero lo dejamos stub.
    """
    return 1

def sha_order_approx(A, B):
    """
    Tamaño esperado del grupo de Tate–Shafarevich.
    Stub: se suele conjeturar que es cuadrado perfecto; ponemos 1.
    """
    return 1

def BSD_leading_term_heuristic(A, B, r_est):
    """
    Usa la forma fuerte de BSD de manera heurística:
        L^{(r)}(E,1)/r! ≈ Ω_E * R_E * #Sha * prod c_p / (#tors^2)
    con todos los invariantes aproximados o en 1.
    """
    Omega = real_period_approx(A, B)
    R = regulator_approx(A, B)
    tors = torsion_order_approx(A, B)
    sha = sha_order_approx(A, B)

    # Por ahora ignoramos los Tamagawa y ponemos prod c_p ≈ 1
    prod_c = 1

    numerador = Omega * R * sha * prod_c
    denominador = tors**2

    if denominador == 0:
        return None
    return numerador / denominador

# ============================================================
# 8. Ejecutar test
# ============================================================

if __name__ == "__main__":
    print("\n==================== BSD TEST v2 ====================")
    print(f"Curva: y^2 = x^3 + {A} x + {B}")

    limit_primes = 5000

    L1_est = estimate_L1(A, B, limit=limit_primes)
    print(f"\nL(E,1) estimado (truncado hasta p < {limit_primes}):")
    print(L1_est)

    r_est, leading_coeff, coeffs, ts, L_vals = estimate_order_and_leading_coeff(
        A, B, limit=limit_primes, h=1e-3
    )

    print("\nEstimación de orden de anulación en s=1:")
    print("r_est ≈", r_est)
    print("coeficiente líder c_r ≈", leading_coeff)
    print("coeficientes (c0, c1, c2, c3, c4) ≈", coeffs)

    # Comparación con el "lado BSD" muy heurístico
    bsd_term = BSD_leading_term_heuristic(A, B, r_est)
    print("\nTérmino líder heurístico BSD (Ω_E * R_E * ... / tors^2):")
    print(bsd_term)

    print("\nConclusión experimental:")
    if r_est == 0 and abs(L1_est) > mp.mpf("1e-5"):
        print("→ Rango probablemente 0 (pocos puntos racionales).")
    elif r_est >= 1:
        print("→ Rango probablemente ≥ 1 (infinitos puntos racionales).")
    else:
        print("→ Resultado ambiguo, ajustar parámetros o más precisión.")
