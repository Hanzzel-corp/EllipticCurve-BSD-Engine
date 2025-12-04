import sympy as sp
import mpmath as mp

# ============================================================
# 1. Curva elíptica: y^2 = x^3 + A*x + B
# ============================================================

A = -1
B = 1

def is_nonsingular(A, B):
    Δ = -16 * (4*A**3 + 27*B**2)
    return Δ != 0

print("Discriminante no singular:", is_nonsingular(A, B))

# ============================================================
# 2. Número de puntos modulo p
# ============================================================

def count_points_mod_p(A, B, p):
    count = 1  # por el punto al infinito
    for x in range(p):
        rhs = (x**3 + A*x + B) % p
        # y^2 = rhs
        for y in range(p):
            if (y*y) % p == rhs:
                count += 1
    return count

# ============================================================
# 3. Cálculo de a_p = p + 1 - #E(F_p)
# ============================================================

def ap(A, B, p):
    return p + 1 - count_points_mod_p(A, B, p)

# ============================================================
# 4. L(E, s) truncada: producto de Euler hasta cierto N
# ============================================================

def L_E_s(A, B, s, primes):
    prod = mp.mpf(1)
    for p in primes:
        a = ap(A, B, p)
        # factor local (buena reducción)
        factor = 1 - a * p**(-s) + p**(1 - 2*s)
        prod *= 1 / factor
    return prod

# ============================================================
# 5. Estimación numérica de L(E,1)
# ============================================================

def estimate_L1(A, B, limit=2000):
    primes = list(sp.primerange(2, limit))
    return L_E_s(A, B, s=1, primes=primes)

# ============================================================
# 6. Detectar si L(E,1) ≈ 0 → rango ≥ 1
# ============================================================

def estimate_rank(A, B, limit=2000):
    # Mide L(E, s) cerca de s = 1 ± ε
    eps = 1e-3
    L1 = estimate_L1(A, B, limit)
    L_up = L_E_s(A, B, 1 + eps, primes=list(sp.primerange(2, limit)))
    L_down = L_E_s(A, B, 1 - eps, primes=list(sp.primerange(2, limit)))

    slope = (L_up - L_down) / (2*eps)

    print("L(E,1) ≈", L1)
    print("L'(E,1) ≈", slope)

    if abs(L1) > 1e-3:
        return 0  # rango 0
    else:
        return 1  # rango al menos 1 (estimación muy cruda)

# ============================================================
# 7. Ejecutar
# ============================================================

print("\n==================== BSD TEST ====================")
print("Curva: y^2 = x^3 + {} x + {}".format(A, B))

L1 = estimate_L1(A, B, limit=500)
print("\nL(E,1) estimado:", L1)

rank_est = estimate_rank(A, B, limit=1000)
print("\nRango estimado experimental:", rank_est)
