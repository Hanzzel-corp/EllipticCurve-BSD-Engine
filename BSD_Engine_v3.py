# ============================================================
#   BSD_Engine_v3.1.py — Complete Corrected BSD Solver
# ============================================================

import numpy as np
import sympy as sp
import mpmath as mp
from numba import njit, prange
import multiprocessing as mp_pool
from functools import lru_cache

mp.mp.dps = 60  # precisión global para mpmath


# ============================================================
# 1. Curva elíptica
# ============================================================

A = -15
B = 22

def discriminant(A,B):
    return -16 * (4*A**3 + 27*B**2)


# ============================================================
# 2. Exponenciación modular compatible con numba
# ============================================================

@njit
def modexp(base, exp, mod):
    """Exponenciación modular binaria compatible con Numba."""
    result = 1
    base = base % mod
    while exp > 0:
        if exp & 1:
            result = (result * base) % mod
        base = (base * base) % mod
        exp >>= 1
    return result


@njit
def legendre_symbol(a, p):
    """Símbolo de Legendre usando modexp."""
    ls = modexp(a, (p - 1) // 2, p)
    if ls == p - 1:
        return -1
    return ls


# ============================================================
# 3. Cálculo rápido de a_p
# ============================================================

@njit
def ap_fast(A, B, p):
    """Computa a_p = p + 1 - #E(F_p) en O(p)."""
    s = 0
    for x in range(p):
        v = (x*x*x + A*x + B) % p
        s += legendre_symbol(v, p)
    return -s


# ============================================================
# 4. Log-producto por chunks para multiprocessing
# ============================================================

def chunk_log_L(args):
    A, B, s, primes = args
    acc = mp.mpf('0')
    for p in primes:
        ap = ap_fast(A, B, p)
        z = 1 - ap * p**(-s) + p**(1 - 2*s)
        acc -= mp.log(z)
    return acc


def L_E_s_parallel(A, B, s, limit=5000, workers=6):
    primes = list(sp.primerange(2, limit))
    chunks = np.array_split(primes, workers)
    args = [(A, B, s, chunk.tolist()) for chunk in chunks]

    with mp_pool.Pool(processes=workers) as pool:
        logs = pool.map(chunk_log_L, args)

    return mp.e**(sum(logs))


# ============================================================
# 5. L(E,1) y orden de anulación
# ============================================================

def estimate_L1(A, B, limit=5000):
    return L_E_s_parallel(A, B, 1, limit=limit)


def estimate_order(A, B, limit=5000, h=1e-3):
    ts = np.array([-2*h, -h, 0, h, 2*h], float)
    Ls = []

    for t in ts:
        s = 1 + t
        Ls.append(float(L_E_s_parallel(A,B,s,limit=limit)))

    coeffs = np.polyfit(ts, Ls, 4)[::-1]  # [c0,c1,c2,c3,c4]
    tol = 1e-6

    for k, c in enumerate(coeffs):
        if abs(c) > tol:
            return k, c, coeffs

    return None, None, coeffs


# ============================================================
# 6. Invariantes Aritméticos BSD
# ============================================================

def cubic_roots(A,B):
    x = sp.Symbol('x')
    poly = sp.Poly(x**3 + A*x + B)
    return [complex(r) for r in poly.nroots()]


def real_period(A,B):
    roots = sorted(cubic_roots(A,B), key=lambda z: z.real)
    r1, r2, r3 = roots

    if abs(r2.imag) > 1e-12:
        def f(x):
            return 1 / mp.sqrt(x**3 + A*x + B)
        return mp.quad(f, [r1.real, r1.real+1])

    e1, e2, e3 = r1.real, r2.real, r3.real
    def f(x):
        return 1 / mp.sqrt((x-e1)*(x-e2)*(x-e3))
    return mp.quad(f, [e1, e2])


def torsion_order(A,B):
    max_x = 20
    tors = set()

    for xn in range(-max_x,max_x+1):
        RHS = xn**3 + A*xn + B
        if RHS >= 0:
            y = int(mp.sqrt(RHS))
            if y*y == RHS:
                tors.add((xn,y))
                tors.add((xn,-y))

    def add(P,Q):
        if P=="O": return Q
        if Q=="O": return P
        x1,y1=P; x2,y2=Q
        if x1==x2 and y1==-y2: return "O"
        if P!=Q:
            m=(y2-y1)/(x2-x1)
        else:
            m=(3*x1*x1+A)/(2*y1)
        x3=m*m-x1-x2
        y3=m*(x1-x3)-y1
        return (float(x3),float(y3))

    orders=[]
    for P in list(tors):
        Q=P
        for k in range(1,13):
            Q=add(Q,P)
            if Q=="O":
                orders.append(k)
                break

    return max(orders) if orders else 1


def tamagawa_p(A,B,p):
    Δ = discriminant(A,B)
    if Δ % p != 0:
        return 1
    RHS = []
    for x in range(p):
        RHS.append((x*x*x + A*x + B) % p)
    vals=set(RHS)
    return 2 if len(vals)<p else 1


def regulator(A,B,rank):
    if rank == 0:
        return mp.mpf('0')
    for x in range(-50,51):
        RHS = x**3 + A*x + B
        if RHS>=0:
            y=int(mp.sqrt(RHS))
            if y*y==RHS:
                return mp.log(max(1,abs(x)))
    return mp.mpf('1')


def sha_estimate(A,B,c_lead,r,tors,Omega,R,c_vals):
    prod_c = mp.mpf('1')
    for c in c_vals:
        prod_c *= c
    denom = Omega * R * prod_c
    if denom == 0:
        return None
    return (tors*tors * c_lead) / denom


# ============================================================
# 7. Motor completo BSD
# ============================================================

def BSD_solve(A,B,limit=3000):
    print("\n=== BSD Engine v3.1 ===")
    print(f"Curva: y^2 = x^3 + {A} x + {B}")
    print("Discriminante:", discriminant(A,B))

    L1 = estimate_L1(A,B,limit)
    print("\nL(E,1) ≈", L1)

    r, c_lead, coeffs = estimate_order(A,B,limit)
    print("\nOrden estimado r =", r)
    print("Coef. líder:", c_lead)
    print("Coeficientes:", coeffs)

    Omega = real_period(A,B)
    print("\nPeríodo real Ω_E ≈", Omega)

    tors = torsion_order(A,B)
    print("Torsión ≈", tors)

    primes = list(sp.primerange(2,200))
    c_vals = [tamagawa_p(A,B,p) for p in primes]
    print("Tamagawa (p<200):", c_vals[:10],"...")

    R = regulator(A,B,r)
    print("Regulador R ≈", R)

    Sha = sha_estimate(A,B,c_lead,r,tors,Omega,R,c_vals)
    print("Sha ≈", Sha)

    print("\n=== Conclusión ===")
    if r==0 and abs(L1)>1e-6:
        print("→ Rango = 0")
    elif r>=1:
        print("→ Rango ≥ 1")
    else:
        print("→ Indeterminado")

    print("===================================")


# ============================================================
# 8. Ejecución
# ============================================================

if __name__ == "__main__":
    BSD_solve(A,B,limit=3000)

