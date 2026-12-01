#This script is a test case used to verify the ccfv solver as a 2nd order solver. This uses the same solver on a square system
#to prove that the unexpected 1st order result is due to using the staircase method on a circular shape and not the solver itself

import numpy as np
from ccfvsolver import ccfv_core   #The same assembly/solve routine used for the fuel pin

#Manufactured solution: T = cos(pi x / 2L) cos(pi y / 2L) on [-L, L]^2
#It is 0 on all four edges (so T_b = 0) and peaks at 1 in the center.
#Plugging it into -div(k grad T) = q''' gives the source below.
L = 1.0    #Half-width of the square
k0 = 1.0   #Uniform conductivity

def T_mms(X, Y):
    return np.cos(np.pi*X/(2*L)) * np.cos(np.pi*Y/(2*L))

def q_mms(X, Y):
    return 2 * k0 * (np.pi/(2*L))**2 * T_mms(X, Y)

def mms_convergence(n0, n_ref):
    mms_errors = np.zeros((n_ref+1, 4))   #Columns: number of cells, cell size, L2, Linf (each row is a refinement)

    for k in range(n_ref+1):
        n = n0 * 2**k

        #Square grid: same construction as cartesian_grid, but with no materials and no outside cells
        h = 2*L/n
        edges = np.linspace(-L, L, n+1)
        centerpts = 0.5 * (edges[:-1] + edges[1:])
        X, Y = np.meshgrid(centerpts, centerpts, indexing="ij")

        k_map = np.full((n,n), k0)               #Uniform conductivity everywhere
        src = q_mms(X, Y)                        #Manufactured source at each cell center
        cell_id = np.arange(n*n).reshape(n,n)    #Every cell is active
        N = n*n

        T_nu = ccfv_core(h, k_map, src, cell_id, N, 0.0)   #T = 0 on the boundary
        diff = T_nu - T_mms(X, Y)                           #No NaN cells here, so no mask needed

        #Same error definitions as the fuel pin convergence script
        l2 = np.sqrt(h**2 * np.sum(diff**2))
        l_inf = np.max(np.abs(diff))

        mms_errors[k,0] = N
        mms_errors[k,1] = h
        mms_errors[k,2] = l2
        mms_errors[k,3] = l_inf

    return mms_errors


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    r = mms_convergence(20, 4)    #n = 20, 40, 80, 160, 320
    N, h, l2, linf = r[:,0], r[:,1], r[:,2], r[:,3]

    #Pairwise observed orders between successive refinements
    print("     n        h          L2       order     Linf     order")
    for k in range(len(h)):
        o2 = "" if k == 0 else f"{np.log(l2[k-1]/l2[k])/np.log(h[k-1]/h[k]):6.2f}"
        oi = "" if k == 0 else f"{np.log(linf[k-1]/linf[k])/np.log(h[k-1]/h[k]):6.2f}"
        print(f"{int(np.sqrt(N[k])):6d}  {h[k]:.4e}  {l2[k]:.4e}  {o2:>6}  {linf[k]:.4e}  {oi:>6}")

    plt.figure(figsize=(9, 5))
    for name, e, style in [("L2", l2, "o-"), ("L-inf", linf, "s--")]:
        order = np.polyfit(np.log(h), np.log(e), 1)[0]
        plt.loglog(h, e, style, mfc="none", label=f"{name}, observed order {order:.2f}")
    plt.loglog(h, linf[0]*(h/h[0])**2, "k:", lw=1, label="slope 2")
    plt.xlabel("cell width h")
    plt.ylabel("error")
    plt.title("CCFV verification: manufactured solution on a square")
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.savefig("ccfv_mms.png", dpi=150)
    plt.show()