#This script is responsible for running the verification tests for the CCFV solver & reporting the results. This includes L2, L_inf, and peak errors
import numpy as np 
import parameters as p 
from analytic import T_analytical
from ccfvsolver import ccfvsolver

def ccfv_convergence(n0,n_ref):
    ccfv_errors = np.zeros((n_ref+1,5)) #This will contain all of our err analysis results
                                        #Number of cells, cell size, L2, Linf, peak(Each row will represent a refinement)
    
    #Below will be the refinement loop
    for k in range(n_ref+1):
        n = n0 * 2**k
        T_nu, h, R, mat = ccfvsolver(n)  #Gets the ccfv temperature values
        T_an = T_analytical(R)           #Gets the actual temperature values

        #T_nu will contain NaN values so we need the line below to separate the active cells from the inactive NaN cells
        active = ~np.isnan(T_nu) #Detects which inputs are not nan entries and isolates them
        diff = T_nu[active] - T_an[active] #a quick variable since most of the error calculations will require this

        #L2 error calculation
        l2 = np.sqrt(h**2 * np.sum(diff**2))

        #L-inf error calculation
        l_inf = np.max(np.abs(diff))

        #Peak Temperature found using CCFV
        m = n // 2
        T_npeak = T_nu[m-1:m+1, m-1:m+1].mean() #No cell rests on the center so we take an an average to find the center

        #The following lines record the info into our ccfv_error matrix
        ccfv_errors[k,0] = np.count_nonzero(~np.isnan(T_nu)) #Records # of active cells
        ccfv_errors[k,1] = h       #Records cell size
        ccfv_errors[k,2] = l2      #Records l2 error of the current refinement
        ccfv_errors[k,3] = l_inf   #Records linf error of the current refinement
        ccfv_errors[k,4] = T_npeak #Records peak temp from ccfv

    return ccfv_errors

#AI stuff used to verify cuz I can't be bothered to make plots myself
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    plt.figure(figsize=(9, 5))
    r = ccfv_convergence(p.n, p.n_ref)
    N, h, l2, linf, peak = r[:,0], r[:,1], r[:,2], r[:,3], r[:,4]

    #Relative errors (dimensionless): divide by the total temperature rise
    T0 = T_analytical(np.array([0.0]))[0]
    rise = T0 - p.T_s
    errors = {"L2 (RMS)": l2 / (h * np.sqrt(N)) / rise,   #h^2-weighted L2 -> RMS, in K
              "L-inf":    linf / rise,
              "Peak T":   np.abs(peak - T0) / rise}

    for name, e in errors.items():
        order = np.polyfit(np.log(h), np.log(e), 1)[0]      #slope of the log-log line
        plt.loglog(h*1e6, e, "o-", label=f"{name}, observed order {order:.2f}")

    #Reference slopes, anchored at the coarsest L-inf point
    e0 = errors["L-inf"][0]
    plt.loglog(h*1e6, e0*(h/h[0]),    "k--", lw=1, label="slope 1")
    plt.loglog(h*1e6, e0*(h/h[0])**2, "k:",  lw=1, label="slope 2")

    plt.xlabel("cell width h (um)")
    plt.ylabel("error / (T_max - T_s)")
    plt.title("CCFV convergence vs analytic solution")
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1))   #legend outside, to the right
    plt.tight_layout()
    plt.savefig("ccfv_convergence.png", dpi=150)
    plt.show()