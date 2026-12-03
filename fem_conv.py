#This script runs the convergence tests on the FEM solver and reports the results. This includes the L2, Linf, and the peak temperature convergence tests
import numpy as np                   #Math stuff
import parameters as p               #Parameters we have been using
from analytic import T_analytical    #Pulls out the analytical function
from femsolver import femsolver      #Pulls out the FEM solver from the original script
from fem_mesh import mesh_size       #Pulls out function to find cell size of triangles

def fem_conv(level0,n_ref):
    results = np.zeros((n_ref+1,5)) #This will contain all of the info from the tests being run
                                    #Nodes, h, L2, Linf, Peak T
    
    #The next step is to set up a way to find the integtal over a triangle
    #This is done by sampling the function over a select few points and adding up the weighted values
    quad_pts = np.array([[1/6, 1/6],
                         [2/3, 1/6],
                         [1/6, 2/3]])
    quad_w   = 1/6

    for k in range(n_ref+1):
        #Applies the level refinement
        level = level0 *2**k 

        #Runs the FEM solver and the mesh size calculator to get both values under the current refinement
        T, nodes, tris, mat = femsolver(level)
        h = mesh_size(nodes, tris)

        #L-inf calculation
        r_nodes = np.hypot(nodes[:,0], nodes[:,1]) #Converts node coordinates into a radius that the analytic solution can use
        l_inf = np.max(np.abs(T - T_analytical(r_nodes))) #Finds the l_inf value by finding the absolute maximum difference

        #L2 calculation
        #This requires some extra steps compared to ccfv. Since there are three points per triangle a weighted average between each of the point temps.
        #The first step is to get the points of every triangle
        P = nodes[tris] #Groups the coordinates of each triangle together
        x1, x2, x3 = P[:,0], P[:,1], P[:,2]  #Separates the coordinates into 2-by-n_tris arrays
        T_corners = T[tris] #Groups the temperature values at the nodes of each triangle

        #The next thing needed is the determinant of the jacobian. This is part of the area integral approximation
        u = x2 - x1
        v = x3 - x1
        detJ = u[:,0]*v[:,1] - v[:,0]*u[:,1]

        total = 0 #This will contain the sum of the weighted components of each triangle
        for xi, eta in quad_pts:
            N = np.array([1 - xi - eta, xi, eta]) #The three basis values at the given point
            x_q = N[0]*x1 + N[1]*x2 + N[2]*x3 #This determines where this point sits in each triangle
            T_h = T_corners @ N #Interpolates to find the FEM temperature there
            T_ex = T_analytical(np.hypot(x_q[:,0], x_q[:,1])) #Finds the exact FEM Temperature there
            total += np.sum(quad_w * detJ * (T_h - T_ex)**2) #Finds the total summed over all triangles before the square root
        l2 = np.sqrt(total) #actually finds the square rooted error

        #Peak temperature
        peak = T[0]

        #lastly, this all needs to be recorded
        results[k] = [len(nodes), h, l2, l_inf, peak]

    return results


#AI stuff to test
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    r = fem_conv(2, p.n_ref)      #levels 2, 4, 8, ... (level 2 reaches the same h as the finest FV grids)
    N, h, l2, linf, peak = r[:,0], r[:,1], r[:,2], r[:,3], r[:,4]

    #Relative errors (dimensionless), on the same footing as the CCFV plot
    T0 = T_analytical(np.array([0.0]))[0]
    rise = T0 - p.T_s
    area = np.pi * p.R_out**2
    errors = {"L2 (RMS)": l2 / np.sqrt(area) / rise,     #integral L2 -> RMS over the pin, in K
              "L-inf":    linf / rise,
              "Peak T":   np.abs(peak - T0) / rise}

    #Table with pairwise observed orders
    print("   nodes     h (um)    L2 (RMS)  order    L-inf   order    peak T (K)")
    for k in range(len(h)):
        if k == 0:
            o2 = oi = ""
        else:
            o2 = f"{np.log(errors['L2 (RMS)'][k-1]/errors['L2 (RMS)'][k])/np.log(h[k-1]/h[k]):5.2f}"
            oi = f"{np.log(errors['L-inf'][k-1]/errors['L-inf'][k])/np.log(h[k-1]/h[k]):5.2f}"
        print(f"{int(N[k]):8d}  {h[k]*1e6:8.1f}  {errors['L2 (RMS)'][k]:.3e}  {o2:>5}  "
              f"{errors['L-inf'][k]:.3e}  {oi:>5}  {peak[k]:.6e}")

    plt.figure(figsize=(9, 5))
    for name, e in errors.items():
        if name == "Peak T":
            #The center error changes sign as the mesh refines, so a fitted slope is meaningless
            plt.loglog(h*1e6, e, "o--", label="Peak T (changes sign, no fitted order)")
        else:
            order = np.polyfit(np.log(h), np.log(e), 1)[0]  #slope of the log-log line
            plt.loglog(h*1e6, e, "o-", label=f"{name}, observed order {order:.2f}")
    e0 = errors["L-inf"][0]
    plt.loglog(h*1e6, e0*(h/h[0])**2, "k:", lw=1, label="slope 2")
    plt.xlabel("longest triangle edge h (um)")
    plt.ylabel("error / (T_max - T_s)")
    plt.title("P1 FEM convergence vs analytic solution")
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.savefig("fem_convergence.png", dpi=150)
    plt.show()