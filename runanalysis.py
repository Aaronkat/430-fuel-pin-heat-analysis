#This code will be responsible for running every test and printing the desired deliverables. The "run everything" script. As such, this will have the largest script size and import amount
import os                                     #This will create a folder to store created figures
import numpy as np                            #Math stuff
import matplotlib.pyplot as plt               #Plot stuff
from matplotlib.colors import ListedColormap  #This will allow for proper coloring of the two mesh maps

#These will act as parameters for everything
import parameters as p            #The system parameters
from analytic import T_analytical #The analytical solution

#These will be the actual method functions and convergence test functions
from cartesian_grid import cartesian_grid, FUEL, GAP, CLAD #The FV grid builder plus the material IDs used in all of the functions hereout
from fem_mesh import tri_mesh                              #The FEM triangular ring mesh builder
from ccfvsolver import ccfvsolver                          #The CCFV solver function
from femsolver import femsolver                            #The FEM solver function
from ccfv_conv import ccfv_convergence                     #The convergence analysis for CCFV
from fem_conv import fem_conv                              #The convergence analysis for FEM
from ccfv_mms import mms_convergence                       #The convergence analysis of the square manufactured solution

os.makedirs("figures", exist_ok=True) #Sets up a folder to store the figures in

#First, the initial grid size and refinement levels
n0     = p.n                      #FV starting grid (160)
level0 = 2                        #FEM starting level
n_ref  = p.n_ref                  #Number of refinements both methods will go through

#These will be the finest grid and level sizes, used to construct the heat maps. The coarse grids and levels will be used to construct the mesh displays for the sake of visibility
n_fine = n0 * 2**n_ref         #Finest CCFV grid size
level_fine = level0 * 2**n_ref #Finest FEM level

#Next, the convergence tests
mms = mms_convergence(20,4)                  #Runs the square manufactured solution test. Starts with n=20, refining 4 times for a total of 5 levels
fv_results   = ccfv_convergence(n0,n_ref)    #Runs the CCFV convergence test using the cartesian mesh on the circular system
fem_results  = fem_conv(level0, n_ref)       #Runs the FEM convergence test using the triangular ring mesh on the circular system

#Next is the mesh construction, done separately from the convergence run
h_fv, X_fv, Y_fv, R_fv, mat_fv, cell_id_fv, N_fv = cartesian_grid(n0) #Provides the necessary info to construct the cartesian mesh grid
nodes_fem, tris_fem, mat_fem, outer_fem = tri_mesh(level0) #Provides the necessary info to construct the FEM triangular mesh

#----------------------------------------------------------------------------------------------------------------------------------------------
#The segment below is responsible for constructing the mesh grids for the Cartesian and Triangular meshes
#This will include a full view of the cross section and a zoomed-in view of the gap between the fuel and the cladding
t = np.linspace(0, 2*np.pi, 600) #This contains the angles for drawing the actual interfaces of between the regions
mat_colors = ListedColormap(["#f3c88f","#b9d5ea","#d6d5d1"]) #Establishes the color coding for the fuel, gap, and cladding regions
zoom_lim = (2.6,3.6) #Defines the zoom window for both meshes (this will be used for the heat maps later as well)

#This section is responsible for the cartesian mesh
edges = np.linspace(-p.R_out,p.R_out,n0+1)*1e3 #This determines the cell edges in mm
mat_plot = np.ma.masked_equal(mat_fv,-1) #This hides the cells designated as outside cells
fig, axes = plt.subplots(1,2,figsize=(11,5)) #axes a figure of one row, two columns (one for each view)
for ax, zoom in zip(axes, [False,True]):   #ax = left or right panel zoom = yes zoom or no zoom
    ax.pcolormesh(edges, edges, mat_plot.T, cmap=mat_colors, vmin=-0.5, vmax=2.5, #Draws the actual map. The 2 "edges" entries determine the x,y coords of the squares, cmap assigns colors, and the vs actually map the color values
                  edgecolors="k" if zoom else "none", linewidth=0.3) #This sets up cell outlines only for the zoomed view
    
    for Rr in (p.R_fuel, p.R_in, p.R_out):
        ax.plot(Rr*np.cos(t)*1e3, Rr*np.sin(t)*1e3, "r-", lw=0.7) #This sets up the lines that represent the actual edges
    
    #Axis definitions
    ax.set_aspect("equal")  #Makes 1mm the same length on both axes
    ax.set_xlabel("x (mm)") #Defines x axis
    ax.set_ylabel("y (mm)") #Defines y axis

    #Sets up the zoom window
    if zoom:
        ax.set_xlim(zoom_lim)
        ax.set_ylim(zoom_lim)
        ax.set_title("Zoomed-in Helium Gap View")
    else:
        ax.set_title(f"CCFV Cartesian Mesh, {n0} x {n0} grid (cell length of {h_fv*1e6:.1f} um)")

plt.tight_layout()
plt.savefig("figures/fig1_cartesian_mesh.png", dpi=150)
plt.close()

#This section is responsible for the Triangular mesh
x_mm, y_mm =nodes_fem[:,0]*1e3, nodes_fem[:,1]*1e3 #Separates the x and y coords of the nodal values, converts both into mm
fig, axes = plt.subplots(1, 2, figsize=(11,5))
for ax, zoom in zip(axes,[False,True]):
    ax.tripcolor(x_mm, y_mm, tris_fem, facecolors=mat_fem, cmap=mat_colors, vmin=-0.5, vmax=2.5)
    ax.triplot(x_mm, y_mm, tris_fem, color="k", lw=0.25)
    if zoom:
        for Rr in (p.R_fuel, p.R_in, p.R_out):
            ax.plot(Rr*np.cos(t)*1e3, Rr*np.sin(t)*1e3, "r-", lw=0.7)
    #Axis definitions
    ax.set_aspect("equal")  #Makes 1mm the same length on both axes
    ax.set_xlabel("x (mm)") #Defines x axis
    ax.set_ylabel("y (mm)") #Defines y axis
    #Sets up the zoom window
    if zoom:
        ax.set_xlim(zoom_lim)
        ax.set_ylim(zoom_lim)
        ax.set_title("Zoomed-in Helium Gap View")
    else:
        ax.set_title(f"FEM Triangular Mesh at level {level0} ({len(nodes_fem)} nodes)")
plt.tight_layout()
plt.savefig("figures/fig2_tri_mesh.png", dpi=150)
plt.close()

#----------------------------------------------------------------------------------------------------------------------------------------------
#This segment is responsible for constructing the heat maps to show the temperature distributions determined by the CCFV and FEM solvers
#Similar to the mesh displays, the two figures will contain a zoomed-in view of the helium gap
#These first two lines define a common maximum and minimum temperature for the heat map's range
T_peak_exact = T_analytical(np.array([0.0]))[0] #Our highest temp
T_min, T_max = p.T_s, T_peak_exact

#This section will construct the CCFV heat map
T_fv, h_fv_fine, R_fv_fine, mat_fv_fine = ccfvsolver(n_fine)
edges_fine = np.linspace(-p.R_out, p.R_out, n_fine+1)*1e3
fig, axes = plt.subplots(1, 2, figsize=(12,5))
for ax, zoom in zip(axes, [False,True]):
    im = ax.pcolormesh(edges_fine, edges_fine, T_fv.T, cmap="inferno", vmin=T_min, vmax=T_max)
    for Rr in (p.R_fuel, p.R_in, p.R_out):
        ax.plot(Rr*np.cos(t)*1e3,Rr*np.sin(t)*1e3, color="cyan", lw=0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")

    if zoom:
        ax.set_xlim(zoom_lim)
        ax.set_ylim(zoom_lim)
        ax.set_title("Zoomed-in View of Helium Gap")
    else:
        ax.set_title(f"CCFV Temperature Distribution, {n_fine} x {n_fine} grid")
fig.colorbar(im, ax=axes, label="T (K)")
plt.savefig("figures/fig3_ccfv_heatmap.png", dpi=150)
plt.close()

#This section will construct the FEM heat map
T_fem, nodes_fine, tris_fine, mat_fem_fine = femsolver(level_fine)
xf, yf = nodes_fine[:,0]*1e3, nodes_fine[:,1]*1e3
fig, axes = plt.subplots(1, 2, figsize=(12,5))
for ax, zoom in zip(axes, [False,True]):
    im = ax.tripcolor(xf, yf, tris_fine, T_fem, shading="gouraud", cmap="inferno", vmin=T_min, vmax=T_max)
    for Rr in (p.R_fuel, p.R_in, p.R_out):
        ax.plot(Rr*np.cos(t)*1e3,Rr*np.sin(t)*1e3, color="cyan", lw=0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")

    if zoom:
        ax.set_xlim(zoom_lim)
        ax.set_ylim(zoom_lim)
        ax.set_title("Zoomed-in View of Helium Gap")
    else:
        ax.set_title(f"FEM Temperature Distribution, Level {level_fine} ({len(nodes_fine)} nodes)")
fig.colorbar(im, ax=axes, label="T (K)")
plt.savefig("figures/fig4_fem_heatmap.png", dpi=150)
plt.close()

#----------------------------------------------------------------------------------------------------------------------------------------------
#This section handles the log-log plot for the square manufatured solution's convergence study. This includes both the L_inf and L2 studies
h_mms, l2_mms, linf_mms = mms[:,1], mms[:,2], mms[:,3]

plt.figure(figsize=(9,5))
for name, e, style in [("L2", l2_mms, "o-"), ("L-inf", linf_mms, "s--")]:
    order = np.polyfit(np.log(h_mms), np.log(e), 1)[0] #This calculates the order of both L2 and Linf tests
    plt.loglog(h_mms, e, style, mfc="none", label=f"{name}, order = {order:.2f}")
plt.loglog(h_mms, linf_mms[0]*(h_mms/h_mms[0])**2, "k:", lw=1, label="Slope 2")
plt.xlabel("Cell Width")
plt.ylabel("Error")
plt.title("CCFV Square Manufactured Solution Verification")
plt.legend(loc="upper left", bbox_to_anchor=(1.02,1))
plt.tight_layout()
plt.savefig("figures/fig5_ccfv_mms.png", dpi=150)
plt.close()

#----------------------------------------------------------------------------------------------------------------------------------------------
#This section will handle the plots of the two convergence studies for each numerical method using the fuel rod cross-section.
rise = T_peak_exact - p.T_s #Total temperature rise, used for relative error

N_fv, h_fv_c   = fv_results[:,0], fv_results[:,1]
N_fem, h_fem_c = fem_results[:,0], fem_results[:,1]

#Relative L2 as an RMS over the pin
l2_fv    = fv_results[:,2] / (h_fv_c * np.sqrt(N_fv)) / rise      #Sum over equal cells
l2_fem   = fem_results[:,2] / np.sqrt(np.pi * p.R_out**2) / rise  #Integral over pin
linf_fv  = fv_results[:,3] / rise                                 #These two normalize the linf results
linf_fem = fem_results[:,3] / rise

def comp_plot(e_fv, e_fem, ylabel, title, filename):
    order_fv  = np.polyfit(np.log(h_fv_c),  np.log(e_fv),  1)[0]
    order_fem = np.polyfit(np.log(h_fem_c), np.log(e_fem), 1)[0]

    plt.figure(figsize=(9,5))
    plt.loglog(h_fv_c*1e6,  e_fv,  "o-", color="#2a78d6", label=f"CCFV Method, order = {order_fv:.2f}")
    plt.loglog(h_fem_c*1e6, e_fem, "s-", color="#eb6834", label=f"FEM Method, order = {order_fem:.2f}")

    #These will set up the reference slopes
    h_ref = np.array([9.0,40.0])
    for power, style in [(1,"--"),(2,":")]:
        e_ref = 2.2e-4 * (h_ref/h_ref[0])**power
        plt.loglog(h_ref,e_ref,style,color="gray",lw=1)
        plt.text(h_ref[1]*1.08, e_ref[1], f"slope {power}", color="gray", va="center")
    
    plt.xlabel("mesh component length (um)   [FV: cell width, FEM: longest triangle edge]")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()

comp_plot(l2_fv, l2_fem, "relative L2 (RMS) error", "L2 error convergence: CCFV vs P1 FEM",
                "figures/fig6_l2_comparison.png")
comp_plot(linf_fv, linf_fem, "relative L-inf error", "L-inf error convergence: CCFV vs P1 FEM",
                "figures/fig7_linf_comparison.png")

#----------------------------------------------------------------------------------------------------------------------------------------------
#This section will produce the peak temperature comparison plots with mesh size
peak_fv  = fv_results[:,4]          #FV: average of the four cells around the center
peak_fem = fem_results[:,4]         #FEM: value at the center node

plt.figure(figsize=(9, 5))
plt.semilogx(h_fv_c*1e6,  peak_fv,  "o-", color="#2a78d6", label="CCFV, staircase")
plt.semilogx(h_fem_c*1e6, peak_fem, "s-", color="#eb6834", label="P1 FEM, conforming")
plt.axhline(T_peak_exact, color="k", ls="--", lw=1, label=f"Analytic, {T_peak_exact:.6g} K")
plt.xlabel("mesh size h (um)   [FV: cell width, FEM: longest triangle edge]")
plt.ylabel("peak fuel temperature (K)")
plt.title("Peak fuel temperature vs mesh size")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("figures/fig8_peak_temperature.png", dpi=150)
plt.close()

#----------------------------------------------------------------------------------------------------------------------------------------------
#Lastly, this section produces the convergence table as a text file
#----------------------------------------------------------------------------------------------------
#Convergence table: errors and observed orders at every level, for both methods
def pairwise_orders(h, e):
    """Observed order between each level and the one before it (blank for the first level)."""
    orders = np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])
    return [""] + [f"{o:.2f}" for o in orders]

lines = []
for name, N, h, l2, linf, peak in [("CCFV", N_fv,  h_fv_c,  l2_fv,  linf_fv,  peak_fv),
                                    ("FEM",  N_fem, h_fem_c, l2_fem, linf_fem, peak_fem)]:
    o_l2, o_linf = pairwise_orders(h, l2), pairwise_orders(h, linf)
    lines.append(f"{name}")
    lines.append(f"{'unknowns':>10} {'h (um)':>8} {'L2 (rel)':>10} {'order':>6} {'Linf (rel)':>11} {'order':>6} "
                 f"{'peak T (K)':>12} {'peak err (K)':>13}")
    for k in range(len(h)):
        lines.append(f"{int(N[k]):10d} {h[k]*1e6:8.1f} {l2[k]:10.3e} {o_l2[k]:>6} {linf[k]:11.3e} {o_linf[k]:>6} "
                     f"{peak[k]:12.6g} {peak[k]-T_peak_exact:+13.3e}")
    lines.append("")
lines.append(f"Analytic peak temperature: {T_peak_exact:.6g} K   (T_s = {p.T_s} K, Q = {p.Q} W/m)")

table = "\n".join(lines)
print(table)
with open("figures/convergence_table.txt", "w") as f:
    f.write(table)