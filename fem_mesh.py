#This script is responsible for building the triangular ring mesh used by the FEM solver
import numpy as np       #Math stuff
import parameters as p   #Radii of the fuel pin
from cartesian_grid import FUEL, GAP, CLAD   #Same material labels as the FV grid (0, 1, 2)

def tri_mesh(level):
    #Below defines how many initial ring layers will be in each region
    n_fuel  = 8  * level #Rings within the fuel region
    n_gap   = 2  * level #Rings within the gap region
    n_clad  = 3  * level #Rings within the cladding region
    n_theta = 32 * level #Number of angles around the circle (i.e points our "circles" will have)

    #Finds the radii of each ring layer's location
    r = [0.0] #Defines Ring 0 (located at the centerpoint)
    layer_mat = [] #An array that stores the material information between ring j and j+1
    #This for loop will define the radius of each ring between a defined start and end, along with the material associated to said layers
    #The variables in the for loop are as follows:Start & End (the a and b points of a material region), count (the amount of ring layers in said region), and material ID of the region
    for s, e, c, m in [(0.0,      p.R_fuel, n_fuel, FUEL),
                       (p.R_fuel, p.R_in,   n_gap,  GAP),
                       (p.R_in,   p.R_out,  n_clad, CLAD)]:
        r.extend(np.linspace(s,e,c+1)[1:]) #This will add onto the radial profiles of the r array for each layer. the "[1:]" skips the zero-layer to not override it
        layer_mat.extend([m] * c) #Adds the c amount of material ids associated with the radii collected above

    r = np.array(r)  #converts the regular radial values array into a numpy array
    n_ring = len(r) - 1 #Determines the total number of rings within the system minus the initial zero-ring

    #This function will define the spoke angles of each theta value
    theta = 2 * np.pi * np.arange(n_theta)/n_theta

    #Below is a function that will act as the numbering rule.
    #The rule will begin at the center node (node 0) and go ring-by-ring, spoke-by-spoke
    #"% n_theta" wraps spoke n_theta back to spoke 0 which closes the circle
    def idx(j,k):
        return 1 + (j - 1) * n_theta + (k % n_theta)

    #This section will define the coordinates of each node, storing them in the exact same way they are numbered
    nodes = [[0.0,0.0]] #initial node array, contains the point for node 0
    #This double loop will go through each space between each ring layer and define nodes along the spokes in a ccw pattern
    for j in range(1, n_ring + 1):
        for k in range(n_theta):
            nodes.append([(r[j]*np.cos(theta[k])), r[j]*np.sin(theta[k])]) #Finds the x and y point of a given ring radius using a given spoke angle
    nodes = np.array(nodes) #Converts the nodes array into a numpy array

    #Below will focus on the construction of the triangles and assigning their material properties
    #Both of these will store the triangular points and the material properties of the triange respectively
    tris = []
    mat  = []

    #We will divide the triangle construction into two loops: The center and everything else. Because the center
    #is a shared node as many triangles will touch this center, constructing a triangular mesh around the center
    #needs extra consideration
    for k in range(n_theta): #center triangle loop
        tris.append([0, idx(1,k), idx(1, k+1)]) #Center, node at circle 1 spoke 1, node at circle 1 spoke 2
        mat.append(layer_mat[0]) #defines the center triangles as fuel triangles

    #This loop will handle the non-center triangles that don't share one common point
    for j in range(1, n_ring): #Loops for rings 1 to N-1
        for k in range (n_theta): #Loops for every angle in the mesh
            a = idx(j,k)     #ring j angle k
            b = idx(j+1,k)   #ring j+1 angle k
            c = idx(j+1,k+1) #ring j+1 angle k+1
            d = idx(j,k+1)   #ring j angle k+1
            tris.append([a,b,c]) #appends the first triangle in an outward ccw order
            tris.append([a,c,d]) #appends the second triangle in the same type of order
            #a material id is appended twice: once for each triangle appended during a loop
            mat.append(layer_mat[j])
            mat.append(layer_mat[j])

    #Lastly, the outer layer needs to have a boundary definition for the surface temp
    outer = np.array([idx(n_ring,k) for k in range(n_theta)]) #This defines ALL triangle nodes on the Nth ring as surface nodes

    return nodes, np.array(tris), np.array(mat), outer

#Because the triangles have different shapes, there is not an easy way to define an h value for mesh size. So the function below acts as a workaround
def mesh_size(nodes,tris):
    P = nodes[tris] #creates an array of the coordinates of each triangle's node trio
    edges = [P[:,1] - P[:,0], P[:,2] - P[:,1], P[:,0] - P[:,2]] #Finds the edge vectors of every triangle at once
    return max(np.linalg.norm(e, axis=1).max() for e in edges) #This turns the x,y coords into a single hypotenuse length, then takes the longest one from each edge, and then finally takes the longest one out of the remaining 3


#Below is an ai generated block used to test, remember to delete
if __name__ == "__main__":
    #---- Self-check: run this file directly ----
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    print("level   nodes   triangles   h_max (um)   all CCW   outer on R_out   area error")
    for level in [1, 2, 4, 8]:
        nodes, tris, mat, outer = tri_mesh(level)
        P = nodes[tris]
        area = 0.5 * ((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
                      - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))   #signed triangle areas
        on_circle = np.allclose(np.hypot(nodes[outer, 0], nodes[outer, 1]), p.R_out)
        area_err = abs(area.sum() - np.pi * p.R_out**2) / (np.pi * p.R_out**2)
        print(f"{level:5d}  {len(nodes):6d}  {len(tris):10d}  {mesh_size(nodes, tris)*1e6:11.1f}  "
              f"{str(np.all(area > 0)):>8}  {str(on_circle):>15}   {area_err:.2e}")

    #Plot the level 1 mesh with a zoom on the gap
    nodes, tris, mat, outer = tri_mesh(1)
    cmap = ListedColormap(["#f3c88f", "#b9d5ea", "#d6d5d1"])   #fuel, gap, clad
    t = np.linspace(0, 2 * np.pi, 600)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, zoom in zip(axes, [False, True]):
        ax.tripcolor(nodes[:, 0] * 1e3, nodes[:, 1] * 1e3, tris, facecolors=mat, cmap=cmap, vmin=-0.5, vmax=2.5)
        ax.triplot(nodes[:, 0] * 1e3, nodes[:, 1] * 1e3, tris, color="k", lw=0.35)
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        if zoom:
            for Rr in (p.R_fuel, p.R_in):
                ax.plot(Rr * np.cos(t) * 1e3, Rr * np.sin(t) * 1e3, "r-", lw=0.8)
            ax.set_xlim(3.6, 4.9)
            ax.set_ylim(-0.25, 1.05)
            ax.set_title("Zoom on gap (red = true interfaces)")
        else:
            ax.set_title(f"Triangle mesh, level 1: {len(nodes)} nodes, {len(tris)} triangles")
    plt.tight_layout()
    plt.savefig("tri_mesh.png", dpi=150)
    plt.show()