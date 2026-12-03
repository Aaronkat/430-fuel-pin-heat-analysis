#This script solves for the temperature distribution using FEM and a triangular mesh
import numpy as np #math stuff
import scipy.sparse as sp #Allows for sparse matrix rather than a matrix with several zero-entries (like in the ccfv solver)
from scipy.sparse.linalg import spsolve #this will be used to solve the free-node system
import parameters as p #Same parameters
from cartesian_grid import FUEL, GAP, CLAD #Mat ids we will use to assign mat props
from fem_mesh import tri_mesh #The mesh builder function

def femsolver(level):
    nodes, tris, mat, outer = tri_mesh(level) #Runs the mesh builder using the current refinement level
    n_nodes = len(nodes)  #Total number of unknowns
    n_tris  = len(tris)   #Total number of triangles

    #The triangles now must have the material properties applied to them
    k_tri = np.zeros(n_tris) #Creates a zero vector array with n_tries entries (one for each triangle)
    #The 3 lines below will assign a k-value into the k_tri spots associated with the material id in the equivalent mat spots
    k_tri[mat == FUEL] = p.k_fuel
    k_tri[mat == GAP]  = p.k_gap
    k_tri[mat == CLAD] = p.k_clad

    #A source term also needs to be established
    q_vol = p.Q / (np.pi * p.R_fuel**2) #volumetric heat source
    s_tri = np.zeros(n_tris) #Same as k_tri, only this one will assign source term properties to the triangles within the fuel region
    s_tri[mat == FUEL] = q_vol #All fuel triangles have a heat source, the rest are zeros

    #These will store the information for the sparse matrix builder
    row    = []
    column = []
    value  = []
    f = np.zeros(n_nodes) #This will be the rhs (or load) vector, one entry for every node. Our source vector

    grad = [[-1, 1, 0],    #This is the reference gradient. This will be multiplied bt the inverse jacobian in the loop below (done via linalg.solve)
            [-1, 0, 1]]

    for e in range(n_tris):
        #This section will extract the corners and their coordinates
        corners = tris[e] #Corner points of triangle e
        x1, x2, x3 = nodes[corners] #Coordinates of triangle e's corner points

        #The Jacobian
        J = np.column_stack([x2-x1 , x3-x1]) #sets up the jacobian to get the hat function
        detJ = np.linalg.det(J) #This also serves as a check to make sure the function is counter clockwise (will be greater than zero)
        area = detJ/2

        #With the gradient and the jacobian, the tent function gradient can now be found
        B = np.linalg.solve(J.T, grad) #Solves the Ax=b function using the transpose of T and the gradient

        #This will solve for the local stiffness matrix
        Ke = k_tri[e] * area * (B.T @ B)

        #This will solve for the local element source
        fe = s_tri[e] * area / 3 #Divided between each of the three corner nodes

        #This mini-loop pair will append the local stiffness matrix and source vector into the global matrix
        for b in range(3): #Loops through test functions
            f[corners[b]] += fe
            for a in range(3):
                row.append(corners[b])    #Three entries per row
                column.append(corners[a]) #One entry per column
                value.append(Ke[b,a])     #The value that is appended
    
    #The global sparse matrix now needs to be constructed. Same idea as the ccfv solver
    A = sp.coo_matrix((value, (row,column)), shape=(n_nodes,n_nodes)).tocsr()

    #The next step is to apply the surface temperature condition to the system. Firstly, the surface nodes need to be separated from the rest
    free = np.ones(n_nodes, dtype=bool) #This will be a mask, similar to mat
    free[outer] = False                 #Differentiates the outer nodes as fixed
    A_free  = A[free][:,free]           #Cuts the sparse node rows and columns belonging to the fixed points; isolates the free points
    A_fixed = A[free][:,outer]          #Vice versa, this will be applied to the source terms
    g = np.full(len(outer),p.T_s)            #The actual surface temperature bc

    rhs = f[free] - A_fixed @ g         #Assembles the right-hand-side vector

    #Solves the sparse matrix function
    T_free = spsolve(A_free, rhs)

    #Now the temperature array must be reassembled
    T = np.zeros(n_nodes)
    T[free]  = T_free
    T[outer] = p.T_s

    return T, nodes, tris, mat

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    level = 4
    T, nodes, tris, mat = femsolver(level)

    x = nodes[:,0] * 1e3                         #node coordinates in mm
    y = nodes[:,1] * 1e3
    t = np.linspace(0, 2*np.pi, 600)             #angles for drawing the true interfaces

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, zoom in zip(axes, [False, True]):
        im = ax.tripcolor(x, y, tris, T, shading="gouraud", cmap="inferno")   #linear inside each triangle, like P1
        for Rr in (p.R_fuel, p.R_in, p.R_out):                                 #true interface circles
            ax.plot(Rr*np.cos(t)*1e3, Rr*np.sin(t)*1e3, color="cyan", lw=0.6)
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        if zoom:
            ax.triplot(x, y, tris, color="white", lw=0.3, alpha=0.6)           #show the mesh in the zoom
            ax.set_xlim(2.6, 3.6)
            ax.set_ylim(2.6, 3.6)
            ax.set_title("Zoom on gap (white = mesh)")
        else:
            ax.set_title(f"P1 FEM temperature, level {level}")
    fig.colorbar(im, ax=axes, label="T (K)")
    plt.show()



