#This script is responsible for generating the cartesian grid used by the CCFV Solver

import numpy as np       #Math stuff
import parameters as p   #Uses defined material properties we set earlier

#To assign material properties to each cell, we will designate labels for the mesh cells and tie numbers to them
FUEL, GAP, CLAD, OUTSIDE = 0, 1, 2, -1
#Because a number of the cells will be outside the problem system, we needed to add an additional "outside" label

#The function will build an nxn cartesian grid that will serve as the FV mesh
def cartesian_grid(n):
    h = 2 * p.R_out/n   #This defines the cell width based on the total system radius (The outer cladding radius)
    edges = np.linspace(-p.R_out, p.R_out, n+1) #Creates the n+1 edges for n cells (Essentially constructs the perimeter of each cell). This also centers the problem at the origin
    centerpts = 0.5 * (edges[:-1]+edges[1:]) #Finds the midpoint of each cell. This will be used to determine the cell material and used as the center for our CCFV solver
    
    #To construct the mesh, we use np.meshgrid. This numpy command outputs two 2D matrices
    #that contain the x and y coordinates of each cells respectively. So entry 00 of both
    #generated matrices would give you the x and y coordinate pair for cell 0
    X, Y = np.meshgrid(centerpts, centerpts, indexing="ij")

    #centerpts is listed twice, once as a command to pull all x coords and again to pull
    #all y coords. The "indexing" portion will position the entries as [i,j] arrays
    #rather than the default [j,i]

    #The code below uses the two coordinate matrices to find the hypotenuse of each point, giving an array or radii
    R = np.hypot(X,Y)

    #This concludes the grid setup, the only thing left to do is to assign ids to the cells for mat props
    mat = np.full((n,n), OUTSIDE) #Creates an "empty space" matrix of outside (nothing but -1 entries). The code below fills that empty space
    mat[R < p.R_out] = CLAD
    mat[R < p.R_in] = GAP
    mat[R < p.R_fuel] = FUEL

    cell_id = np.full((n,n),-1) #Another nxn array that will contain the cell IDs. All are -1, meaning they're "inactive"
    active = mat != OUTSIDE #Creates an array of booleans where all outside cells are false (thus zero). This seperates active cells from inactive cells
    N = int(active.sum()) #Finds the total number of active cells
    cell_id[active] = np.arange(N) #Finally assigns an ID number for the cell to later call upon. Cells are numbered left-to-right, 0 to N-1
    
    return h, X, Y, R, mat, cell_id, N