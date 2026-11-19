#This script will provide a function to numerically solve for the fuel pin's temperature distribution via CCFV

import numpy as np                       #Math junk
import scipy.sparse as sp                #This lets us set up a sparse matrix, which will take up significantly less space than a matrix almost full of zeros
from scipy.sparse.linalg import spsolve  #This will solve our sparse matrix when we are solving our Ax=b problem
import parameters as p                   #Our set parameters
from cartesian_grid import cartesian_grid, FUEL, GAP, CLAD, OUTSIDE   #Our material IDs and cartesian grid function

def ccfvsolver(n):
    #Firstly, the cartesian mesh must be assembled. This will be done with the earlier defined function from the cartesian grid script
    h, X, Y, R, mat, cell_id, N = cartesian_grid(n)

    #Next, general material properties need to be defined
    Q_vol = p.Q / (np.pi * p.R_fuel**2)  #The volumetric heat generation rate within the fuel chunk

    k = np.zeros((n,n))  #A matrix full of k values (Think like a k map). This will be filled with the respective k-values based on the cell IDs
    k[mat == FUEL] = p.k_fuel
    k[mat ==  GAP] = p.k_gap
    k[mat == CLAD] = p.k_clad
    #Note that outside cells will still hold k=0 as their entries

    #The A and b matrices must now be assembled. First, b will be created first as it is simpler to initially set up. It will be added onto in the upcoming loop
    b = np.zeros(N)  #Notice this is numbered based on active cells rather than all cells in the system
    b[cell_id[mat == FUEL]] += Q_vol * h**2 #This adds the volumetric heat source to all cells located within the fuel region

    #Below are the three lists that will be used to construct the sparse A matrix
    row = []     #Matrix row. This represents the row belonging to the cell_id whose balance eq it is
    column = []  #Matrix column. This records which cells are coupled to the cell of interest
    value = []   #The coefficient at (row,column)

    #Loop system to construct entries for the A matrix
    for i in range(n):
        for j in range(n): #both of these loops run through the mesh system cell by cell row by row

             #This check skips outside cells since they aren't a real part of the problem system
            if cell_id[i,j] == -1:
                continue
        
            P = cell_id[i,j]   #Row P, this cell(i,j)'s balance equation
            kP = k[i,j]        #conductivity value of the current cell
            
            #This loop finds the neighboring cells of the current cell of interest (if there is a neighbor)
            for di, dj in [(1,0),(-1,0),(0,1),(0,-1)]: #East, West, North, South
                ni = i + di
                nj = j + dj

                #If the neighboring cell doesn't exist or is a boundary cell, the surface Dirichlet condition is applied
                if ni < 0 or ni > n-1 or nj < 0 or nj > n-1 or cell_id[ni,nj] == -1:
                    row.append(P)
                    column.append(P)
                    value.append(2*kP)
                    b[P] += 2*kP*p.T_s #Adds the surface temperature to the source section

                #If there is a viable neighboring cell, a harmonic mean is calculated and recorded along with the coordinates of the two entries
                else:
                    E = cell_id[ni,nj] #Location of the neighboring cell within the function
                    kE = k[ni,nj] #conductivity of neighboring cell
                    k_h = (2 * kP * kE) / (kP + kE) #harmonic mean of conductivities

                    #Append functions for cell(i,j)
                    row.append(P)
                    column.append(P)
                    value.append(k_h)           

                    #Append Functions for neighboring cell(ni,nj)
                    row.append(P)    
                    column.append(E)
                    value.append(-k_h)
    
    #Now we construct A by building a sparse matrix
    #Below is a function that creates a sparse matrix with value entries determining contents, while row and column entries determine the location of entries.
    #The shape is listed as NXN in order to exclude the outside cells within the original nxn matrix
    #The ".toscr()" just converts a format that the next command, spsolve, works fast with. Also sums overlapping diagonal entries
    A = sp.coo_matrix((value, (row, column)), shape=(N, N)).tocsr()

    #now the Ax=b problem can be solved for x
    T_ccfv = spsolve(A,b)

    #We lastly organize these values into our established mesh grid
    T_fvgrid = np.full((n,n), np.nan)  #The nan pretty much just lists outside cells
    T_fvgrid[cell_id >= 0] = T_ccfv      #Maps the temperature values to our cells
    return T_fvgrid, h, R, mat

#AI genned test portion cuz i like heat maps
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    n = 160
    T, h, R, mat = ccfvsolver(n)

    edges = np.linspace(-p.R_out, p.R_out, n + 1) * 1e3      #cell edges in mm
    t = np.linspace(0, 2*np.pi, 600)                          #angles for drawing the true interfaces

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, zoom in zip(axes, [False, True]):
        im = ax.pcolormesh(edges, edges, T.T, cmap="inferno")   #.T: plot expects [y, x]
        for Rr in (p.R_fuel, p.R_in, p.R_out):                  #true interface circles
            ax.plot(Rr*np.cos(t)*1e3, Rr*np.sin(t)*1e3, color="cyan", lw=0.6)
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        if zoom:
            ax.set_xlim(2.6, 3.6)
            ax.set_ylim(2.6, 3.6)
            ax.set_title("Zoom on gap (cyan = true interfaces)")
        else:
            ax.set_title(f"CCFV temperature, n = {n}")
    fig.colorbar(im, ax=axes, label="T (K)")
    plt.show()


