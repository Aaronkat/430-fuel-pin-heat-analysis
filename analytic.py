#This script calculates the analytical solution

import parameters as p   #Imports the established parameters
import numpy as np       #Important math stuff



def T_analytical(r):
    #Volumetric Heat Source
    Q_vol = p.Q / (np.pi * p.R_fuel**2)
    
    #Surface Temperature Calculations, obtained by backsolving
    T_in   = p.T_s + p.Q/(2*np.pi*p.k_clad) * np.log(p.R_out/p.R_in)  #Inner Clad Surface Temp
    T_fuel = T_in  + p.Q/(2*np.pi*p.k_gap)  * np.log(p.R_in/p.R_fuel) #Fuel Surface Temp

    #Converts whatever r is into a numpy array. Not required but makes sure non-array inputs don't mess up the code
    r = np.asarray(r,dtype=float)

    #Output array for every r input entry
    T = np.empty_like(r)

    #The three lines below divide the radial points into groups based on the material layers
    fuel = r < p.R_fuel
    gap  = (r >= p.R_fuel) & (r < p.R_in)
    clad = r >= p.R_in

    #Uses the region masks and each region's 1D radial formula to solve for the temperature
    T[fuel] = T_fuel + Q_vol / (4*p.k_fuel) * (p.R_fuel**2 - r[fuel]**2)
    T[gap]  = T_in   + p.Q / (2*np.pi*p.k_gap)  * np.log(p.R_in  / r[gap])
    T[clad] = p.T_s  + p.Q / (2*np.pi*p.k_clad) * np.log(p.R_out / r[clad])

    #Returns the complete temperature profile
    return T


#This is a check to make sure the analytical solution is producing the correct output. Only runs this part of the code if the .py file is directly ran
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    r = np.linspace(0, p.R_out, 500)        # 500 radii from center to clad surface
    T = T_analytical(r)

    plt.plot(r * 1e3, T)                    # r in mm
    plt.axvline(p.R_fuel * 1e3, color="gray", ls="--")   # fuel-gap interface
    plt.axvline(p.R_in * 1e3, color="gray", ls="--")     # gap-clad interface
    plt.xlabel("r (mm)")
    plt.ylabel("T (K)")
    plt.show()
    


