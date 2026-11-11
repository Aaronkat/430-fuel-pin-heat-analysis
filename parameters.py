#This Script allows the user to set and change the parameters of the fuel pin

#Geometric Parameters
R_fuel = 0.4096e-2   #Fuel radius           (m)
R_in   = 0.4180e-2   #Cladding inner radius (m)
R_out  = 0.4750e-2   #Cladding outer radius (m)

#Material Parameters
k_fuel = 3.0         #Thermal Conductivity of the fuel     (W/m-K)
k_gap  = 0.3         #Thermal Conductivity of the gap      (W/m-K)
k_clad = 16.0        #Thermal Conductivity of the cladding (W/m-K)

#Source Parameter
Q = 1                #Linear Heat Generation Rate of the fuel (W/m)

#Dirichlet BC
T_s = 0              #Outer cladding surface temperature (K)


#Note: Remember to change Source and Dirichlet BC values after done testing convergence