# 430-fuel-pin-heat-analysis

===#HOW TO RUN#===
Set parameters in the parameters script and hit save
Run the runanalysis.py script, this will run the complete analysis

==#CODE FUNCTIONS#==
analytic.py = Holds the analytical solution. This allows the script to find the exact temperatures at a given location in the fuel pin

cartesian_grid.py = Creates the components necessary for construcing the cartesian grid. Also contains the material IDs used to set up the masks used by the other analysis scripts

ccfvsolver.py = Runs the numerical analysis of the cartesian grid using the Cell-Centered Finite Volume Method

ccfv_mms.py = This is a convergence test used to verify the actual solver due to some mismatches with the expected order. The test proves that the solver itself is not the problem, but rather the staircase method employed on a curved surface is

ccfv_conv = This runs the convergence analysis for the cartesian grid on the pin's cross-section

fem_mesh = This is responsible for constructing the triangular ring mesh that will be used by the Finite Element Method

femsolver = Runs the FEM calculation using the triangular mesh

fem_conv = Runs the same convergence analysis as the cartesian grid but modified for the FEM mesh

runanalysis.py = The "run everything" code. This runs the full analysis and provides detailed plots and figures of the meshes, temp distributions, and convergence analyses