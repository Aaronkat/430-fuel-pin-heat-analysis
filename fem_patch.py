#This script is responsible for running the patch test used to verify the FEM solver
import numpy as np
from fem_mesh import tri_mesh
from femsolver import fem_core


def T_linear(x, y):
    return 0.3 + 1.7 * x - 0.8 * y


for level in [1, 2, 4]:
    nodes, tris, mat, outer = tri_mesh(level)
    k_tri = np.ones(len(tris))      # uniform conductivity
    s_tri = np.zeros(len(tris))     # no source
    g = T_linear(nodes[outer, 0], nodes[outer, 1])

    T = fem_core(nodes, tris, k_tri, s_tri, outer, g)
    T_ex = T_linear(nodes[:, 0], nodes[:, 1])
    err = np.max(np.abs(T - T_ex))
    print(f"level {level}: {len(nodes)} nodes, max nodal error = {err:.2e}")