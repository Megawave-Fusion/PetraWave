"""Production routines selected from solve_driven_c0_edge_control.py for the standalone distribution."""

from solve_native_input_knot_annulus import equilibrated

def factor_patch_element(A,width):
    k=2*width
    B=A.astype(complex)
    inverse=equilibrated(B[k:,k:])
    return inverse,B[:k,:k]-B[:k,k:]@inverse(B[k:,:k])

