from mpi4py import MPI
import dolfinx as dfx
import dolfinx.fem.petsc
import ufl
from typing import Union, Optional, List, Callable
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def mass_form(
    V: dfx.fem.FunctionSpace, u: dfx.fem.function.Function | ufl.argument.Argument
) -> ufl.form.Form:
    v = ufl.TestFunction(V)
    # mass form
    mass_form = u * v * ufl.dx(domain=V.mesh)
    return mass_form


def stiffness_form(
    V: dfx.fem.FunctionSpace,
    u: dfx.fem.function.Function | ufl.argument.Argument,
    kappa_function: dfx.fem.function.Function,
    facet_tags: dfx.mesh.meshtags,
    eta: Optional[float] = None,
) -> ufl.form.Form:
    if eta is None:
        degree = V.element.basix_element.degree
        eta = degree * (degree + 2) * 4.0
    v = ufl.TestFunction(V)

    # define normal vector and mesh size
    nF = ufl.FacetNormal(V.mesh)
    hK = ufl.CellDiameter(V.mesh)

    hF_b = hK
    hF_i = ufl.conditional(ufl.lt(hK("+"), hK("-")), hK("+"), hK("-"))

    kappa_b = kappa_function
    kappa_i = (2 * kappa_function("+") * kappa_function("-")) / (
        kappa_function("+") + kappa_function("-")
    )

    aF_b = kappa_b / hF_b
    aF_i = kappa_i / hF_i

    stiffness_form_cell = kappa_function * ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx

    avg_u = kappa_i * ufl.avg(
        ufl.grad(u)
    )  # Note that the multiplication wiht 1/2 is implicit through the avg
    avg_v = kappa_i * ufl.avg(ufl.grad(v))

    jmp_u = ufl.jump(u, nF)
    jmp_v = ufl.jump(v, nF)

    stiffness_form_interior = (
        -ufl.dot(avg_u, jmp_v) * ufl.dS
        - ufl.dot(avg_v, jmp_u) * ufl.dS  # (C inner faces)
        + (eta * aF_i) * ufl.dot(jmp_v, jmp_u) * ufl.dS
    )

    ds = ufl.Measure("ds", domain=V.mesh, subdomain_data=facet_tags)

    stiffness_form_boundary = (
        -kappa_b * ufl.dot(ufl.grad(u), v * nF) * ds((100, 101, 102))
        - kappa_b * ufl.dot(ufl.grad(v), u * nF) * ds((100, 101, 102))
        + (eta * aF_b) * u * v * ds((100, 101, 102))
    )

    stiffness_form = (
        stiffness_form_cell + stiffness_form_interior + stiffness_form_boundary
    )
    return stiffness_form
