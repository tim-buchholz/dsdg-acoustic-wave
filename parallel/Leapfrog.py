#!/usr/bin/env python3

# usage: mpirun -np N_PROCESSES [--oversubscribe] DomainSplittingDG
#       [-h] [--mesh_dir MESH_DIR] [--hdf5_source HDF5_SOURCE] [--ic {zero}]
#       [--dbc {sin,window_sin}] [--sin_frequency SIN_FREQUENCY]
#       [--window_sin_params WINDOW_SIN_PARAMS WINDOW_SIN_PARAMS WINDOW_SIN_PARAMS]
#       [--solvingType {direct,iterative}] [--direct_method DIRECT_METHOD]
#      [--iterative_method ITERATIVE_METHOD] [--preconditioner PRECONDITIONER]
#       [--max_iterations MAX_ITERATIONS] [--tol TOL] [-v]
#       tau T

import os

# Prevent thread explosion in BLAS / LAPACK / MKL / OpenMP:
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from mpi4py import MPI
from petsc4py import PETSc
import dolfinx as dfx
import dolfinx.fem.petsc
from typing import Optional, Callable, Tuple
import numpy as np
import sys
import logging
from time import time, sleep
from pathlib import Path
from datetime import datetime
from Functions import cutoff_C2
from Domain import Domain, SubDomain
import adios4dolfinx
import ufl
import os
import shutil
from Meshing import get_h
from Norms import L2_project, L2_project_func
from SWIP import mass_form, stiffness_form
from Simulation import simulation_summary
import tqdm

# mpirun -np 6 python3 parallel/Leapfrog.py 0.0001 0.1 --mesh_dir reference_mesh --solvingType iterative --output_mode equidistant --output_equidistant_N 1000

###
# CLI definition
###
import argparse

parser = argparse.ArgumentParser(
    prog=f"mpirun -np N_PROCESSES [--oversubscribe] DomainSplittingDG",
    description=">>> DS-DG: Simulation Script of Domain Splitting applied to the wave equation with DG space discretization (%(prog)s tau T) <<<",
    epilog=">>>  DS-DG Script  <<<",
)
# time stepping arguments
time_stepping = parser.add_argument_group("time stepping")
time_stepping.add_argument("tau", type=float, help="time step size")
time_stepping.add_argument("T", type=float, help="final time")
# mesh dir
mesh_IO = parser.add_argument_group("Mesh IO")
mesh_IO.add_argument(
    "--mesh_dir",
    type=str,
    default="meshes",
    help="directory, where mesh files are saved",
)
mesh_IO.add_argument(
    "--hdf5_source",
    type=str,
    default="Omega",
    help="main hdf5 file naming with submeshing information",
)
simulation_data = parser.add_argument_group("simulation data")
simulation_data.add_argument("--ic", type=str, choices=["zero"], default="zero")
simulation_data.add_argument(
    "--dbc", type=str, choices=["sin", "window_sin"], default="window_sin"
)
simulation_data.add_argument("--sin_frequency", type=float, default=0.0125)
simulation_data.add_argument(
    "--window_sin_params",
    type=float,
    nargs=3,
    default=[1.0, 3.0, 0.5],
    help="Parameter for windowed sin boundary condition: [y1, y2, s]. Generates C^2 Function which is 1 in [y1, y2] and 0 outside of (y1-s,y2+s).",
)
simulation_data.add_argument("--rhs", type=str, choices=["zero", "mms"], default="zero")
simulation_data.add_argument(
    "--kappa_1",
    type=float,
    default=1.5,
    help="value of kappa in cells with meshtag 1 (outer material)",
)
simulation_data.add_argument(
    "--kappa_2",
    type=float,
    default=1.0,
    help="value of kappa in cells with meshtag 2 (inner material)",
)
# Linear Solvers
linear_solver = parser.add_argument_group("linear solver")
linear_solver.add_argument(
    "--solvingType", type=str, choices=["direct", "iterative"], default="direct"
)
linear_solver.add_argument(
    "--direct_method", type=str, default="cholesky", help="choose direct petsc solver"
)
linear_solver.add_argument(
    "--iterative_method",
    type=str,
    default="cg",
    help="choose underlying iterative petsc solver",
)
linear_solver.add_argument(
    "--preconditioner", type=str, default="jacobi", help="choose preconditioner"
) # icc not availible in parallel
linear_solver.add_argument(
    "--max_iterations", type=int, default=1000, help="maximum number of iterations"
)
linear_solver.add_argument(
    "--tol", type=float, default=1e-12, help="tolerance for linear solver"
)
# output options
output = parser.add_argument_group("output")
output.add_argument(
    "--output_mode", type=str, choices=["last", "equidistant", "all"], default="last"
)
output.add_argument("--output_equidistant_N", type=int, default=100)
output.add_argument("--solution_dir", type=str, default="solutions")
output.add_argument("--solution_name", type=str, default="solLF")
# version
parser.add_argument("-v", "--version", action="version", version="%(prog)s 0.1.0")
args = parser.parse_args()
JIT_OPTIONS = {
    "cffi_extra_compile_args": ["-Ofast", "-march=native"],
    "cache_dir": f"{str(Path.cwd())}/.cache",
    "cffi_libraries": ["m"],
}
###
# setup arguments
###
t_before_script = time()
mesh_dir = Path(args.mesh_dir)
hdf5_sourcefile = Path(args.hdf5_source)
# Linear Solver arguments
solvingType = args.solvingType
iterative_method = args.iterative_method
preconditioner = args.preconditioner
max_iterations = args.max_iterations
abs_tolerance = args.tol
rel_tolerance = args.tol


def LinearSolver(
    form: dfx.fem.forms.Form,
    V: dfx.fem.function.FunctionSpace,
    bcs: list[dfx.fem.bcs.DirichletBC] = [],
) -> PETSc.Mat | PETSc.KSP:
    A = dfx.fem.petsc.assemble_matrix(form, bcs=bcs)
    A.assemble()
    solver = PETSc.KSP().create(V.mesh.comm)
    solver.setOperators(A)
    if solvingType == "direct":
        # FenicsX interface
        solver.setType(PETSc.KSP.Type.PREONLY)
        solver.getPC().setType(
            PETSc.PC.Type.CHOLESKY
        )  # or e.g. Type.LU, see https://www.mcs.anl.gov/petsc/petsc4py-current/docs/apiref/petsc4py.PETSc.PC.Type-class.html
    elif solvingType == "iterative":
        solver.setType(iterative_method)  # e.g. PETSc.KSP.Type.CG
        solver.getPC().setType(preconditioner)  # e.g. PETSc.PC.Type.ICC
        solver.setTolerances(
            rtol=rel_tolerance, atol=abs_tolerance, max_it=max_iterations
        )
    else:
        raise NotImplementedError
    return A, solver


###
# setup MPI communicators
###
comm = MPI.COMM_WORLD
subdomain_rank = comm.Get_rank()
N_subdomains = comm.Get_size()
###
# setup Logger
###
_name = sys.argv[0].split("/")[-1].split(".")[-2]
log_file = Path(f"log/{_name}.log")
if subdomain_rank == 0:
    logging.basicConfig(
        level=logging.DEBUG, datefmt="%m-%d %H:%M", filename=log_file, filemode="w"
    )
else:
    logging.basicConfig(
        level=logging.DEBUG,
        datefmt="%m-%d %H:%M",
        filename=log_file,
        filemode="a",  # append for others
    )
logger = logging.getLogger(f"{_name} rank {subdomain_rank}")
console = logging.StreamHandler()
console.setLevel(logging.INFO)
formatter = logging.Formatter("%(name)-12s: %(levelname)-8s %(message)s")
console.setFormatter(formatter)
logger.addHandler(console)
#
if subdomain_rank == 0:
    now = datetime.now()
    logger.info(f"Started Leapfrog method with {args}")
    for key in vars(args):
        logger.info(f"# {key} : {vars(args)[f'{key}']}")
    logger.info(f"now = {now}")
    logger.info(f"== Starting parallel run with {N_subdomains} processes")

###
#  Read in domains
###
mesh_dir = Path(args.mesh_dir)
hdf5_source_global = mesh_dir.joinpath((args.hdf5_source + ".hdf5"))
Omega = Domain(hdf5_source_global, comm)
degree = Omega.V.element.basix_element.degree
u = dfx.fem.Function(Omega.V)
logger.info(f"Number of local DoF's: {len(u.x.array)}")
hmin_loc = get_h(Omega.mesh, mode="min")
hmin = comm.allreduce(hmin_loc, op=MPI.MIN)
if subdomain_rank == 0:
    logger.info(f"Minimum h in global mesh: {hmin}")

tauCfl_heuristic = 2*hmin/(max(args.kappa_1, args.kappa_2)*degree) 
if args.tau > tauCfl_heuristic:
    logger.warning("Make sure, that the CFL is satisfied. Heuristical it is not.")

boundary_tags = Omega.boundary_tags
material_tags = Omega.material_tags

kappa_outer = dfx.fem.Expression(
    dfx.fem.Constant(Omega.V.mesh, PETSc.ScalarType(args.kappa_1)),
    Omega.V.element.interpolation_points(),
)
kappa_inner = dfx.fem.Expression(
    dfx.fem.Constant(Omega.V.mesh, PETSc.ScalarType(args.kappa_2)),
    Omega.V.element.interpolation_points(),
)
kappa = dfx.fem.Function(Omega.V)
kappa.interpolate(kappa_outer, cells0=material_tags.find(1))  # outer material
kappa.interpolate(kappa_inner, cells0=material_tags.find(2))  # inner material

comm.Barrier()
logger.info(f"Domain ready on rank {subdomain_rank}")

# output options
solution_dir = Path(args.solution_dir)

identifier_parameters = {
    "TI": "LF",
    "N_SD": int(N_subdomains),
    "h": float(Omega.h_gmsh),
    "degree": int(Omega.degree),
    "tau": float(args.tau),
    "T": float(args.T),
    "solve_type": solvingType,
}

local_output_folder = solution_dir.joinpath(repr(identifier_parameters))
local_output_folder.mkdir(exist_ok=True, parents=True)
local_output_filename = local_output_folder.joinpath(
    f"{args.solution_name}.bp"
)


output_equidistant_N = args.output_equidistant_N
if args.output_mode == "all":
    adios4dolfinx.write_mesh(local_output_filename, Omega.V.mesh)
    adios4dolfinx.write_meshtags(
        local_output_filename, Omega.V.mesh, material_tags, meshtag_name="material_tag"
    )
    def output(n, tn, un, vn):
        adios4dolfinx.write_function(local_output_filename, un, time=tn, name="u")
        adios4dolfinx.write_function(local_output_filename, vn, time=tn, name="v")
elif args.output_mode == "equidistant":
    adios4dolfinx.write_mesh(local_output_filename, Omega.V.mesh)
    adios4dolfinx.write_meshtags(
        local_output_filename, Omega.V.mesh, material_tags, meshtag_name="material_tag"
    )
    def output(n, tn, un, vn):
        if n % output_equidistant_N == 0:
            adios4dolfinx.write_function(local_output_filename, un, time=tn, name="u")
            adios4dolfinx.write_function(local_output_filename, vn, time=tn, name="v")
else:  # (args.output_mode == 'last')
    def output(n, tn, un, vn):
        pass


# Simulation data
t0 = 0.0
tau = args.tau
T = args.T
N_t = int(round(T / tau))
assert np.isclose(N_t * tau, T, rtol=0.0, atol=args.tol, equal_nan=False)
if args.ic == "zero":
    initial_value = lambda x: 0 * x[0]
    initial_velocity = lambda x: 0 * x[0]
omega = args.sin_frequency
y_window_1, y_window_2, s_window = args.window_sin_params
if args.dbc == "sin":

    def bnd_func(t_eval):
        return lambda x: ufl.sin(1.0 / (omega) * t_eval) + 0 * x[0]

elif args.dbc == "window_sin":

    def bnd_func(t_eval):
        return (
            lambda x: ufl.sin(1.0 / (0.0125) * t_eval)
            * cutoff_C2(x[1], y_window_1, y_window_2, s_window)
            + 0 * x[0]
        )


if args.rhs == "zero":
    u_exakt = None

    def f(t_eval):
        return lambda x: 0.0 * x[0]

elif args.rhs == "mms":
    raise NotImplementedError("Not yet.")
###
#  define Functions and Variables
###
x = ufl.SpatialCoordinate(Omega.V.mesh)
# tn
tn = dfx.fem.Constant(Omega.V.mesh, t0)
tn_plus = dfx.fem.Constant(Omega.V.mesh, t0 + tau)
# ic
u0 = initial_value(x)
v0 = initial_velocity(x)
# rhs
fn = f(tn)(x)
fn_plus = f(tn_plus)(x)
# dirichlet bc func
gn = bnd_func(tn)(x)
gn_plus = bnd_func(tn_plus)(x)
# tau const
tau_ufl = dfx.fem.Constant(Omega.V.mesh, tau)
# solution vectors
un_plus = dfx.fem.Function(Omega.V)
vn_plus = dfx.fem.Function(Omega.V)
vn_half = dfx.fem.Function(Omega.V)
# # startup by L2 Projection
if args.ic == "zero":
    un = dfx.fem.Function(Omega.V)
    vn = dfx.fem.Function(Omega.V)
else:
    un = L2_project(Omega.V, u0)
    vn = L2_project(Omega.V, v0)

# boundary measure
Omega.V.mesh.topology.create_connectivity(
    Omega.V.mesh.topology.dim - 1, Omega.V.mesh.topology.dim
)
boundary_ds = ufl.Measure(
    "ds", domain=Omega.V.mesh, subdomain_data=boundary_tags
)

eta = degree * (degree + 2) * 4.0

###
#  Prepare Leapfrog steps
###
if subdomain_rank == 0:
    logger.info("preparing system solver and rhs for Leapfrog steps")
u = ufl.TrialFunction(Omega.V)
phi = ufl.TestFunction(Omega.V)
system_form = dfx.fem.form(
    mass_form(Omega.V, u),
    jit_options=JIT_OPTIONS,
)
A_sys, solverSystem = LinearSolver(system_form, Omega.V)
hK = ufl.CellDiameter(Omega.V.mesh)
nF = ufl.FacetNormal(Omega.V.mesh)
aF_b = kappa / hK
rhs_form_1 = dfx.fem.form(
    mass_form(Omega.V, vn)
    - tau_ufl/2 * stiffness_form(
        Omega.V, un, kappa, boundary_tags
    )
    + tau_ufl/2 * mass_form(Omega.V, fn)
    + tau_ufl/2
    * (
        -kappa * ufl.dot(ufl.grad(phi), (gn) * nF)
        + (eta * aF_b) * (gn) * phi
    )
    * boundary_ds(101),  # only dirichlet
    jit_options=JIT_OPTIONS,
)
b1 = dfx.fem.petsc.create_vector(rhs_form_1)
rhs_form_2 = dfx.fem.form(
    mass_form(Omega.V, vn_half)
    - tau_ufl / 2 * stiffness_form(Omega.V, un_plus, kappa, boundary_tags)
    + tau_ufl / 2 * mass_form(Omega.V, fn_plus)
    + tau_ufl / 2
    * (-kappa * ufl.dot(ufl.grad(phi), (gn_plus) * nF) + (eta * aF_b) * (gn_plus) * phi)
    * boundary_ds(101),  # only dirichlet
    jit_options=JIT_OPTIONS,
)
b2 = dfx.fem.petsc.create_vector(rhs_form_2)
comm.Barrier()
###
#  prepare KSP objects
###
if subdomain_rank == 0:
    logger.info("Initialization done")
    t_begin = time()
    logger.info("Calling setUp on KSP solver objects:")
solverSystem.setUp()
if subdomain_rank == 0:
    t_sys_setUp = time()
    logger.info(f"System solver setup time: {t_sys_setUp-t_begin}")
    logger.info("Starting time loop")
    t_time_loop_0 = time()
comm.Barrier()
# ###
# #  Time Loop
# ###
if subdomain_rank == 1:
    pbar = tqdm.tqdm(total=N_t)
n_info = int(round(N_t / 10))
for n in range(N_t):
    tn_float = n * tau
    tn.value = tn_float
    tn_plus.value = tn_float + tau
    # half step v
    with b1.localForm() as loc_b:
        loc_b.set(0)
    dfx.fem.petsc.assemble_vector(b1, rhs_form_1)
    b1.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    solverSystem.solve(b1, vn_half.x.petsc_vec)
    vn_half.x.scatter_forward()
    # full step u
    un_plus.x.array[:] = un.x.array + tau*vn_half.x.array
    # half step v
    with b2.localForm() as loc_b:
        loc_b.set(0)
    dfx.fem.petsc.assemble_vector(b2, rhs_form_2)
    b2.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    solverSystem.solve(b2, vn_plus.x.petsc_vec)
    vn_plus.x.scatter_forward()

    # optional output
    if subdomain_rank == 1 and (n + 1) % n_info == 0:
        pbar.update(n_info)
    output(n, tn_float, un, vn)

    # update
    un.x.array[:] = un_plus.x.array
    vn.x.array[:] = vn_plus.x.array


comm.Barrier()
if subdomain_rank == 1:
    pbar.close()
if subdomain_rank == 0:
    t_time_loop_End = time()
    t_timeloop = t_time_loop_End - t_time_loop_0
    logger.info(f"Time loop finished after time: {t_timeloop}")
logger.info(f"Max DoF value un: {np.max(un.x.array)}")

# output final solution
if args.output_mode == "last":
    adios4dolfinx.write_mesh(local_output_filename, Omega.V.mesh)
    adios4dolfinx.write_meshtags(
            local_output_filename, Omega.V.mesh, material_tags, meshtag_name="material_tag"
        )
adios4dolfinx.write_function(local_output_filename, un, time=T, name="u")
adios4dolfinx.write_function(local_output_filename, vn, time=T, name="v")
comm.Barrier()
# simulation summary
if subdomain_rank == 0:
    simulation_summary(t_timeloop, Omega.num_global_dofs, N_t, N_subdomains, 2)
###
#  copy log files
###
shutil.copy(log_file, local_output_folder)
submeshing_log_file = Path("log/submeshing.log")
shutil.copy(submeshing_log_file, local_output_folder)
comm.Barrier()

# comm_self = MPI.COMM_SELF
# from Plotting import plot_sol_with_object

# if subdomain_rank == 0:
#     read_mesh = adios4dolfinx.read_mesh(local_output_filename, comm_self)
#     read_V = dfx.fem.functionspace(read_mesh, ("DG", degree))
#     read_u = dfx.fem.Function(read_V)
#     adios4dolfinx.read_function(local_output_filename, read_u, time=T, name="u")
#     filename = Path(f"plot/LeapfrogPlot.png")
#     plot_sol_with_object(read_V, read_u, Omega.object, filename)

logging.shutdown()
comm.Barrier()
# MPI.Finalize()
