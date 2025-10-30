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
import basix
import shutil
import os
from Norms import L2_project, L2_project_func
from Meshing import get_h
from SWIP import mass_form, stiffness_form
from Simulation import simulation_summary
import tqdm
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
simulation_data.add_argument("--ic", type=str, choices=['zero'], default='zero')
simulation_data.add_argument("--dbc", type=str, choices=["sin","window_sin"], default="window_sin")
simulation_data.add_argument("--sin_frequency", type=float, default=0.0125)
simulation_data.add_argument(
    "--window_sin_params",
    type=float,
    nargs=3,
    default=[1.0, 3.0, 0.5],
    help="Parameter for windowed sin boundary condition: [y1, y2, s]. Generates C^2 Function which is 1 in [y1, y2] and 0 outside of (y1-s,y2+s)."
)
simulation_data.add_argument("--rhs", type=str, choices=["zero","mms"], default="zero")
simulation_data.add_argument("--kappa_1", type=float, default=1.5, help="value of kappa in cells with meshtag 1 (outer material)")
simulation_data.add_argument(
    "--kappa_2",
    type=float,
    default=1.0,
    help="value of kappa in cells with meshtag 2 (inner material)",
)
# Linear Solvers
linear_solver = parser.add_argument_group("linear solver")
linear_solver.add_argument(
    "--solvingType",  type=str, choices=["direct", "iterative"], default="iterative"
)
linear_solver.add_argument(
    "--direct_method", type=str, default="cholesky", help="choose direct petsc solver"
)
linear_solver.add_argument(
    "--iterative_method", type=str, default="cg", help="choose underlying iterative petsc solver"
)
linear_solver.add_argument(
    "--preconditioner", type=str, default="icc", help="choose preconditioner"
)
linear_solver.add_argument(
    "--max_iterations", type=int, default=1000, help="maximum number of iterations"
)
linear_solver.add_argument(
    "--tol", type=float, default=1e-12, help="tolerance for linear solver"
)
# output options
output = parser.add_argument_group("output")
output.add_argument("--output_mode", type=str, choices=["last", "equidistant","all"], default="last")
output.add_argument("--output_equidistant_N", type=int, default=100)
output.add_argument("--solution_dir", type= str, default='solutions')
output.add_argument("--solution_name", type= str, default='solDS')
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
comm_self = MPI.COMM_SELF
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
    logger.info(f"Started Domain Splittig method with {args}")
    for key in vars(args):
        logger.info(f"# {key} : {vars(args)[f'{key}']}")
    logger.info(f"now = {now}")
    logger.info(f"== Starting parallel run with {N_subdomains} processes")

###
#  Read in domains
###
mesh_dir = Path(args.mesh_dir)
hdf5_source_global = mesh_dir.joinpath((args.hdf5_source + '.hdf5'))
hdf5_source_local = mesh_dir.joinpath(
    (args.hdf5_source + f"_{subdomain_rank}^delta.hdf5")
)
logger.info("Load and initialize SubDomains")
Omega_i_delta = SubDomain(
    str(hdf5_source_local), comm, comm_self
)
degree = Omega_i_delta.V.element.basix_element.degree
# material on \Omega_i^{\delta}
boundary_tags = Omega_i_delta.boundary_tags
material_tags = Omega_i_delta.material_tags
kappa_outer = dfx.fem.Expression(dfx.fem.Constant(Omega_i_delta.V.mesh, PETSc.ScalarType(1.5)), Omega_i_delta.V.element.interpolation_points())
kappa_inner = dfx.fem.Expression(dfx.fem.Constant(Omega_i_delta.V.mesh, PETSc.ScalarType(1.0)), Omega_i_delta.V.element.interpolation_points())
kappa = dfx.fem.Function(Omega_i_delta.V)
kappa.interpolate(kappa_outer,cells0=material_tags.find(1)) # outer material
kappa.interpolate(kappa_inner,cells0=material_tags.find(2)) # inner material
# material on \Omega_{\Gamma,i}^{\delta}
prediction_boundary_tags = Omega_i_delta.prediction_boundary_tags
prediction_material_tags = Omega_i_delta.prediction_material_tags
kappa_outer_pred = dfx.fem.Expression(
    dfx.fem.Constant(Omega_i_delta.pred_V.mesh, PETSc.ScalarType(args.kappa_1)),
    Omega_i_delta.pred_V.element.interpolation_points(),
)
kappa_inner_pred = dfx.fem.Expression(
    dfx.fem.Constant(Omega_i_delta.pred_V.mesh, PETSc.ScalarType(args.kappa_2)),
    Omega_i_delta.pred_V.element.interpolation_points(),
)
kappa_pred = dfx.fem.Function(Omega_i_delta.pred_V)
kappa_pred.interpolate(kappa_outer, cells0=prediction_material_tags.find(1))  # outer material
kappa_pred.interpolate(kappa_inner, cells0=prediction_material_tags.find(2))  # inner material
comm.Barrier()
logger.info(f"SubDomain {subdomain_rank} ready")
hmin_loc = get_h(Omega_i_delta.mesh, mode="min")
hmin = comm.allreduce(hmin_loc, op=MPI.MIN)
if subdomain_rank == 0:
    logger.info(f"Minimum h in all meshes: {hmin}")

tauCfl_heuristic = Omega_i_delta.ell * 2 * hmin / (max(args.kappa_1, args.kappa_2) * degree)
if args.tau > tauCfl_heuristic:
    logger.warning("Make sure, that the CFL is satisfied. Heuristical it is not.")

# output options
solution_dir = Path(args.solution_dir)

identifier_parameters = {
    "TI": "DS",
    "N_SD": int(N_subdomains),
    "h": float(Omega_i_delta.h_gmsh),
    "degree": int(Omega_i_delta.degree),
    "ell": int(Omega_i_delta.ell),
    "p_ell": int(Omega_i_delta.prediction_ell),
    "tau": float(args.tau),
    "T": float(args.T),
    "solve_type": solvingType
}

local_output_folder = solution_dir.joinpath(repr(identifier_parameters))
local_output_folder.mkdir(exist_ok=True, parents=True)
local_output_filename = local_output_folder.joinpath(f"{args.solution_name}_{subdomain_rank}.bp")
output_equidistant_N = args.output_equidistant_N
if args.output_mode == "all":
    adios4dolfinx.write_mesh(local_output_filename, Omega_i_delta.V.mesh)
    def output(n, tn, un, vn):
        adios4dolfinx.write_function(local_output_filename, un, time=tn, name="u")
        adios4dolfinx.write_function(local_output_filename, vn, time=tn, name="v")
elif args.output_mode == "equidistant":
    adios4dolfinx.write_mesh(local_output_filename, Omega_i_delta.V.mesh)
    def output(n, tn, un, vn):
        if n%output_equidistant_N == 0:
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
if args.ic == 'zero':
    initial_value = lambda x: 0 * x[0]
    initial_velocity = lambda x: 0 * x[0]
omega = args.sin_frequency
y_window_1, y_window_2, s_window = args.window_sin_params
if args.dbc == 'sin':
    def bnd_func(t_eval):
        return lambda x: ufl.sin((1.0 / omega) * t_eval) + 0 * x[0]
elif args.dbc == 'window_sin':
    def bnd_func(t_eval):
        return lambda x: ufl.sin((1.0 / omega) * t_eval)*cutoff_C2(x[1],y_window_1,y_window_2,s_window) + 0 * x[0]
if args.rhs == 'zero':
    u_exakt = None
    def f(t_eval):
        return lambda x: 0.0*x[0]
elif args.rhs == 'mms':
    def u_exakt(t_eval):
        return lambda x: ufl.sin((1.0 / omega) * t_eval) * cutoff_C2(
            x[1], y_window_1, y_window_2, s_window
        )*ufl.cos(ufl.pi/2*x[0])**2 + ufl.sin(ufl.pi/6*x[0])*ufl.cos(ufl.pi/4*x[1])
    def f(t_eval):
        ex_sol = u_exakt(t_eval)
        return lambda x: - (1.0 / omega)**2 * ufl.sin((1.0 / omega) * t_eval) * cutoff_C2(
            x[1], y_window_1, y_window_2, s_window
        ) * ufl.cos(ufl.pi / 2 * x[0]) ** 2  - ufl.div(kappa*ufl.grad(ex_sol(x)))
    # problem is kappa, it cant get a div
    raise NotImplementedError("Not yet.")
###
#  define Functions and Variables
###
x = ufl.SpatialCoordinate(Omega_i_delta.V.mesh)
x_pred = ufl.SpatialCoordinate(Omega_i_delta.pred_V.mesh)
# tn
tn = dfx.fem.Constant(Omega_i_delta.V.mesh, t0)
tn_plus = dfx.fem.Constant(Omega_i_delta.V.mesh, t0+tau)
tn_pred = dfx.fem.Constant(Omega_i_delta.pred_V.mesh, t0)
tn_plus_pred = dfx.fem.Constant(Omega_i_delta.pred_V.mesh, t0+tau)
# ic
u0 = initial_value(x)
v0 = initial_velocity(x)
u0_pred = initial_value(x_pred)
v0_pred = initial_velocity(x_pred)

# rhs
fn = f(tn)(x)
fn_plus = f(tn_plus)(x)
fn_pred = f(tn_pred)(x_pred)
fn_plus_pred = f(tn_plus_pred)(x_pred)
# dirichlet bc func
gn = bnd_func(tn)(x)
gn_plus = bnd_func(tn_plus)(x)
gn_pred = bnd_func(tn_pred)(x_pred)
gn_plus_pred = bnd_func(tn_plus_pred)(x_pred)
# tau const
tau_ufl = dfx.fem.Constant(Omega_i_delta.V.mesh, tau)
tau_pred_ufl = dfx.fem.Constant(Omega_i_delta.pred_V.mesh, tau)
# solution vectors
un_plus_pred = dfx.fem.Function(Omega_i_delta.pred_V)
un_pred_proj = dfx.fem.Function(Omega_i_delta.V)
un_plus_pred_proj = dfx.fem.Function(Omega_i_delta.V)
un_plus = dfx.fem.Function(Omega_i_delta.V)
vn_plus = dfx.fem.Function(Omega_i_delta.V)
# startup by L2 Projection
if args.ic == 'zero':
    un = dfx.fem.Function(Omega_i_delta.V)
    vn = dfx.fem.Function(Omega_i_delta.V)
    un_pred = dfx.fem.Function(Omega_i_delta.pred_V)
    vn_pred = dfx.fem.Function(Omega_i_delta.pred_V)
else: 
    un = L2_project(Omega_i_delta.V,u0)
    vn = L2_project(Omega_i_delta.V,v0)
    un_pred = L2_project(Omega_i_delta.pred_V,u0_pred)
    vn_pred = L2_project(Omega_i_delta.pred_V,v0_pred)
    un_pred_proj = Omega_i_delta.restrict_from_pred_to_ov_SD(un_pred)

# boundary measure
Omega_i_delta.V.mesh.topology.create_connectivity(Omega_i_delta.V.mesh.topology.dim - 1, Omega_i_delta.V.mesh.topology.dim)
boundary_ds = ufl.Measure(
    "ds", domain=Omega_i_delta.V.mesh, subdomain_data=boundary_tags
)
boundary_pred_ds = ufl.Measure(
    "ds", domain=Omega_i_delta.pred_V.mesh, subdomain_data=prediction_boundary_tags
)
eta = degree * (degree + 2) * 4.0

###
#  Prepare Leapfrog prediction
###
if subdomain_rank == 0:
    logger.info("preparing mass solver and rhs for leapfrog")
u_pred = ufl.TrialFunction(Omega_i_delta.pred_V)
phi_pred = ufl.TestFunction(Omega_i_delta.pred_V)
mass_form_pred = dfx.fem.form(mass_form(Omega_i_delta.pred_V, u_pred), jit_options=JIT_OPTIONS)
A_pred, solver_predM = LinearSolver(mass_form_pred, Omega_i_delta.pred_V)
hK_pred = ufl.CellDiameter(Omega_i_delta.pred_V.mesh)
nF_pred = ufl.FacetNormal(Omega_i_delta.pred_V.mesh)
aF_b_pred = kappa_pred / hK_pred
rhs_form_pred = dfx.fem.form(
    mass_form(Omega_i_delta.pred_V, un_pred)
    + tau_pred_ufl * mass_form(Omega_i_delta.pred_V, vn_pred)
    - tau_pred_ufl**2 / 2 * stiffness_form(Omega_i_delta.pred_V, un_pred, kappa_pred, prediction_boundary_tags)
    + tau_pred_ufl**2 / 2 * mass_form(Omega_i_delta.pred_V, fn_pred)
    + tau_pred_ufl**2 / 2
    * (
        -kappa_pred * ufl.dot(ufl.grad(phi_pred), (gn_pred) * nF_pred)
        + (eta * aF_b_pred) * (gn_pred) * phi_pred
    )
    * boundary_pred_ds(101), # only dirichlet
    jit_options=JIT_OPTIONS,
)
b_pred = dfx.fem.petsc.create_vector(rhs_form_pred)
###
#  Prepare local Crank Nicolson solves
###
if subdomain_rank == 0:
    logger.info("preparing system solver and rhs for local Crank-Nicolson solves")
u = ufl.TrialFunction(Omega_i_delta.V)
phi = ufl.TestFunction(Omega_i_delta.V)
theta_ufl = dfx.fem.Constant(Omega_i_delta.mesh, 1/4)
system_form = dfx.fem.form(
    mass_form(Omega_i_delta.V, u)
    + theta_ufl * tau_ufl**2 * stiffness_form(Omega_i_delta.V, u, kappa, boundary_tags),
    jit_options=JIT_OPTIONS,
)
A_sys, solverSystem = LinearSolver(system_form, Omega_i_delta.V)
hK = ufl.CellDiameter(Omega_i_delta.V.mesh)
nF = ufl.FacetNormal(Omega_i_delta.V.mesh)
aF_b = kappa / hK
rhs_form = dfx.fem.form(
    mass_form(Omega_i_delta.V, vn)
    + tau**2
    / 2
    * (mass_form(Omega_i_delta.V, fn) + mass_form(Omega_i_delta.V, fn_plus))
    - tau_ufl**2 / 4 * stiffness_form(Omega_i_delta.V, vn, kappa, boundary_tags)
    - tau_ufl * stiffness_form(Omega_i_delta.V, un, kappa, boundary_tags)
    + tau_ufl/ 2* (
        -kappa * ufl.dot(ufl.grad(phi), (gn_plus + gn) * nF)
        + (eta * aF_b) * (gn_plus + gn) * phi
    )
    * boundary_ds(101)
    + tau_ufl/ 2* (
        -kappa * ufl.dot(ufl.grad(phi), (un_plus_pred_proj + un_pred_proj) * nF)
        + (eta * aF_b) * (un_plus_pred_proj + un_pred_proj) * phi
    )
    * boundary_ds(102),
    jit_options=JIT_OPTIONS,
)
b = dfx.fem.petsc.create_vector(rhs_form)
comm.Barrier()
###
#  prepare KSP objects
###
if subdomain_rank == 0:
    logger.info("Initialization done")
    t_begin = time()
    logger.info("Calling setUp on KSP solver objects:")
solver_predM.setUp()
if subdomain_rank == 0:
    t_pred_setUp = time()
    logger.info(f"Prediction solver setup time: {t_pred_setUp-t_begin}")
solverSystem.setUp()
if subdomain_rank == 0:
    t_system_setUp = time()
    logger.info(f"System solver setup time: {t_system_setUp-t_pred_setUp}")
    logger.info("Starting time loop")
    t_time_loop_0 = time()
###
#  Time Loop
###
if subdomain_rank == 1:
    pbar = tqdm.tqdm(total=N_t)
n_info = int(round(N_t / 10))
for n in range(N_t):
    tn_float = n*tau
    tn.value = tn_float
    tn_plus.value = tn_float + tau

    # step 1: prediction by leapfrog on Omega_i_delta.pred_V
    with b_pred.localForm() as loc_b_pred:
        loc_b_pred.set(0)
    dfx.fem.petsc.assemble_vector(b_pred, rhs_form_pred)
    solver_predM.solve(b_pred, un_plus_pred.x.petsc_vec)
    # rhs does not compile directly with function on pred_V
    un_plus_pred_proj = Omega_i_delta.restrict_from_pred_to_ov_SD(un_plus_pred)
    # alternative L2 projection, but this is more expensive
    # L2_project_func(Omega_i_delta.V, Omega_i_delta.pred_V, un_plus_pred)

    # step 2: local calculation by Crank Nicolson on Omega_i_delta.V
    with b.localForm() as loc_b:
        loc_b.set(0)
    dfx.fem.petsc.assemble_vector(b, rhs_form)
    solverSystem.solve(b, vn_plus.x.petsc_vec)
    un_plus.x.array[:] = un.x.array[:] + tau/2*(vn.x.array[:] + vn_plus.x.array[:])

    # step 3: update the overlapping regions by communicate_and_sync
    un_p_sync, un_p_sync_pred = Omega_i_delta.communicate_and_sync(un_plus)
    vn_p_sync, vn_p_sync_pred = Omega_i_delta.communicate_and_sync(vn_plus)

    # optional output
    if subdomain_rank == 1 and (n + 1) % n_info == 0:
        pbar.update(n_info)
    output(n, tn_float, un, vn)

    # update
    un.x.array[:] = un_p_sync.x.array
    un_pred.x.array[:] = un_p_sync_pred.x.array
    vn.x.array[:] = vn_p_sync.x.array
    vn_pred.x.array[:] = vn_p_sync_pred.x.array
    un_pred_proj.x.array[:] = un_plus_pred_proj.x.array

comm.Barrier()
if subdomain_rank == 1:
    pbar.close()
if subdomain_rank == 0:
    t_time_loop_End = time()
    t_timeloop = t_time_loop_End - t_time_loop_0
    logger.info(f"Time loop finished after time: {t_timeloop}")
logger.info(f"Max DoF value un: {np.max(un.x.array)}")

# output final solution
if args.output_mode == 'last':
    adios4dolfinx.write_mesh(local_output_filename, Omega_i_delta.V.mesh)
adios4dolfinx.write_function(local_output_filename, un, time=T, name="u")
adios4dolfinx.write_function(local_output_filename, vn, time=T, name="v")
#
if subdomain_rank == 0:
    simulation_summary(t_timeloop,Omega_i_delta.num_global_dofs,N_t,N_subdomains, 2)
###
#  copy log files
###
if subdomain_rank == 0:
    shutil.copy(log_file, local_output_folder)
    submeshing_log_file = Path("log/submeshing.log")
    shutil.copy(submeshing_log_file, local_output_folder)

###
#  directly plot global solution (if desired)
###
logger.info("Performing global reconstruction")
Omega = None
if subdomain_rank == 0:
    Omega = Domain("meshes/Omega.hdf5", comm_self)
comm.Barrier()

# global reconstruction on rank 0
global_un = Omega_i_delta.reconstruct_global_approximation_on_root(comm, Omega, un)
global_vn = Omega_i_delta.reconstruct_global_approximation_on_root(comm, Omega, vn)
global_output_filename = local_output_folder.joinpath(f'{args.solution_name}.bp')
comm.Barrier()
if subdomain_rank == 0:
    adios4dolfinx.write_mesh(global_output_filename, Omega.V.mesh)
    adios4dolfinx.write_function(global_output_filename, global_un, time=T, name="u")
    adios4dolfinx.write_function(global_output_filename, global_vn, time=T, name="v")
comm.Barrier()
if subdomain_rank == 0:
    logger.info("Wrote global reconstruction to file")

# from Plotting import plot_sol_pyvista, plot_sol_with_object
# if subdomain_rank == 0:
#     filename = Path(f'plot/DomainSplittingFirstSol.png')
#     # plot_sol_pyvista(Omega.V, global_un, filename, clim=(-1,1), cmap='seismic')
#     plot_sol_with_object(Omega.V, global_un, Omega.object, filename)

# logging.shutdown()
comm.Barrier()
# MPI.Finalize()
