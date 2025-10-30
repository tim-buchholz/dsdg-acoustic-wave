from mpi4py import MPI
from petsc4py import PETSc
import sys

sys.path.append(".")
sys.path.append("parallel")

import logging
import shutil
import adios4dolfinx
import dolfinx as dfx
import numpy as np
from pathlib import Path
from datetime import datetime
from Norms import error_norm_ref, norm_H10, norm_WSIP, norm_L2
from Plotting import plot_sol_pyvista, plot_sol_with_object
from Meshing import define_prism

# mpirun -np 6 python3 parallel/submeshing.py 0.01 2 4 --mesh_dir reference_mesh
# mpirun -np 6 python3 parallel/submeshing.py 0.02 2 4
# mpirun -np 6 python3 parallel/DomainSplitting.py 0.005 0.1
# mpirun -np 6 python3 parallel/Leapfrog.py 0.0001 0.1 --mesh_dir reference_mesh --solvingType iterative
import os

# Prevent thread explosion in BLAS / LAPACK / MKL / OpenMP:
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


# prism
prism_midpoint = [2.0, 1.75]
prism_sidelength = 2
prims_angle = 90.0
prism_coordinates = define_prism(prism_midpoint, prism_sidelength, prims_angle)
# CN
solution_dir = Path("solutions")

kappa_inner = 1.0
kappa_outer = 1.5

tau = 0.001
ell = 4

identifier_parameters_CN = {
    "TI": "CN",
    "N_SD": 8,
    "h": 0.012,
    "degree": 2,
    "tau": tau,
    "T": 3.0,
    "solve_type": "direct",
}

# DS

identifier_parameters_ds = {
    "TI": "DS",
    "N_SD": 8,
    "h": 0.012,
    "degree": 2,
    "ell": ell,
    "p_ell": 1,
    "tau": tau,
    "T": 3.0,
    "solve_type": "direct",
}

CN_folder = solution_dir.joinpath(repr(identifier_parameters_CN))
CN_file = CN_folder.joinpath("solCN.bp")
ds_folder = solution_dir.joinpath(repr(identifier_parameters_ds))
ds_file = ds_folder.joinpath("solDS.bp")

comm_world = MPI.COMM_WORLD
rank = comm_world.Get_rank()
comm_size = comm_world.Get_size()
###
# setup Logger
###
_name = sys.argv[0].split("/")[-1].split(".")[-2]
log_file = Path(f"log/{_name}.log")
if rank == 0:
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
logger = logging.getLogger(f"{_name} rank {rank}")
console = logging.StreamHandler()
console.setLevel(logging.INFO)
formatter = logging.Formatter("%(name)-12s: %(levelname)-8s %(message)s")
console.setFormatter(formatter)
logger.addHandler(console)
#

if rank == 0:
    logger.info(
        "===Start postprocessing script to calculate difference of DS approximation and Crank Nicolson==="
    )
    logger.info("==Parameters Crank Nicolson==")
    for key in identifier_parameters_CN.keys():
        logger.info(f"# {key} : {identifier_parameters_CN[f'{key}']}")
    logger.info("==Parameters domain splitting==")
    for key in identifier_parameters_ds.keys():
        logger.info(f"# {key} : {identifier_parameters_ds[f'{key}']}")
    logger.info(f"# kappa_1 : {kappa_outer}")
    logger.info(f"# kappa_2 : {kappa_inner}")
    now = datetime.now()
    logger.info(f"now = {now}")

comm_world.Barrier()

CN_mesh = adios4dolfinx.read_mesh(CN_file, comm_world)
CN_material_tags = adios4dolfinx.read_meshtags(
    CN_file, CN_mesh, meshtag_name="material_tag"
)
CN_V = dfx.fem.functionspace(CN_mesh, ("DG", identifier_parameters_CN["degree"]))
CN_u = dfx.fem.Function(CN_V)
CN_v = dfx.fem.Function(CN_V)
adios4dolfinx.read_function(CN_file, CN_u, time=identifier_parameters_ds["T"], name="u")
adios4dolfinx.read_function(CN_file, CN_v, time=identifier_parameters_ds["T"], name="v")
#
kappa_outer = dfx.fem.Expression(
    dfx.fem.Constant(CN_V.mesh, PETSc.ScalarType(kappa_outer)),
    CN_V.element.interpolation_points(),
)
kappa_inner = dfx.fem.Expression(
    dfx.fem.Constant(CN_V.mesh, PETSc.ScalarType(kappa_inner)),
    CN_V.element.interpolation_points(),
)
kappa = dfx.fem.Function(CN_V)
kappa.interpolate(kappa_outer, cells0=CN_material_tags.find(1))  # outer material
kappa.interpolate(kappa_inner, cells0=CN_material_tags.find(2))  # inner material
#
if rank == 0:
    plot_sol_with_object(CN_V, CN_u, prism_coordinates, Path("plot/CN_u.png"))
# plot_sol_pyvista(CN_V, CN_u, Path("plot/CN_u.png"))
logger.info("restored Crank Nicolson solutions")
comm_world.Barrier()

ds_mesh = adios4dolfinx.read_mesh(ds_file, comm_world)
ds_V = dfx.fem.functionspace(ds_mesh, ("DG", identifier_parameters_ds["degree"]))
ds_u = dfx.fem.Function(ds_V)
ds_v = dfx.fem.Function(ds_V)
adios4dolfinx.read_function(ds_file, ds_u, time=identifier_parameters_ds["T"], name="u")
adios4dolfinx.read_function(ds_file, ds_v, time=identifier_parameters_ds["T"], name="v")
if rank == 0:
    plot_sol_with_object(ds_V, ds_u, prism_coordinates, Path("plot/ds_u.png"))
# plot_sol_pyvista(ds_V, ds_u, Path("plot/ds_u.png"))
logger.info("restored domain splitting solutions")
comm_world.Barrier()

norm_CN_u_H10 = norm_H10(CN_V, CN_u)
norm_CN_u_WSIP = norm_WSIP(CN_V, CN_u, kappa)
norm_CN_u_L2 = norm_L2(CN_V, CN_u)
norm_CN_v_L2 = norm_L2(CN_V, CN_v)
norm_CN_WSIP_L2 = np.sqrt(norm_CN_u_WSIP**2 + norm_CN_v_L2**2)

if rank == 0:
    logger.info(f"WSIP norm u_CN {identifier_parameters_ds["T"]}: {norm_CN_u_WSIP}")
    logger.info(f"H10 norm u_CN {identifier_parameters_ds["T"]}: {norm_CN_u_H10}")
    logger.info(f"L2 norm u_CN {identifier_parameters_ds["T"]}: {norm_CN_u_L2}")
    logger.info(f"L2 norm v_CN {identifier_parameters_ds["T"]}: {norm_CN_v_L2}")
    logger.info(f"WSIPxL2 norm x_CN {identifier_parameters_ds["T"]}: {norm_CN_WSIP_L2}")

error_WSIP_u = error_norm_ref(ds_u, CN_u, "WSIP", kappa_ref=kappa)
rel_error_u_WSIP = error_WSIP_u / norm_CN_u_WSIP
rel_error_u_H10 = error_norm_ref(ds_u, CN_u, "H10") / norm_CN_u_H10
rel_error_u_L2 = error_norm_ref(ds_u, CN_u, "L2") / norm_CN_u_L2
error_L2_v = error_norm_ref(ds_v, CN_v, "L2")
rel_error_v_L2 = error_L2_v / norm_CN_v_L2
rel_error_WSIP_L2 = np.sqrt(error_WSIP_u**2 + error_L2_v**2)/norm_CN_WSIP_L2

if rank == 0:
    logger.info(
        f"WSIP difference u at time {identifier_parameters_ds["T"]}: {rel_error_u_WSIP}"
    )
    logger.info(
        f"rel H10 difference u at time {identifier_parameters_ds["T"]}: {rel_error_u_H10}"
    )
    logger.info(
        f"rel L2 difference u at time {identifier_parameters_ds["T"]}: {rel_error_u_L2}"
    )
    logger.info(
        f"rel L2 difference v at time {identifier_parameters_ds["T"]}: {rel_error_v_L2}"
    )
    logger.info(
        f"rel WSIP x L2 difference at time {identifier_parameters_ds["T"]}: {rel_error_WSIP_L2}"
    )

comm_world.Barrier()
if rank == 0:
    logger.info("===Postprocessing script finished===")

shutil.copy(log_file, ds_folder)

logging.shutdown()
