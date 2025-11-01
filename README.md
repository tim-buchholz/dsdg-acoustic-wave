# A non-iterative domain decomposition time integrator combined with discontinuous Galerkin space discretizations for acoustic wave equations


This code was used for the numerical experiments in the DD29 proceedings paper

> A non-iterative domain decomposition time integrator combined with discontinuous Galerkin space discretizations for acoustic wave equations
>
> By T. Buchholz, M. Hochbruck

This software is published in accordance with the guidelines for safeguarding good research practice and thus serves to reproduce the experiments in the above-mentioned publication. 


## Description

Within this project we constructed and implemented a non-iterative domain decomposition time-integrator for the linear wave equation in first order formulation on a polygonal bounded domain in 2D. As space discretization we used discontinuous Galerkin. 

The code is written in python3 and uses the software packages

*   [python](https://www.python.org/), Version 3.12.7
*   [FEniCSx](https://fenicsproject.org/), Version 0.9.0
*   [adios4dolfinx](https://github.com/jorgensd/adios4dolfinx), Version 0.9.5
*   [petsc4py](petsc=3.22.2), Version 3.24.0
*   [gmsh](https://gmsh.info/), Version 4.13.1
*   [h5py](https://www.h5py.org/), Version 3.12.1
*   [pyvista](https://pyvista.org/), Version 0.46.3
*   [pandas](https://pandas.pydata.org/), Version 2.3.3


and the usual scientific software stack (numpy, scipy, matplotlib ...). Any reasonable new distribution works. 

For convenience, we provide a reproduction environment via [conda-forge](https://conda-forge.org/). For that, please consider the instructions given below. 

## Miniforge
We recommend the installation of conda via 
*   [miniforge](https://github.com/conda-forge/miniforge)

While an installation via [Anaconda](https://anaconda.org/anaconda/conda) or [Miniconda](https://docs.anaconda.com/miniconda/) works fine in principal, be aware of Anaconda's recently changed licensing.

For the installation we refer to [miniforge](https://github.com/conda-forge/miniforge). E.g., on Unix-like platforms 
the installation of miniforge is usually as simple as running
  - `wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"`
  - `bash Miniforge3-$(uname)-$(uname -m).sh`
and then following the steps in the interactive installation.



## Install commands via Miniforge
- create and activate an environment:
    - `conda create --name dsdg-env python=3.12`
    - `conda activate dsdg-env`
- install the packages from *requirements.txt*:
    - `conda install --file requirements.txt`

### Alternative setup (via conda install)
In rare cases, depending on the underlying distribution, conda might fail to reproduce the environment. In this case it is possible to re-create the environment using 

- `conda create --name dsdg-env python=3.12`
- `conda activate dsdg-env`
- `conda install -c conda-forge fenics-dolfinx=0.9.0 adios2 adios4dolfinx mpich pyvista gmsh python-gmsh`
- `conda install -c conda-forge scipy h5py pandas matplotlib meshio sympy ipyparallel`

conda will try to resolve the dependencies on your underlying distribution.

## Reproduction
In the following we give the commands in order to reproduce the experimental data corresponding to section 5 (Numerical experiments) of the present work.
### Prepare folders
- `mkdir log solutions`
### Generate the reference solution
- `mpirun -np 8 python3 parallel/submeshing.py 0.01 2 1 --mesh_dir reference_mesh`
- `mpirun -np 8 python3 parallel/Leapfrog.py 0.0001 3.0 --mesh_dir reference_mesh`
### Mesh a coarser mesh for simulations with overlap parameter `ELL`
- `mpirun -np 8 python3 parallel/submeshing.py 0.012 ELL 1`
### Run the Crank-Nicolson method for `TAU`
- `mpirun -np 8 python3 parallel/CrankNicolson.py TAU 3.0 --solvingType direct`
### Try an iterative solver for the global Crank-Nicolson (cg+gamg)
- `mpirun -np 8 python3 parallel/CrankNicolson.py 0.0002 3.0 --preconditioner gamg`
### Run the domain splitting method for `TAU` (with cg + icc as solver)
- `mpirun -np 8 python3 parallel/DomainSplitting.py 0.02 3.0`
### Run the domain splitting method for `TAU` (with cholesky solver)
- `mpirun -np 8 python3 parallel/DomainSplitting.py 0.02 3.0 --solvingType direct`

### Parameters
List of `ELL`s used for the domain splitting method: 
- 1
- 4
- 8

Note that you need to run the `submeshing.py` script again if you want to switch between `ELL`s.

List of `TAU`s used for the convergence plots: 
- 0.02
- 0.012658227848101266
- 0.007978723404255319
- 0.005025125628140704
- 0.003171247357293869
- 0.002
- 0.0012620950778291964
- 0.0007963897000265463
- 0.0005024284039524368
- 0.00031699070160608623
- 0.0002

and `TAU = 0.001` for the comparison in Table 1 and Figure 9.

### Postprocessing

Note, that all simulation scripts only produce the approximations and save them with `adios4dolfinx` to the solution folder. After that, you can use the postprocessing files
- `parallel/postprocessing/pp_DSLF.py`
- `parallel/postprocessing/pp_DSCN.py`
- `parallel/postprocessing/pp_CNLF.py`

to load the desired approximations, do different error calculations or invoke plot routines. For that, you can either start the postprocessing scripts with `mpirun` or just plain with `python`. Note, that the number of processes used in the postprocessing does not need to coincide with the number of processes used in the simulation, which is a nice feauture of `adios4dolfinx`.
If you want (a global) plot use 
- `python3 parallel/postprocessing/pp_DSCN.py`

and if you only need the errors you can also use for example 
- `mpirun -np 8 python3 parallel/postprocessing/pp_DSCN.py`

Use the dictionaries at the top of the file to specify which approximations you want to compare/load.


## Acknowledgments
This work was funded by the Deutsche Forschungsgemeinschaft (DFG, German Research
Foundation) — Project-ID 258734477 — CRC 1173.

<!-- ### .pdf to .svg conversion
is possible via inkscape: 
`for d in *.pdf ; do inkscape --without-gui --file=$d --export-plain-svg=${d%.*}.svg ; done` -->


