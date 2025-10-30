# A non-iterative domain decomposition time integrator combined with discontinuous Galerkin space discretizations for acoustic wave equations


This code was used for the numerical experiments in the DD29 proceedings paper

> A non-iterative domain decomposition time integrator combined with discontinuous Galerkin space discretizations for acoustic wave equations
>
> By T. Buchholz, M. Hochbruck

This software is published in accordance with the guidelines for safeguarding good research practice and thus serves to reproduce the experiments in the above-mentioned publication. 


## Description

Within this project we constructed and implemented a non-iterative domain decomposition time-integrator for the linear wave equation in first order formulation on a polygonal bounded domain in 2D. As space discretization we used discontinuous Galerkin. 

The code is written in python3 and uses the software packages

*   [python](https://www.python.org/), Version 3.13.0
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
    - `conda create --name dsdg-env python=3.13.0`
    - `conda activate dsdg-env`
- install the packages from *requirements.txt*:
    - `conda install --file requirements.txt`

### Alternative setup (via conda install)
In rare cases, depending on the underlying distribution, conda might fail to reproduce the environment. In this case it is possible to re-create the environment using 

- `conda create --name dsdg-env python=3.13.0`
- `conda activate dsdg-env`
- `conda install -c conda-forge adios2 fenics-dolfinx adios4dolfinx mpich pyvista gmsh python-gmsh`
- `conda install -c conda-forge scipy h5py pandas matplotlib meshio sympy ipyparallel`

conda will try to resolve the dependencies on your underlying distribution.

## Reproduction
- `mpirun -np 6 python3 parallel/submeshing.py 0.01 2 1 --mesh_dir reference_mesh`
- `mpirun -np 8 python3 parallel/Leapfrog.py 0.0001 3.0 --mesh_dir reference_mesh`

- `mpirun -np 8 python3 parallel/submeshing.py 0.012 2 1`
- `mpirun -np 8 python3 parallel/DomainSplitting.py 0.02 3.0`
- `mpirun -np 8 python3 parallel/CrankNicolson.py 0.02 3.0 --solvingType direct`
- `mpirun -np 8 python3 parallel/CrankNicolson.py 0.0002 3.0 --preconditioner gamg`



h: 
0.012
0.01

ell: 
1
4
8

taus: 
0.02
0.012658227848101266
0.007978723404255319
0.005025125628140704
0.003171247357293869
0.002
0.0012620950778291964
0.0007963897000265463
0.0005024284039524368
0.00031699070160608623
0.0002


## Acknowledgments
This work was funded by the Deutsche Forschungsgemeinschaft (DFG, German Research
Foundation) — Project-ID 258734477 — CRC 1173.

<!-- ### .pdf to .svg conversion
is possible via inkscape: 
`for d in *.pdf ; do inkscape --without-gui --file=$d --export-plain-svg=${d%.*}.svg ; done` -->


