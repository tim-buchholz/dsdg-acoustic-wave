from mpi4py import MPI
import dolfinx as dfx
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple, Callable, Optional, Iterable, List, Dict, Any
import gmsh
from pathlib import Path
import adios4dolfinx
import logging

logger = logging.getLogger(__name__)

###
#  Global Meshing
###

def define_prism(prism_midpoint: Tuple[float, float],
    prism_side_length: float, prism_angle: float | int = 90) -> np.ndarray:
    cx, cy = prism_midpoint
    r = prism_side_length / np.sqrt(3)
    theta = np.radians(prism_angle)
    p1_x = cx + r * np.cos(theta)
    p1_y = cy + r * np.sin(theta)
    p2_x = cx + r * np.cos(theta + 2 * np.pi / 3)
    p2_y = cy + r * np.sin(theta + 2 * np.pi / 3)
    p3_x = cx + r * np.cos(theta + 4 * np.pi / 3)
    p3_y = cy + r * np.sin(theta + 4 * np.pi / 3)

    object_coordinates = np.array(
        [[p1_x, p1_y, 0.0], [p2_x, p2_y, 0.0], [p3_x, p3_y, 0.0]]
    )
    return object_coordinates

def build_prism_mesh(
    comm: MPI.Intracomm,
    width: float,
    height: float,
    prism_midpoint: Tuple[float, float],
    prism_side_length: float,
    h: float,
    partitioner: Optional[
        Callable[
            [MPI.Intracomm, int, int, dfx.cpp.graph.AdjacencyList_int32],
            dfx.cpp.graph.AdjacencyList_int32,
        ]
    ] = None,
    prism_angle: float | int = 90,
    mesh_refinement_factor: float = 2,
    save_mesh: bool = False,
) -> Tuple[dfx.mesh.Mesh, dfx.mesh.MeshTags, dfx.mesh.MeshTags, np.ndarray]:
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    model = gmsh.model()
    model.add("rectangle_with_prism")

    # Outer rectangle
    a1 = model.geo.addPoint(0.0, 0.0, 0.0, h)
    a2 = model.geo.addPoint(width, 0.0, 0.0, h)
    a3 = model.geo.addPoint(width, height, 0.0, h)
    a4 = model.geo.addPoint(0.0, height, 0.0, h)
    l1 = model.geo.addLine(a1, a2)
    l2 = model.geo.addLine(a2, a3)
    l3 = model.geo.addLine(a3, a4)
    l4 = model.geo.addLine(a4, a1)
    cl_outer = model.geo.addCurveLoop([l1, l2, l3, l4])

    # Inner prism (square) with refined mesh

    object_coordinates = define_prism(prism_midpoint, prism_side_length, prism_angle)

    p1 = model.geo.addPoint(object_coordinates[0,0], object_coordinates[0,1], 0.0, h / mesh_refinement_factor)
    
    p2 = model.geo.addPoint(object_coordinates[1,0], object_coordinates[1,1], 0.0, h / mesh_refinement_factor)
    
    p3 = model.geo.addPoint(object_coordinates[2,0], object_coordinates[2,1], 0.0, h / mesh_refinement_factor)

    l5 = model.geo.addLine(p1, p2)
    l6 = model.geo.addLine(p2, p3)
    l7 = model.geo.addLine(p3, p1)
    cl_inner = model.geo.addCurveLoop([l5, l6, l7])

    # Surface with hole (subtraction)
    surface = model.geo.addPlaneSurface([cl_outer, cl_inner])
    inner_surface = model.geo.addPlaneSurface([cl_inner])  # separate inner region

    # Synchronize
    model.geo.synchronize()

    # Define physical regions (tags for materials and boundaries)
    model.addPhysicalGroup(2, [surface], tag=1)  # Outer material
    model.addPhysicalGroup(2, [inner_surface], tag=2)  # Inner material (refined)

    model.addPhysicalGroup(1, [l1, l2, l3], tag=100)  # Neumann boundaries
    model.addPhysicalGroup(1, [l4], tag=101)  # Dirichlet boundary

    # Generate mesh
    model.mesh.generate(2)

    # Convert to dolfinx mesh
    mesh, cell_tags, face_tags = dfx.io.gmshio.model_to_mesh(
        model, comm, 0, gdim=2, partitioner=partitioner
    )

    if save_mesh:
        mesh_folder = Path("meshes")
        mesh_folder.mkdir(exist_ok=True, parents=True)
        filename = f"meshes/prism_h={h}.msh"
        gmsh.write(filename)

    gmsh.finalize()

    return mesh, cell_tags, face_tags, object_coordinates


def write_global_mesh(comm: MPI.Intracomm, args: Any, mesh_dir: Path) -> Tuple[np.ndarray, Path, int]:  # args: Namespace object
    subdomain_rank = comm.Get_rank()
    if args.partitioner == "scotch":
        partitioner = dfx.mesh.create_cell_partitioner(dfx.graph.partitioner_scotch())
    elif args.partitioner == "kahip":
        partitioner = dfx.mesh.create_cell_partitioner(dfx.graph.partitioner_kahip())
    elif args.partitioner == "parmetis":
        partitioner = dfx.mesh.create_cell_partitioner(dfx.graph.partitioner_parmetis())
    global_mesh, material_tags, boundary_tags, object_coordinates = build_prism_mesh(
        comm=comm,
        width=args.width,
        height=args.height,
        prism_midpoint=args.prism_midpoint,
        prism_side_length=args.prism_sidelength,
        h=args.h,
        partitioner=partitioner,
        prism_angle=args.prism_angle,
        mesh_refinement_factor=args.prism_mesh_refinement,
    )
    V = dfx.fem.functionspace(global_mesh, ("DG", args.polynomial_degree))
    n_total_dofs = V.dofmap.index_map.size_global * V.dofmap.index_map_bs

    if subdomain_rank == 0:
        logger.info(f"Total number of DoFs per component {n_total_dofs}")

    dim = global_mesh.topology.dim
    fdim = dim - 1
    # subdomain tags
    global_mesh.topology.create_entities(dim)
    global_mesh.topology.create_entities(fdim)
    e_map = global_mesh.topology.index_map(dim)
    entities_local = np.arange(e_map.size_local, dtype=np.int32)
    global_mesh.topology.create_connectivity(dim, global_mesh.topology.dim)
    values = np.full_like(np.arange(e_map.size_local, dtype=np.int32), subdomain_rank)
    subdomain_tags = dfx.mesh.meshtags(global_mesh, dim, entities_local, values)
    comm.Barrier()
    filename = Path(mesh_dir.joinpath("Omega.bp"))
    write_mesh_with_meshtags(
        filename,
        global_mesh,
        [material_tags, subdomain_tags, boundary_tags],
        ["material_tag", "subdomain_tag", "boundary_tag"],
    )

    return object_coordinates, filename, n_total_dofs

###
#   Meshtag Transfer
###

def transfer_meshtags_to_submesh(
    mesh: dfx.mesh.Mesh,
    entity_tag: dfx.mesh.MeshTags,
    submesh: dfx.mesh.Mesh,
    sub_vertex_to_parent: np.ndarray,
    sub_cell_to_parent: np.ndarray,
):
    """
    Transfer a meshtag from a parent mesh to a sub-mesh. #
    # from: gist.github.com/jorgensd/8a5c32f491195e838f5863ca88b27bce#file-problem-py-L124
    """

    tdim = mesh.topology.dim
    cell_imap = mesh.topology.index_map(tdim)
    num_cells = cell_imap.size_local + cell_imap.num_ghosts
    mesh_to_submesh = np.full(num_cells, -1)
    mesh_to_submesh[sub_cell_to_parent] = np.arange(
        len(sub_cell_to_parent), dtype=np.int32
    )
    sub_vertex_to_parent = np.asarray(sub_vertex_to_parent)

    submesh.topology.create_connectivity(entity_tag.dim, 0)

    num_child_entities = (
        submesh.topology.index_map(entity_tag.dim).size_local
        + submesh.topology.index_map(entity_tag.dim).num_ghosts
    )
    submesh.topology.create_connectivity(submesh.topology.dim, entity_tag.dim)

    c_c_to_e = submesh.topology.connectivity(submesh.topology.dim, entity_tag.dim)
    c_e_to_v = submesh.topology.connectivity(entity_tag.dim, 0)

    child_markers = np.full(num_child_entities, 0, dtype=np.int32)

    mesh.topology.create_connectivity(entity_tag.dim, 0)
    mesh.topology.create_connectivity(entity_tag.dim, mesh.topology.dim)
    p_f_to_v = mesh.topology.connectivity(entity_tag.dim, 0)
    p_f_to_c = mesh.topology.connectivity(entity_tag.dim, mesh.topology.dim)
    sub_to_parent_entity_map = np.full(num_child_entities, -1, dtype=np.int32)
    for facet, value in zip(entity_tag.indices, entity_tag.values):
        facet_found = False
        for cell in p_f_to_c.links(facet):
            if facet_found:
                break
            if (child_cell := mesh_to_submesh[cell]) != -1:
                for child_facet in c_c_to_e.links(child_cell):
                    child_vertices = c_e_to_v.links(child_facet)
                    child_vertices_as_parent = sub_vertex_to_parent[child_vertices]
                    is_facet = np.isin(
                        child_vertices_as_parent, p_f_to_v.links(facet)
                    ).all()
                    if is_facet:
                        child_markers[child_facet] = value
                        facet_found = True
                        sub_to_parent_entity_map[child_facet] = facet
    tags = dfx.mesh.meshtags(
        submesh,
        entity_tag.dim,
        np.arange(num_child_entities, dtype=np.int32),
        child_markers,
    )
    tags.name = entity_tag.name
    return tags, sub_to_parent_entity_map


def get_material_marker_for_submesh(
    global_mesh: dfx.mesh.Mesh,
    global_material_tag: dfx.mesh.MeshTags,
    material_tag_values: Iterable[int],
    submesh: dfx.mesh.Mesh,
    entity_map: np.ndarray,
) -> dfx.mesh.MeshTags:
    dim = global_mesh.topology.dim
    num_cells_submesh = submesh.topology.index_map(dim).size_local
    material_marker = np.zeros(num_cells_submesh, dtype=np.int32)
    for value in material_tag_values:
        material_i = global_material_tag.find(value)
        _, _, material_i_local = np.intersect1d(
            material_i, entity_map, assume_unique=True, return_indices=True
        )
        material_marker[material_i_local] = value
    submesh_material_cell_tags = dfx.mesh.meshtags(
        submesh, dim, np.arange(num_cells_submesh, dtype=np.int32), material_marker
    )
    return submesh_material_cell_tags


def get_boundary_marker_for_submesh(
    global_mesh: dfx.mesh.Mesh,
    global_boundary_tag: dfx.mesh.MeshTags,
    boundary_tag_values: Iterable[int],
    submesh: dfx.mesh.Mesh,
    enitity_map: np.ndarray,
    vertex_map: np.ndarray,
):
    transfered_global_tag, face_map = transfer_meshtags_to_submesh(global_mesh, global_boundary_tag, submesh, vertex_map, enitity_map)
    fdim = global_mesh.topology.dim -1
    num_faces_submesh = submesh.topology.index_map(fdim).size_local
    new_boundary_marker = np.zeros(num_faces_submesh, dtype=np.int32)
    new_tag_value = max(boundary_tag_values) + 1

    all_boundary_faces = dfx.mesh.exterior_facet_indices(submesh.topology)
    new_boundary_marker[all_boundary_faces] = new_tag_value
    for value in boundary_tag_values:
        boundary_i = transfered_global_tag.find(value)
        new_boundary_marker[boundary_i] = value
    submesh_boundary_tags = dfx.mesh.meshtags(submesh, fdim, np.arange(num_faces_submesh, dtype=np.int32), new_boundary_marker)
    return submesh_boundary_tags


###
#  DoF mappings between subspaces
###
def generate_dofmap(
    V_global: dfx.fem.function.FunctionSpace,
    V_subdomain: dfx.fem.function.FunctionSpace,
    cell_map: np.ndarray
) -> np.ndarray:
    local_func = dfx.fem.Function(V_subdomain)
    local_to_global_dofmap = np.zeros_like(local_func.x.array[:]).astype(np.int32)
    for local_cell_index, global_cell_index in enumerate(cell_map):
        local_dofs = V_subdomain.dofmap.list[local_cell_index]
        global_dofs = V_global.dofmap.list[global_cell_index]
        local_to_global_dofmap[local_dofs] = global_dofs

    return local_to_global_dofmap.astype(np.int32)


###
#  Cell extensions
###
def extend_cells_by_layers(
    global_mesh: dfx.mesh.Mesh,
    reference_cells: np.ndarray,
    num_layers: int,
):
    dim = global_mesh.topology.dim
    vdim = 0
    global_mesh.topology.create_entities(vdim)
    vertex_map = global_mesh.topology.index_map(vdim)
    num_vertices = vertex_map.size_local + vertex_map.num_ghosts
    vertices = np.arange(num_vertices, dtype=np.int32)
    vertex_marker_values = np.zeros_like(vertices, dtype=np.int32)

    ## connectivity
    global_mesh.topology.create_connectivity(dim, vdim)
    c_to_v = global_mesh.topology.connectivity(dim, vdim)

    # mark values
    for global_cell in reference_cells:
        vertex_marker_values[c_to_v.links(global_cell)] = 1
    vt = dfx.mesh.meshtags(global_mesh, vdim, vertices, vertex_marker_values)
    c_map = global_mesh.topology.index_map(dim)
    num_cells_global = c_map.size_local + c_map.num_ghosts

    extension = reference_cells.copy()
    other_cells = np.arange(num_cells_global).astype(np.int32)

    # for each layer
    for layer in range(num_layers):
        other_cells = np.setdiff1d(other_cells, extension)
        additional_cells = []
        for cell in other_cells:
            for vertex in c_to_v.links(cell):
                if vt.values[vertex] == 1:
                    additional_cells.append(cell)
                    # break
        for cell in additional_cells:
            vertex_marker_values[c_to_v.links(cell)] = 1
        vt = dfx.mesh.meshtags(global_mesh, vdim, vertices, vertex_marker_values)
        extension = np.concatenate((extension, np.array(additional_cells))).astype(
            np.int32
        )

    return np.unique(extension)

def get_cells_around_interface_vertices(domain: dfx.mesh.Mesh, interface_vertices: np.ndarray):  
    tdim = domain.topology.dim
    vdim = 0
    v_to_c = domain.topology.connectivity(vdim, tdim)
    additional_cells = []
    for vertex in interface_vertices:
        for cell in v_to_c.links(vertex):
            additional_cells.append(cell)
    cells_around_interface = np.unique(np.array(additional_cells).astype(np.int32))
    return cells_around_interface


def get_h(mesh: dfx.mesh.Mesh, mode: str = 'max') -> float:
    tdim = mesh.topology.dim
    c_map = mesh.topology.index_map(tdim)
    num_cells_local = c_map.size_local + c_map.num_ghosts
    cells = np.arange(num_cells_local, dtype=np.int32)
    hs = mesh.h(tdim, cells)
    if mode == 'max':
        return np.max(hs)
    elif mode == 'min':
        return np.min(hs) 
    else: 
        return None


def write_mesh_with_meshtags(
    filename: Path,
    mesh: dfx.mesh.Mesh,
    meshtags: Iterable[dfx.mesh.MeshTags],
    meshtag_names: Iterable[str] = ["material_tag"],
):  
    adios4dolfinx.write_mesh(filename, mesh)
    for i, meshtag in enumerate(meshtags):
        adios4dolfinx.write_meshtags(
            filename, mesh, meshtag, meshtag_name=meshtag_names[i]
        )


def read_mesh_with_meshtags(
    filename: Path,
    comm: MPI.Intracomm,
    mesh_tag_names: Iterable[str] = ["material_tag"],
) -> Tuple[dfx.mesh.Mesh, Dict[str, dfx.mesh.MeshTags]]:
    read_mesh = adios4dolfinx.read_mesh(filename, comm)
    read_meshtags = {}
    for i, name in enumerate(mesh_tag_names):
        read_meshtags[name] = adios4dolfinx.read_meshtags(filename, read_mesh, meshtag_name=name)
    return read_mesh, read_meshtags


def save_and_load_mesh_with_meshtags(
    filename: Path,
    comm: MPI.Intracomm,
    mesh: dfx.mesh.Mesh,
    meshtags: Iterable[dfx.mesh.MeshTags],
    meshtag_names: Iterable[str] = ["material_tag"],
    
) -> Tuple[dfx.mesh.Mesh, Dict[str, dfx.mesh.MeshTags]]:
    write_mesh_with_meshtags(filename, mesh, meshtags, meshtag_names)
    return read_mesh_with_meshtags(filename, comm, meshtag_names)
