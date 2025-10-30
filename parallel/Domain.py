from mpi4py import MPI
import dolfinx as dfx
import numpy as np
from pathlib import Path
from time import time 
import pandas as pd
import h5py
import logging
from typing import Any, Tuple, Optional, Callable, Dict
from CommunicationPlan import unflatten_schedule
from Meshing import read_mesh_with_meshtags
import logging

logger = logging.getLogger(__name__)

class Domain:
    def __init__(self, hdf5_filename: Path, communicator: MPI.Intracomm) -> None:
        self.communicator = communicator
        self.rank = self.communicator.Get_rank()
        self.read_information(hdf5_filename)
        self.V: dfx.fem.function.FunctionSpace = dfx.fem.functionspace(
            self.mesh, (self.fem_type, self.degree)
        )
        logger.debug(f"== restored FunctionSpace '\n'  {self.V}")
        self.dim: int = self.mesh.ufl_domain().geometric_dimension()
        # variables
        self.nDoFs: int
        self.fem_type: str
        self.degree: int
        self.mesh: dfx.mesh.Mesh
        self.material_tags: dfx.mesh.MeshTags
        self.boundary_tags: dfx.mesh.MeshTags

    def read_information(self, hdf5_filename: str) -> None:
        with h5py.File(hdf5_filename, "r") as f:
            logger.debug(f"== Reading {hdf5_filename}")
            logger.debug("Found keys: %s" % f.keys())
            logger.debug(f"Meshes contains \n %s" % f["Meshes"].attrs.keys())
            self.mesh_file_name: Path = Path(f["Meshes"].attrs["mesh"])
            logger.debug(str(self.mesh_file_name))
            self.fem_type: str = f["Meshes"].attrs["fem-type"]
            self.degree: int = f["Meshes"].attrs["degree"]
            self.h_gmsh: int = f["Meshes"].attrs["h_gmsh"]
            self.mesh, tag_dict = read_mesh_with_meshtags(
                self.mesh_file_name,
                self.communicator,
                mesh_tag_names=["material_tag", "boundary_tag"],
            )
            self.material_tags = tag_dict["material_tag"]
            self.boundary_tags = tag_dict["boundary_tag"]
            try: 
                self.object: Optional[np.array] = f["object"][()]
            except KeyError:
                self.object = None
            self.num_global_dofs: int = f["Meshes"].attrs["num_dofs_global"]
            logger.debug(
                f"degree={self.degree}, type={self.fem_type}, restored mesh: {self.mesh}"
            )


class SubDomain(Domain):
    def __init__(
        self,
        config_filename: str,
        subdomain_communicator: MPI.Intracomm,
        mesh_communicator: MPI.Intracomm,
    ) -> None:
        self.mesh_communicator = mesh_communicator
        super().__init__(config_filename, subdomain_communicator)
        self.communicator.Barrier()
        self.nonov_V: dfx.fem.function.FunctionSpace = dfx.fem.functionspace(
            self.nonov_mesh, (self.fem_type, self.degree)
        )
        logger.debug(f"== restored non-overlapping FunctionSpace '\n'  {self.V}")
        self.pred_V: dfx.fem.function.FunctionSpace = dfx.fem.functionspace(
            self.pred_mesh, (self.fem_type, self.degree)
        )
        logger.debug(f"== restored prediction FunctionSpace '\n'  {self.V}")
        # mesh variables
        self.mesh: dfx.mesh.Mesh
        self.material_tags: dfx.mesh.MeshTags
        self.boundary_tags: dfx.mesh.MeshTags
        self.nonov_mesh: dfx.mesh.Mesh
        self.non_overlapping_material_tags: dfx.mesh.MeshTags
        self.non_overlapping_boundary_tags: dfx.mesh.MeshTags
        self.pred_mesh: dfx.mesh.Mesh
        self.prediction_material_tags: dfx.mesh.MeshTags
        self.prediction_boundary_tags: dfx.mesh.MeshTags

        # prepare communication arrays
        self.translate_communication_arrays()
        self.mapping: np.ndarray = np.argsort(self.ov_l2gmap)
        self.indices_non_ov: np.ndarray = np.searchsorted(
            self.ov_l2gmap[self.mapping], self.nonov_l2gmap
        )
        (
            self.pred_dofs_in_ov,
            self.pred_dofs_in_ov_id_ov,
            self.pred_dofs_in_ov_id_pred,
        ) = np.intersect1d(self.ov_l2gmap, self.pred_l2gmap, assume_unique= True, return_indices=True)

    def read_information(self, hdf5_filename: str) -> None:
        with h5py.File(hdf5_filename, "r") as f:
            logger.debug(f"== Reading {hdf5_filename}")
            logger.debug("Found keys: %s" % f.keys())
            logger.debug(f"Meshes contains \n %s" % f["Meshes"].attrs.keys())
            self.fem_type: str = f["Meshes"].attrs["fem-type"]
            self.degree: int = f["Meshes"].attrs["degree"]
            self.ell: int = f["Meshes"].attrs["ell"]
            self.h_gmsh: int = f["Meshes"].attrs["h_gmsh"]
            self.prediction_ell: int = f["Meshes"].attrs["prediction_ell"]
            nonov_mesh_file_name: Path = Path(f["Meshes"].attrs["non-overlapping"])
            ov_mesh_file_name: Path = Path(f["Meshes"].attrs["overlapping"])
            pred_mesh_file_name: Path = Path(f["Meshes"].attrs["prediction"])
            self.num_global_dofs: int = f["Meshes"].attrs["num_dofs_global"]
            self.num_nonov_dofs: int = f["Meshes"].attrs["num_dofs_nonov"]
            self.num_ov_dofs: int = f["Meshes"].attrs["num_dofs_ov"]
            self.num_pred_dofs: int = f["Meshes"].attrs["num_dofs_pred"]
            # read overlapping mesh
            self.mesh, tag_dict = read_mesh_with_meshtags(
                ov_mesh_file_name,
                self.mesh_communicator,
                mesh_tag_names=["material_tag", "boundary_tag"],
            )
            self.material_tags = tag_dict["material_tag"]
            self.boundary_tags = tag_dict["boundary_tag"]
            # read non overlapping mesh (do we even need this?)
            self.nonov_mesh, tag_dict = read_mesh_with_meshtags(
                nonov_mesh_file_name,
                self.mesh_communicator,
                mesh_tag_names=["material_tag", "boundary_tag"],
            )
            self.non_overlapping_material_tags = tag_dict["material_tag"]
            self.non_overlapping_boundary_tags = tag_dict["boundary_tag"]
            # read prediction mesh
            self.pred_mesh, tag_dict = read_mesh_with_meshtags(
                pred_mesh_file_name,
                self.mesh_communicator,
                mesh_tag_names=["material_tag", "boundary_tag"],
            )
            self.prediction_material_tags = tag_dict["material_tag"]
            self.prediction_boundary_tags = tag_dict["boundary_tag"]

            logger.debug(
                f"degree={self.degree}, type={self.fem_type}, restored mesh: {self.mesh}, DoF's: {self.num_ov_dofs}"
            )
            logger.debug(
                f"degree={self.degree}, type={self.fem_type}, restored mesh: {self.nonov_mesh}, DoF's: {self.num_nonov_dofs}"
            )
            logger.debug(
                f"degree={self.degree}, type={self.fem_type}, restored mesh: {self.pred_mesh}, DoF's: {self.num_pred_dofs}"
            )
            # restore nonov metadata
            self.nonov_entity_map: np.ndarray = f["Meshes"]["non-overlapping"][
                "entity_map"
            ][()]
            self.nonov_l2gmap: np.ndarray = f["Meshes"]["non-overlapping"]["l2gmap"][()]
            # restore ov metadata
            self.ov_entity_map: np.ndarray = f["Meshes"]["overlapping"]["entity_map"][
                ()
            ]
            self.ov_l2gmap: np.ndarray = f["Meshes"]["overlapping"]["l2gmap"][()]
            # restore predicition metadata
            self.pred_entity_map: np.ndarray = f["Meshes"]["prediction"]["entity_map"][
                ()
            ]
            self.pred_l2gmap: np.ndarray = f["Meshes"]["prediction"]["l2gmap"][()]

            logger.debug(
                f"Fetching incoming communication, keys: \n %s"
                % f["IncomingCommunication"].attrs.keys()
            )
            self.communication_incoming = {}
            for key in list(f["IncomingCommunication"].attrs.keys()):
                interior_dofs = f["IncomingCommunication"]["from" + key]["interior"][()]
                prediction_dofs = f["IncomingCommunication"]["from" + key][
                    "prediction"
                ][()]
                self.communication_incoming[int(key)] = [
                    interior_dofs,
                    prediction_dofs
                ]
            logger.debug(
                f"Fetching outgoing communication, keys: \n %s"
                % f["OutgoingCommunication"].attrs.keys()
            )
            self.communication_outgoing = {}
            for key in list(f["OutgoingCommunication"].attrs.keys()):
                interior_dofs = f["OutgoingCommunication"]["to" + key]["interior"][()]
                prediction_dofs = f["OutgoingCommunication"]["to" + key]["prediction"][
                    ()
                ]
                self.communication_outgoing[int(key)] = [
                    interior_dofs,
                    prediction_dofs
                ]
            logger.debug("Fetching communication schedule")
            self.comm_schedule = unflatten_schedule(
                f["OutgoingCommunication"]["schedule"][()]
            )
            logger.debug("Communication schedule:")
            for i, round in enumerate(self.comm_schedule):
                logger.debug(f"{i} # {[(r[0],r[1]) for r in round]}")

    def local_dof_to_global_dof(self, local_dofs: np.ndarray) -> np.ndarray:
        """
        maps local DoF's to global DoF's by using the l2gmap

        Args:
            local_dofs (np.ndarray): local DoF's

        Returns:
            np.ndarray: global DoF's
        """
        return self.ov_l2gmap[local_dofs]

    def global_dof_to_local_ov_dof(self, global_dofs: np.ndarray) -> np.ndarray:
        """
        finds the indices in the ov_l2gmap array where the elements match the values in the global_dofs array.
        It returns a 1D NumPy array containing the resulting indices.

        Args:
            global_dofs (np.ndarray): global DoF's

        Returns:
            np.ndarray: subset of global DoF's translated to local DoF's
        """
        reverse_dofmap_series = pd.Series(
            data=np.arange(self.ov_l2gmap.size), index=self.ov_l2gmap
        )
        return reverse_dofmap_series[global_dofs].values

    def global_dof_to_local_nonov_dof(self, global_dofs: np.ndarray) -> np.ndarray:
        """
        finds the indices in the nonov_l2gmap array where the elements match the values in the global_dofs array.
        It returns a 1D NumPy array containing the resulting indices.

        Args:
            global_dofs (np.ndarray): global DoF's

        Returns:
            np.ndarray: subset of global DoF's translated to local DoF's
        """
        reverse_dofmap_series = pd.Series(
            data=np.arange(self.nonov_l2gmap.size), index=self.nonov_l2gmap
        )
        return reverse_dofmap_series[global_dofs].values

    def global_dof_to_local_pred_dof(self, global_dofs: np.ndarray) -> np.ndarray:
        """
        finds the indices in the pred_l2gmap array where the elements match the values in the global_dofs array.
        It returns a 1D NumPy array containing the resulting indices.

        Args:
            global_dofs (np.ndarray): global DoF's

        Returns:
            np.ndarray: subset of global DoF's translated to local DoF's
        """
        reverse_dofmap_series = pd.Series(
            data=np.arange(self.pred_l2gmap.size), index=self.pred_l2gmap
        )
        return reverse_dofmap_series[global_dofs].values

    def restrict_from_ov_to_non_ov_SD(
        self, func: dfx.fem.function.Function
    ) -> dfx.fem.function.Function:
        """
        enables the transfer of data between subdomains in a domain decomposition context,
        specifically for restricting data from a larger subdomain to a smaller subdomain while preserving
        the correct ordering based on local-to-global index mappings (l2gmap).

                Args:
                    func (dfx.fem.function.Function): Function on Ov Subdomain

                Returns:
                    dfx.fem.function.Function: Function on the Non-Ov Subdomain
        """
        # Perform the restriction
        local_func = dfx.fem.Function(self.nonov_V)
        local_func.x.array[:] = func.x.petsc_vec[:][self.mapping][self.indices_non_ov]
        return local_func

    def restrict_from_pred_to_ov_SD(self, func: dfx.fem.function.Function
    ) -> dfx.fem.function.Function:
        ov_func = dfx.fem.Function(self.V)
        ov_func.x.array[self.pred_dofs_in_ov_id_ov] = func.x.array[self.pred_dofs_in_ov_id_pred]
        return ov_func

    def translate_communication_arrays(self):
        logger.debug("Translating communication arrays to local indexing")

        tt_0 = time()
        for key, value in self.communication_incoming.items():
            self.communication_incoming[key] = [
                self.global_dof_to_local_ov_dof(value[0]),
                self.global_dof_to_local_pred_dof(value[1])
            ]
        for key, value in self.communication_outgoing.items():
            self.communication_outgoing[key] = [
                self.global_dof_to_local_nonov_dof(value[0]),
                self.global_dof_to_local_nonov_dof(value[1])
            ]
        tt_1 = time()

        logger.debug(f"Translation finished after {tt_1-tt_0} seconds")

    def communicate_and_sync(
        self, overlapping_func: dfx.fem.Function
    ) -> Tuple[dfx.fem.Function]:
        updated_pred_func = dfx.fem.Function(self.pred_V)
        updated_ov_func = dfx.fem.Function(self.V)
        updated_ov_func.x.array[:] = overlapping_func.x.array[:]
        status = MPI.Status()
        non_overlapping_func = self.restrict_from_ov_to_non_ov_SD(overlapping_func)
        for i, comm_round in enumerate(self.comm_schedule):
            tag = i
            for rank_tuple in comm_round:
                # first smaller rank sends, bigger rank receives
                # then smaller rank receives, bigger rank sends
                # take func and send all
                if self.rank == max(rank_tuple):
                    partner_rank = min(rank_tuple)
                    # message 1: partner_rank -> self.rank
                    lens_in = [
                        len(m) for m in self.communication_incoming[partner_rank]
                    ]
                    len_message1 = sum(lens_in)
                    recv_buf = np.empty((len_message1), dtype=np.float64)
                    request = self.communicator.Irecv(
                        (recv_buf, len_message1, MPI.DOUBLE), partner_rank, tag
                    )
                    request.Wait(status)
                    # message 2: self.rank -> partner_rank
                    lens_out = [
                        len(m) for m in self.communication_outgoing[partner_rank]
                    ]
                    len_message2 = sum(lens_out)
                    message2 = np.concatenate(
                        (
                            non_overlapping_func.x.array[
                                self.communication_outgoing[partner_rank][0]
                            ],
                            non_overlapping_func.x.array[
                                self.communication_outgoing[partner_rank][1]
                            ]
                        ),
                        dtype=np.float64,
                    )
                    self.communicator.Send(
                        (message2, len_message2, MPI.DOUBLE), partner_rank, tag
                    )
                elif self.rank == min(rank_tuple):
                    partner_rank = max(rank_tuple)
                    # message 1: self.rank -> partner_rank
                    lens_out = [
                        len(m) for m in self.communication_outgoing[partner_rank]
                    ]
                    len_message1 = sum(lens_out)
                    message1 = np.concatenate(
                        (
                            non_overlapping_func.x.array[
                                self.communication_outgoing[partner_rank][0]
                            ],
                            non_overlapping_func.x.array[
                                self.communication_outgoing[partner_rank][1]
                            ],
                        ),
                        dtype=np.float64,
                    )
                    self.communicator.Send(
                        (message1, len_message1, MPI.DOUBLE), partner_rank, tag
                    )
                    # message 2:
                    lens_in = [
                        len(m) for m in self.communication_incoming[partner_rank]
                    ]
                    len_message2 = sum(lens_in)
                    recv_buf = np.empty((len_message2), dtype=np.float64)
                    request = self.communicator.Irecv(
                        (recv_buf, len_message2, MPI.DOUBLE), partner_rank, tag
                    )
                    request.Wait(status)

                else:
                    pass
                if self.rank in rank_tuple:
                    # update interior values
                    updated_ov_func.x.array[
                        self.communication_incoming[partner_rank][0]
                    ] = recv_buf[: lens_in[0]]
                    # update prediction values
                    updated_pred_func.x.array[
                        self.communication_incoming[partner_rank][1]
                    ] = recv_buf[lens_in[0] : lens_in[0] + lens_in[1]]
            self.communicator.Barrier()
        # return updated funcs
        return (updated_ov_func, updated_pred_func)

    def reconstruct_global_approximation_on_root(
        self, comm_world, global_Domain: Domain, ov_subdomain_func: dfx.fem.Function
    ) -> dfx.fem.Function:
        from mpi4py import MPI

        subdomain_rank = comm_world.Get_rank()

        non_ov_func = self.restrict_from_ov_to_non_ov_SD(ov_subdomain_func)

        # local send buffers
        indices = np.asarray(self.nonov_l2gmap, dtype=np.int32)  # send ints
        elements = np.asarray(
            non_ov_func.x.array, dtype=np.float32
        )  # send floats (float32)

        # root gathers sizes
        local_count = len(indices)
        gathered_counts = comm_world.gather(
            local_count, root=0
        )  # list on root, None on non-root

        if subdomain_rank == 0:
            sendcounts = np.array(gathered_counts, dtype=np.int32)
            total = int(sendcounts.sum())
            # displacements: starting index for each rank in the receive buffer
            displs = np.empty_like(sendcounts)
            displs[0] = 0
            if len(sendcounts) > 1:
                displs[1:] = np.cumsum(sendcounts)[:-1]
            # allocate receive buffers
            all_indices = np.empty((total,), dtype=np.int32)
            all_elements = np.empty((total,), dtype=np.float32)
        else:
            sendcounts = None
            displs = None
            all_indices = None
            all_elements = None

        # perform Gatherv for indices (sendbuf first). Non-root passes None for recvbuf.
        comm_world.Gatherv(
            [indices, MPI.INT32_T],
            [all_indices, sendcounts, displs, MPI.INT32_T] if subdomain_rank == 0 else None,
            root=0,
        )

        # perform Gatherv for elements
        comm_world.Gatherv(
            [elements, MPI.FLOAT32_T],
            (
                [all_elements, sendcounts, displs, MPI.FLOAT32_T]
                if subdomain_rank == 0
                else None
            ),
            root=0,
        )

        global_func = None
        if subdomain_rank == 0:
            # split the flat arrays by sendcounts to recover each rank's contribution
            split_by = np.cumsum(sendcounts)[:-1].tolist()  # boundaries
            splitted_indices = np.split(all_indices, split_by)
            splitted_elements = np.split(all_elements, split_by)

            global_func = dfx.fem.Function(global_Domain.V)
            for i, idx_arr in enumerate(splitted_indices):
                global_func.x.array[idx_arr] = splitted_elements[i]

        return global_func


if __name__ == "__main__":
    from Plotting import plot_sol_pyvista

    comm_world = MPI.COMM_WORLD
    subdomain_rank = comm_world.Get_rank()
    N_subdomains = comm_world.Get_size()
    comm_self = MPI.COMM_SELF

    Omega_i_delta = SubDomain(
        f"meshes/Omega_{subdomain_rank}^delta.hdf5", comm_world, comm_self
    )
    ovfunc = dfx.fem.Function(Omega_i_delta.V)
    ovfunc.x.array[:] = subdomain_rank * 1.0

    if subdomain_rank == 0:
        logger.info("Start one communication cycle")
        tcomm_0 = time()
    new_ov_func, new_pred_func = Omega_i_delta.communicate_and_sync(ovfunc)
    if subdomain_rank == 0:
        tcomm_1 = time()
        logger.info(f"One communication cycle took {tcomm_1-tcomm_0} seconds")

    filename = Path(f'plot/comm_cycle_ov_{subdomain_rank}.png')
    plot_sol_pyvista(Omega_i_delta.V, new_ov_func, filename, clim=(0,N_subdomains))

    filename = Path(f"plot/comm_cycle_pred_{subdomain_rank}.png")
    plot_sol_pyvista(Omega_i_delta.pred_V, new_pred_func, filename, clim=(0, N_subdomains))

    Omega = None
    if subdomain_rank == 0:
        Omega = Domain("meshes/Omega.hdf5", comm_self)
    comm_world.Barrier()

    global_func = Omega_i_delta.reconstruct_global_approximation_on_root(comm_world, Omega, ovfunc)
    
    if subdomain_rank == 0: 
        print(global_func.x.array)
        filename = Path(f'plot/globalReconstruction.png')
        plot_sol_pyvista(Omega.V, global_func, filename, clim=(0,N_subdomains))
