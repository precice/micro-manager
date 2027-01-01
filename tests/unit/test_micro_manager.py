from unittest import TestCase
from unittest.mock import MagicMock

import numpy as np

import micro_manager
from micro_manager.domain_decomposition import create_domain_decomposer
from micro_manager.simulation_container import SimulationContainer


class MicroSimulation:
    def __init__(self, sim_id):
        self.very_important_value = 0

    def initialize(self, macro_data):
        # Regression check: initialize() must receive the macro data dict as a
        # single argument, not have its keys unpacked into positional arguments.
        assert isinstance(macro_data, dict)
        assert set(macro_data.keys()) == {"Macro-Scalar-Data", "Macro-Vector-Data"}

    def solve(self, macro_data, dt):
        assert macro_data["Macro-Scalar-Data"] == 1
        assert macro_data["Macro-Vector-Data"].tolist() == [0, 1, 2]
        return {
            "Micro-Scalar-Data": macro_data["Macro-Scalar-Data"] + 1,
            "Micro-Vector-Data": macro_data["Macro-Vector-Data"] + 1,
        }

    def get_global_id(self):
        pass

    def get_state(self):
        return None

    def set_state(self, state):
        pass


class TestFunctionCalls(TestCase):
    def setUp(self):
        self.fake_read_data_names = ["Macro-Scalar-Data", "Macro-Vector-Data"]
        self.fake_read_data = [
            {"Macro-Scalar-Data": 1, "Macro-Vector-Data": np.array([0, 1, 2])}
        ] * 4
        self.fake_write_data_names = [
            "Micro-Scalar-Data",
            "Micro-Vector-Data",
            "Active-State",
            "Active-Steps",
        ]
        self.fake_write_data = [
            {
                "Micro-Scalar-Data": 1,
                "Micro-Vector-Data": np.array([0, 1, 2]),
                "Active-State": 0,
                "Active-Steps": 0,
            }
        ] * 4
        self.macro_bounds = [0.0, 25.0, 0.0, 25.0, 0.0, 25.0]

    def test_micromanager_constructor(self):
        """
        Test if the constructor of the MicroManager class passes correct values to member variables.
        """
        manager = micro_manager.MicroManagerCoupling("micro-manager-config.json")

        self.assertListEqual(
            manager._coupling.read_data_names, self.fake_read_data_names
        )
        self.assertListEqual(
            self.fake_write_data_names, manager._coupling.write_data_names
        )
        self.assertEqual(manager._micro_n_out, 10)

    def test_initialization(self):
        """
        Test if the initialize function of the MicroManager class initializes member variables to correct values
        """
        manager = micro_manager.MicroManagerCoupling("micro-manager-config.json")
        manager.initialize()

        self.assertEqual(manager._coupling.micro_dt, 0.1)  # from Interface.initialize
        self.assertEqual(manager._sim_container.global_num_sims, 4)
        self.assertListEqual(manager._coupling.registered_vertex_ids, [0, 1, 2, 3])
        self.assertEqual(len(manager._sim_container), 4)
        self.assertEqual(
            manager._sim_container[0].very_important_value, 0
        )  # test inheritance
        self.assertListEqual(
            manager._coupling.read_data_names, self.fake_read_data_names
        )
        self.assertListEqual(
            self.fake_write_data_names, manager._coupling.write_data_names
        )

    def test_read_write_data_from_precice(self):
        """
        Test if the internal functions _read_data_from_precice and _write_data_to_precice work as expected.
        """
        manager = micro_manager.MicroManagerCoupling("micro-manager-config.json")
        container = SimulationContainer(manager._mpi)
        container.initialize(
            4, 4, [0, 1, 2, 3], np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
        )
        manager._sim_container = container
        manager._mesh_vertex_ids = container.local_coords

        manager._coupling.write_data_to_precice(self.fake_write_data)
        read_data = manager._coupling.read_data_from_precice(1.0)

        for data, fake_data in zip(read_data, self.fake_read_data):
            self.assertEqual(data["Macro-Scalar-Data"], 1)
            self.assertListEqual(
                data["Macro-Vector-Data"].tolist(),
                fake_data["Macro-Vector-Data"].tolist(),
            )

    def test_solve_micro_sims(self):
        """
        Test if the internal function _solve_micro_simulations works as expected.
        """
        manager = micro_manager.MicroManagerCoupling("micro-manager-config.json")
        manager.initialize()

        # manually initialize container
        container = SimulationContainer(manager._mpi)
        container.initialize(
            4, 4, [0, 1, 2, 3], np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
        )
        manager._sim_container = container
        for lid in container.range_lid:
            container[lid] = MicroSimulation(lid)
        manager._adaptivity_controller._sim_active_steps = {
            gid: 0 for gid in container.local_gids
        }

        micro_sims_output = manager._solve_micro_simulations(self.fake_read_data, 1.0)

        for data, fake_data in zip(micro_sims_output, self.fake_write_data):
            self.assertEqual(data["Micro-Scalar-Data"], 2)

            self.assertListEqual(
                data["Micro-Vector-Data"].tolist(),
                (fake_data["Micro-Vector-Data"] + 1).tolist(),
            )

    def test_config(self):
        """
        Test if the functions in the Config class work.
        """
        config = micro_manager.Config("micro-manager-config.json")
        config.set_logger(MagicMock())
        config.read_json_micro_manager()
        self.assertEqual(
            config.precice_config_file_name().split("/")[-1], "dummy-config.xml"
        )
        self.assertListEqual(config.micro_file_names(), ["test_micro_manager"])
        self.assertEqual(config.macro_mesh_name(), "Macro-Mesh")
        self.assertEqual(config.micro_output_n(), 10)
        self.assertListEqual(config.read_data_names(), self.fake_read_data_names)
        self.assertListEqual(self.fake_write_data_names, config.write_data_names())
        self.assertEqual(config.enable_adaptivity(), True)
        self.assertListEqual(config.data_for_adaptivity(), self.fake_read_data_names)
        self.assertEqual(config.adaptivity_type(), "local")
        self.assertEqual(config.adaptivity_history_param(), 0.5)
        self.assertEqual(config.adaptivity_coarsening_constant(), 0.3)
        self.assertEqual(config.adaptivity_refining_constant(), 0.4)
        self.assertEqual(config.enable_adaptivity_each_implicit_iteration(), False)

    def test_exported_data_names_follow_precice_convention(self):
        """Test generated load-balancing and model-switching data names."""
        config = micro_manager.Config("micro-manager-config-data-names.json")
        config.set_logger(MagicMock())
        config.read_json_micro_manager()

        self.assertListEqual(
            config.write_data_names(),
            ["Micro-Output", "Rank-Of-Sim", "Model-Resolution"],
        )

    def test_2d_domain_without_decomposition(self):
        """
        Test that a 2D domain can be used in serial without setting the decomposition.
        """
        config = micro_manager.Config("micro-manager-config-2d.json")
        config.set_logger(MagicMock())
        config.read_json_micro_manager()
        mpi = MagicMock()
        mpi.is_parallel.return_value = False

        decomposer = create_domain_decomposer(config, mpi, MagicMock())

        self.assertListEqual(config.ranks_per_axis(), [1, 1])
        self.assertListEqual(decomposer.get_mesh_bounds(), [0.0, 1.0, 0.0, 0.5])


if __name__ == "__main__":
    import unittest

    unittest.main()
