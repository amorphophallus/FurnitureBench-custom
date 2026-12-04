"""CPU checks for color identity, reset slots, assets, and target-only reward."""

import copy
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import furniture_bench  # Import Isaac Gym before torch when available.
import numpy as np

from furniture_bench.config import config
from furniture_bench.furniture import furniture_factory
from furniture_bench.furniture.colored_one_leg import ColoredOneLeg


class ColoredOneLegTest(unittest.TestCase):
    def test_target_is_required_and_fixed(self):
        for invalid in (None, "purple", "RED", 1):
            with self.assertRaises(ValueError):
                furniture_factory("colored_one_leg", target_color=invalid)
        for index, color in enumerate(ColoredOneLeg.COLORS, 1):
            task = furniture_factory("colored_one_leg", target_color=color)
            self.assertEqual(task.should_be_assembled, [(0, index)])
            self.assertEqual(task.get_grasp_part_idx(3), index)
            task.reset()
            self.assertEqual(task.target_color, color)
            with self.assertRaises(AttributeError):
                task.target_color = "blue"

    def test_slot_permutations_are_seeded_and_preserve_identity(self):
        original = copy.deepcopy(config["furniture"]["square_table"])
        np.random.seed(29)
        task = ColoredOneLeg("red")
        first = task.color_to_slot.copy()
        np.random.seed(29)
        self.assertEqual(ColoredOneLeg("red").color_to_slot, first)
        seen = set()
        for _ in range(100):
            task.shuffle_slots()
            self.assertEqual(sorted(task.color_to_slot.values()), [1, 2, 3, 4])
            seen.add(tuple(task.color_to_slot.values()))
            for index, color in enumerate(task.COLORS, 1):
                part = task.parts[index]
                slot = task.color_to_slot[color]
                expected = original[f"square_table_leg{slot}"]["reset_pos"][0]
                np.testing.assert_allclose(part.reset_pos[0], expected)
                self.assertEqual(part.name, f"square_table_leg{index}")
                self.assertTrue(part.asset_file.endswith(f"/{color}_leg.urdf"))
        self.assertGreater(len(seen), 15)
        for index in range(1, 5):
            key = f"square_table_leg{index}"
            np.testing.assert_equal(config["furniture"]["square_table"][key]["reset_pos"],
                                    original[key]["reset_pos"])

    def test_only_requested_color_can_complete_task(self):
        for color in ColoredOneLeg.COLORS:
            for inserted in range(1, 5):
                task = ColoredOneLeg(color)
                poses = np.zeros((5, 7), dtype=np.float32)
                poses[:, 6] = 1.0
                poses[1:, 0] = np.arange(1, 5)
                poses[inserted, :3] = task.assembled_rel_poses[(0, inserted)][0][:3, 3]
                reward = task.compute_assemble(poses.reshape(-1), np.ones(5, dtype=bool))
                expected = inserted == task.target_part_idx
                self.assertEqual(reward, int(expected))
                self.assertEqual(task.all_assembled(), expected)
                task.reset()
                self.assertFalse(task.all_assembled())

    def test_colored_assets_keep_original_collision_geometry(self):
        assets = Path(furniture_bench.__file__).parent / "assets"
        task = ColoredOneLeg("red")
        colors = set()
        for index, part in enumerate(task.parts[1:], 1):
            colored = ET.parse(assets / part.asset_file)
            original = ET.parse(assets / f"furniture/urdf/square_table/square_table_leg{index}.urdf")
            self.assertEqual(colored.find(".//collision/geometry/mesh").attrib,
                             original.find(".//collision/geometry/mesh").attrib)
            colors.add(colored.find(".//visual/material/color").get("rgba"))
            self.assertEqual(colored.find(".//collision/sdf").get("resolution"), "512")
        self.assertEqual(len(colors), 4)


if __name__ == "__main__":
    unittest.main()
