"""Color-conditioned one-leg assembly with shuffled initial slots."""

import copy

import numpy as np

from furniture_bench.furniture.one_leg import OneLeg


class ColoredOneLeg(OneLeg):
    COLORS = ("red", "yellow", "blue", "green")

    def __init__(self, target_color):
        super().__init__()
        if target_color not in self.COLORS:
            raise ValueError(f"target_color must be one of {self.COLORS}, got {target_color!r}")
        self._target_color = target_color
        self.target_part_idx = self.COLORS.index(target_color) + 1
        pair = (0, self.target_part_idx)
        self.should_be_assembled = [pair]
        self.ignore_z_rot = {pair}
        self.ignore_z_rot_axis = {pair: 1}
        self.skill_attach_part_idx = self.target_part_idx
        self._slot_configs = [copy.deepcopy(p.part_config) for p in self.parts[1:]]
        for color, part in zip(self.COLORS, self.parts[1:]):
            part.asset_file = f"furniture/urdf/colored_one_leg/{color}_leg.urdf"
            part.part_config["asset_file"] = part.asset_file
        self.shuffle_slots()

    @property
    def target_color(self):
        return self._target_color

    def shuffle_slots(self):
        """Assign each color to one distinct original square-table reset slot."""
        slots = np.random.permutation(4)
        self.color_to_slot = {}
        for color, part, slot in zip(self.COLORS, self.parts[1:], slots):
            source = self._slot_configs[int(slot)]
            for key in ("reset_pos", "reset_ori", "high_rand_reset_pos", "high_rand_reset_ori"):
                part.part_config[key] = copy.deepcopy(source[key])
            part.reset_pos = copy.deepcopy(part.part_config["reset_pos"])
            part.reset_ori = copy.deepcopy(part.part_config["reset_ori"])
            self.color_to_slot[color] = int(slot) + 1

    def get_grasp_part_idx(self, from_skill):
        if from_skill == 3:
            return self.target_part_idx
        return super().get_grasp_part_idx(from_skill)

    def task_metadata(self):
        return {
            "task": "colored_one_leg",
            "target_color": self.target_color,
            "target_part_idx": self.target_part_idx,
            "color_to_part_idx": {color: i + 1 for i, color in enumerate(self.COLORS)},
            "color_to_slot": dict(self.color_to_slot),
            "instruction": f"Insert the {self.target_color} table leg into the tabletop.",
        }
