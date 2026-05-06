import os
from typing import Any, Optional

import numpy as np
import robocasa
from robocasa.environments.kitchen.atomic.kitchen_pick_place import PickPlaceCounterToCabinet

class PnPBowl(PickPlaceCounterToCabinet):

    def __init__(self, *args: Any, reward_config: dict = None, **kwargs: Any) -> None:
        kwargs.setdefault("layout_ids", [1])
        kwargs.setdefault("style_ids", [1])
        self.custom_seed: int = kwargs.get("seed", 0) or 0
        self.initial_obj_z: Optional[float] = None
        self._reward_cfg: dict = reward_config or {}
        super().__init__(*args, **kwargs)

    def _get_obj_cfgs(self) -> list[dict]:
        base = os.path.join(robocasa.models.assets_root, "objects", "objaverse")
        return [
            dict(
                name="obj",
                obj_groups=os.path.join(base, "apple", "apple_1", "model.xml"),
                graspable=True,
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(ref=self.cab),
                    size=(0.60, 0.30),
                    pos=(0.0, -0.5),
                    offset=(0.0, 0.05),
                ),
            ),
            dict(
                name="distr_counter",
                obj_groups=os.path.join(base, "bowl", "bowl_1", "model.xml"),
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(ref=self.cab),
                    size=(1.0, 0.30),
                    pos=(0.0, 1.0),
                    offset=(0.0, -0.05),
                ),
            ),
        ]

    def _get_placement_initializer(self, cfg_list: list, z_offset: float = 0.01):
        sampler = super()._get_placement_initializer(cfg_list, z_offset)
        is_fixture = bool(cfg_list and cfg_list[0].get("type") == "fixture")
        if is_fixture:
            rng = np.random.default_rng(seed=self.custom_seed)
            sampler.rng = rng
            if hasattr(sampler, "samplers"):
                for s in sampler.samplers.values():
                    s.rng = rng
        return sampler

    def reset(self, **kwargs):
        self.initial_obj_z: Optional[float] = None
        self._bowl_initial_z: Optional[float] = None
        self._prev_action: Optional[np.ndarray] = None
        self._prev_dist_3d: Optional[float] = None
        self._prev_dist_xy: Optional[float] = None
        self._was_grasped: bool = False
        self._was_lifted: bool = False
        self._was_in_bowl: bool = False
        self._was_in_place = False
        self._gave_success_bonus: bool = False
        self._steps_released_in_bowl: int = 0
        self._steps_out_of_bowl: int = 0
        self._rstep: int = 0
        self._last_reward_info: dict[str, float] = {}
        return super().reset(**kwargs)

    def step(self, action):
        obs, reward, done, info = super().step(action)
        info.update(self._last_reward_info)
        if self._gave_success_bonus:
            done = True
        return obs, reward, done, info

    def set_curriculum(
        self,
        grasp_mult: float,
        lift_mult: float,
        place_mult: Optional[float] = None,
    ) -> None:
        self._curriculum_grasp_mult: float = grasp_mult
        self._curriculum_lift_mult: float = lift_mult
        if place_mult is not None:
            self._curriculum_place_mult: float = place_mult

    def _robot_contacts_bowl(self) -> bool:
        bowl_id = self.obj_body_id["distr_counter"]
        apple_id = self.obj_body_id["obj"]
        for i in range(self.sim.data.ncon):
            c = self.sim.data.contact[i]
            b1 = self.sim.model.geom_bodyid[c.geom1]
            b2 = self.sim.model.geom_bodyid[c.geom2]
            if b1 == bowl_id or b2 == bowl_id:
                other = b2 if b1 == bowl_id else b1
                if other == apple_id:
                    continue
                if "robot" in self.sim.model.body_id2name(other).lower():
                    return True
        return False

    def _robot_contacts_apple(self) -> bool:
        apple_id = self.obj_body_id["obj"]
        for i in range(self.sim.data.ncon):
            c = self.sim.data.contact[i]
            b1 = self.sim.model.geom_bodyid[c.geom1]
            b2 = self.sim.model.geom_bodyid[c.geom2]
            if b1 == apple_id or b2 == apple_id:
                other = b2 if b1 == apple_id else b1
                if "robot" in self.sim.model.body_id2name(other).lower():
                    return True
        return False

    def _apple_in_bowl(self) -> bool:
        apple_id = self.obj_body_id["obj"]
        bowl_id = self.obj_body_id["distr_counter"]
        has_contact = False
        for i in range(self.sim.data.ncon):
            c = self.sim.data.contact[i]
            b1 = self.sim.model.geom_bodyid[c.geom1]
            b2 = self.sim.model.geom_bodyid[c.geom2]
            if (b1 == apple_id and b2 == bowl_id) or (b1 == bowl_id and b2 == apple_id):
                has_contact = True
                break
        if not has_contact:
            return False
        apple_pos = self.sim.data.body_xpos[apple_id]
        bowl_pos = self.sim.data.body_xpos[bowl_id]
        return float(np.linalg.norm(apple_pos[:2] - bowl_pos[:2])) < 0.04

    def reward(self, action=None) -> float:
        self._rstep += 1
        fn = self._reward_cfg.get("reward_fn", "v1")
        if fn == "v1":
            return self._reward_v1(action)
        if fn == "v2":
            return self._reward_v2(action)
        if fn == "v3":
            return self._reward_v3(action)
        raise ValueError(f"Unknown reward_fn: {fn!r}")

    def _reward_v1(self, action=None) -> float:
        CONSECUTIVE_STEPS_IN_BOWL_SUCCESS = 15

        cfg = self._reward_cfg
        reach_mult:   float = cfg.get("reach_mult",   0.7)
        grasp_mult:   float = getattr(self, "_curriculum_grasp_mult", cfg.get("grasp_mult",   1.5))
        lift_mult:    float = getattr(self, "_curriculum_lift_mult",  cfg.get("lift_mult",    3.0))
        place_mult:   float = getattr(self, "_curriculum_place_mult", cfg.get("place_mult",   5.0))
        release_mult:         float = cfg.get("release_mult",         10.0)
        bowl_contact_penalty: float = cfg.get("bowl_contact_penalty", 0.3)
        bowl_fall_penalty:    float = cfg.get("bowl_fall_penalty",    0.5)
        bowl_vel_penalty:     float = cfg.get("bowl_vel_penalty",     0.1)

        # --- Kinematics ---
        obj_pos     = self.sim.data.body_xpos[self.obj_body_id["obj"]]
        gripper_pos = self.sim.data.site_xpos[self.robots[0].eef_site_id["right"]]
        bowl_pos    = self.sim.data.body_xpos[self.obj_body_id["distr_counter"]]
        eef_name    = self.sim.model.site_id2name(self.robots[0].eef_site_id["right"])
        obj_name    = self.sim.model.body_id2name(self.obj_body_id["obj"])
        hand_vel    = self.sim.data.get_site_xvelp(eef_name)
        obj_vel     = self.sim.data.get_body_xvelp(obj_name)

        if self.initial_obj_z is None:
            self.initial_obj_z = float(obj_pos[2])

        z_gain: float           = max(0.0, float(obj_pos[2]) - self.initial_obj_z)
        dist_gripper_obj: float = float(np.linalg.norm(gripper_pos - obj_pos))
        dist_xy: float          = float(np.linalg.norm(obj_pos[:2] - bowl_pos[:2]))
        dist_3d: float          = float(np.linalg.norm(obj_pos - (bowl_pos + np.array([0.0, 0.0, 0.05]))))
        z_capped: float = min(z_gain, 0.2)

        # --- Contacts (each method called once) ---
        apple_in_bowl: bool    = self._apple_in_bowl()
        arm_contacts_bowl: bool = self._robot_contacts_bowl()
        
        # --- Grasp detection ---
        obj_speed: float = float(np.linalg.norm(obj_vel))
        vel_diff: float  = float(np.linalg.norm(hand_vel - obj_vel))
        grasp_vel: float = float(np.exp(-10.0 * dist_gripper_obj) * np.exp(-1.5 * vel_diff))
        moving: bool     = obj_speed > 0.05 or z_gain > 0.03
        grasp: float     = grasp_vel * (1.0 if moving else 0.0)
        grasped: bool    = grasp > 0.7

        # Macro states
        z_thresh: float = float(self._reward_cfg.get("placement_z_thresh", 0.15))
        xy_thresh: float = float(self._reward_cfg.get("placement_xy_thresh", 0.10))
        in_placement_zone: bool = z_gain > z_thresh and dist_xy < xy_thresh
        in_bowl_released: bool = apple_in_bowl and self._was_in_place and self._was_grasped and not grasped
        clean_release: bool = in_bowl_released and not self._robot_contacts_apple() and not arm_contacts_bowl
        lifted = grasped and z_gain > 0.03
        
        # Absolute states
        if in_placement_zone: 
            self._was_in_place = True
        elif not in_placement_zone and not in_bowl_released:
            self._was_in_place = False
        
        if grasped:
            self._was_grasped = True
        if lifted:
            self._was_lifted = True
        if in_bowl_released:
            self._was_in_bowl = True

        if in_bowl_released:
            self._steps_released_in_bowl += 1
            self._steps_out_of_bowl = 0
        elif self._was_in_bowl:
            self._steps_out_of_bowl += 1
            if self._steps_out_of_bowl > 10:
                self._steps_released_in_bowl = 0
                self._was_in_bowl = False
        else:
            self._steps_released_in_bowl = 0
            
    
        r_reach = float(np.exp(-2.5 * dist_gripper_obj)) * reach_mult
        r_grasp: float = grasp_mult * grasp if grasped else 0.0
        r_lift = (
                    float(np.tanh(z_capped * 6.0))
                    * float(np.exp(-max(0.0, z_gain - 0.2) * 5))
                    * lift_mult 
                )

        r_place = place_mult * float(np.exp(-3.0 * dist_xy)) * float(np.tanh(z_capped * 6.0)) * float(np.exp(-max(0.0, z_gain - 0.2) * 5))


        r_release = 0
        if in_placement_zone  and action is not None:
            #r_release = release_mult * max(0.0, float(action[-1])) * float(np.exp(-5.0 * dist_3d))
            r_release = release_mult * np.exp(-dist_3d) * (1 - grasp)

        r_in_bowl: float = min(self._steps_released_in_bowl, 15) if clean_release else 0.0

        r_success: float = 0.0
        if self._steps_released_in_bowl >= CONSECUTIVE_STEPS_IN_BOWL_SUCCESS and clean_release and not self._gave_success_bonus:
            per_step = reach_mult + grasp_mult + lift_mult + place_mult
            steps_remaining = min(max(1, self.horizon - self._rstep), self.horizon - 300)
            r_success = 0.5 * steps_remaining * per_step + 100.0
            self._gave_success_bonus = True

        # Penalities
        r_smooth: float = -0.05 * float(np.dot(action, action)) if action is not None else 0.0
        r_jerk: float   = 0.0
        if action is not None and self._prev_action is not None:
            delta = np.asarray(action) - self._prev_action
            r_jerk = -0.02 * float(np.dot(delta, delta))
        if action is not None:
            self._prev_action = np.asarray(action, dtype=np.float32)
        bowl_body_name = self.sim.model.body_id2name(self.obj_body_id["distr_counter"])
        bowl_vel       = self.sim.data.get_body_xvelp(bowl_body_name)
        if self._bowl_initial_z is None:
            self._bowl_initial_z = float(bowl_pos[2])
        bowl_fell: bool = float(bowl_pos[2]) < self._bowl_initial_z - 0.15
        r_bowl: float = (
            -bowl_vel_penalty * min(float(np.linalg.norm(bowl_vel)), 1.0)
            - bowl_contact_penalty * float(arm_contacts_bowl)
            - (bowl_fall_penalty if bowl_fell else 0.0)
        )

        total: float = r_reach + r_grasp + r_lift + r_place + r_release + r_in_bowl + r_success + r_bowl + r_jerk + r_smooth

        self._last_reward_info = {
            "r_reach":   r_reach,
            "r_grasp":   r_grasp,
            "r_lift":    r_lift,
            "r_place":   r_place,
            "r_release": r_release,
            "r_in_bowl": r_in_bowl,
            "r_success": r_success,
            "r_bowl":    r_bowl,
            "r_smooth":  r_smooth,
            "r_jerk":    r_jerk,
            "r_total":   total,
        }

        return total

    def _reward_v2(self, action=None) -> float:
        CONSECUTIVE_STEPS_IN_BOWL_SUCCESS = 15

        cfg = self._reward_cfg
        reach_mult:           float = cfg.get("reach_mult",           0.7)
        grasp_mult:           float = getattr(self, "_curriculum_grasp_mult", cfg.get("grasp_mult", 1.5))
        place_mult:           float = getattr(self, "_curriculum_place_mult", cfg.get("place_mult", 5.0))
        release_mult:         float = cfg.get("release_mult",         10.0)
        bowl_contact_penalty: float = cfg.get("bowl_contact_penalty", 0.3)
        bowl_fall_penalty:    float = cfg.get("bowl_fall_penalty",    0.5)
        bowl_vel_penalty:     float = cfg.get("bowl_vel_penalty",     0.1)

        # --- Kinematics ---
        obj_pos     = self.sim.data.body_xpos[self.obj_body_id["obj"]]
        gripper_pos = self.sim.data.site_xpos[self.robots[0].eef_site_id["right"]]
        bowl_pos    = self.sim.data.body_xpos[self.obj_body_id["distr_counter"]]
        eef_name    = self.sim.model.site_id2name(self.robots[0].eef_site_id["right"])
        obj_name    = self.sim.model.body_id2name(self.obj_body_id["obj"])
        hand_vel    = self.sim.data.get_site_xvelp(eef_name)
        obj_vel     = self.sim.data.get_body_xvelp(obj_name)

        if self.initial_obj_z is None:
            self.initial_obj_z = float(obj_pos[2])

        z_gain: float           = max(0.0, float(obj_pos[2]) - self.initial_obj_z)
        dist_gripper_obj: float = float(np.linalg.norm(gripper_pos - obj_pos))
        dist_xy: float          = float(np.linalg.norm(obj_pos[:2] - bowl_pos[:2]))
        dist_3d: float          = float(np.linalg.norm(obj_pos - (bowl_pos + np.array([0.0, 0.0, 0.05]))))
        z_capped: float         = min(z_gain, 0.2)

        # --- Contacts ---
        apple_in_bowl:    bool = self._apple_in_bowl()
        arm_contacts_bowl: bool = self._robot_contacts_bowl()

        # --- Grasp detection ---
        obj_speed: float = float(np.linalg.norm(obj_vel))
        vel_diff: float  = float(np.linalg.norm(hand_vel - obj_vel))
        grasp_vel: float = float(np.exp(-10.0 * dist_gripper_obj) * np.exp(-1.5 * vel_diff))
        moving: bool     = obj_speed > 0.01 or z_gain > 0.03
        grasp: float     = grasp_vel * (1.0 if moving else 0.0)
        grasped: bool    = grasp > 0.7

        # --- Macro states ---
        z_thresh: float  = float(self._reward_cfg.get("placement_z_thresh", 0.15))
        xy_thresh: float = float(self._reward_cfg.get("placement_xy_thresh", 0.10))
        in_placement_zone: bool = z_gain > z_thresh and dist_xy < xy_thresh
        in_bowl_released: bool  = apple_in_bowl and self._was_in_place and self._was_grasped and not grasped

        if in_placement_zone:
            self._was_in_place = True
        elif not in_placement_zone and not in_bowl_released:
            self._was_in_place = False

        if grasped:
            self._was_grasped = True
        if in_bowl_released:
            self._was_in_bowl = True

        if in_bowl_released:
            self._steps_released_in_bowl += 1
            self._steps_out_of_bowl = 0
        elif self._was_in_bowl:
            self._steps_out_of_bowl += 1
            if self._steps_out_of_bowl > 10:
                self._steps_released_in_bowl = 0
                self._was_in_bowl = False
        else:
            self._steps_released_in_bowl = 0

        # --- Rewards ---
        r_reach: float = float(np.exp(-2.5 * dist_gripper_obj)) * reach_mult
        r_grasp: float = grasp_mult * grasp if grasped else 0.0
        r_place: float = place_mult * np.exp(-dist_xy) * float(np.tanh(z_capped * 6.0)) * float(np.exp(-max(0.0, z_gain - 0.2) * 5)) if grasped else 0.0
        r_release: float = release_mult * np.exp(-dist_3d) * (1 - grasp) if in_placement_zone and action is not None else 0.0
        r_in_bowl: float = min(self._steps_released_in_bowl, 15)

        r_success: float = 0.0
        if self._steps_released_in_bowl >= CONSECUTIVE_STEPS_IN_BOWL_SUCCESS and not self._gave_success_bonus:
            per_step = reach_mult + grasp_mult + place_mult
            steps_remaining = min(max(1, self.horizon - self._rstep), self.horizon - 300)
            r_success = 0.5 * steps_remaining * per_step + 100.0
            self._gave_success_bonus = True

        # --- Penalties ---
        r_smooth: float = -0.05 * float(np.dot(action, action)) if action is not None else 0.0
        r_jerk: float = 0.0
        if action is not None and self._prev_action is not None:
            delta = np.asarray(action) - self._prev_action
            r_jerk = -0.02 * float(np.dot(delta, delta))
        if action is not None:
            self._prev_action = np.asarray(action, dtype=np.float32)

        bowl_body_name = self.sim.model.body_id2name(self.obj_body_id["distr_counter"])
        bowl_vel       = self.sim.data.get_body_xvelp(bowl_body_name)
        if self._bowl_initial_z is None:
            self._bowl_initial_z = float(bowl_pos[2])
        bowl_fell: bool = float(bowl_pos[2]) < self._bowl_initial_z - 0.15
        r_bowl: float = (
            -bowl_vel_penalty * min(float(np.linalg.norm(bowl_vel)), 1.0)
            - bowl_contact_penalty * float(arm_contacts_bowl)
            - (bowl_fall_penalty if bowl_fell else 0.0)
        )

        total: float = r_reach + r_grasp + r_place + r_release + r_in_bowl + r_success + r_bowl + r_jerk + r_smooth

        self._last_reward_info = {
            "r_reach":   r_reach,
            "r_grasp":   r_grasp,
            "r_lift":    0.0,
            "r_place":   r_place,
            "r_release": r_release,
            "r_in_bowl": r_in_bowl,
            "r_success": r_success,
            "r_bowl":    r_bowl,
            "r_smooth":  r_smooth,
            "r_jerk":    r_jerk,
            "r_total":   total,
        }

        return total

    def _reward_v3(self, action=None) -> float:
        """v2 sans la gate moving sur le grasp — exp(-10*dist)*exp(-1.5*vel_diff) > 0.7 suffit."""
        CONSECUTIVE_STEPS_IN_BOWL_SUCCESS = 15

        cfg = self._reward_cfg
        reach_mult:           float = cfg.get("reach_mult",           0.7)
        grasp_mult:           float = getattr(self, "_curriculum_grasp_mult", cfg.get("grasp_mult", 1.5))
        place_mult:           float = getattr(self, "_curriculum_place_mult", cfg.get("place_mult", 5.0))
        release_mult:         float = cfg.get("release_mult",         10.0)
        bowl_contact_penalty: float = cfg.get("bowl_contact_penalty", 0.3)
        bowl_fall_penalty:    float = cfg.get("bowl_fall_penalty",    0.5)
        bowl_vel_penalty:     float = cfg.get("bowl_vel_penalty",     0.1)

        # --- Kinematics ---
        obj_pos     = self.sim.data.body_xpos[self.obj_body_id["obj"]]
        gripper_pos = self.sim.data.site_xpos[self.robots[0].eef_site_id["right"]]
        bowl_pos    = self.sim.data.body_xpos[self.obj_body_id["distr_counter"]]
        eef_name    = self.sim.model.site_id2name(self.robots[0].eef_site_id["right"])
        obj_name    = self.sim.model.body_id2name(self.obj_body_id["obj"])
        hand_vel    = self.sim.data.get_site_xvelp(eef_name)
        obj_vel     = self.sim.data.get_body_xvelp(obj_name)

        if self.initial_obj_z is None:
            self.initial_obj_z = float(obj_pos[2])

        z_gain: float           = max(0.0, float(obj_pos[2]) - self.initial_obj_z)
        dist_gripper_obj: float = float(np.linalg.norm(gripper_pos - obj_pos))
        dist_xy: float          = float(np.linalg.norm(obj_pos[:2] - bowl_pos[:2]))
        dist_3d: float          = float(np.linalg.norm(obj_pos - (bowl_pos + np.array([0.0, 0.0, 0.05]))))
        z_capped: float         = min(z_gain, 0.2)

        # --- Contacts ---
        apple_in_bowl:     bool = self._apple_in_bowl()
        arm_contacts_bowl: bool = self._robot_contacts_bowl()

        # --- Grasp detection (no moving gate) ---
        vel_diff: float = float(np.linalg.norm(hand_vel - obj_vel))
        grasp: float    = float(np.exp(-10.0 * dist_gripper_obj) * np.exp(-1.5 * vel_diff))
        grasped: bool   = grasp > 0.7

        # --- Macro states ---
        z_thresh: float  = float(self._reward_cfg.get("placement_z_thresh", 0.15))
        xy_thresh: float = float(self._reward_cfg.get("placement_xy_thresh", 0.10))
        in_placement_zone: bool = z_gain > z_thresh and dist_xy < xy_thresh
        in_bowl_released: bool  = apple_in_bowl and self._was_in_place and self._was_grasped and not grasped

        if in_placement_zone:
            self._was_in_place = True
        elif not in_placement_zone and not in_bowl_released:
            self._was_in_place = False

        if grasped:
            self._was_grasped = True
        if in_bowl_released:
            self._was_in_bowl = True

        if in_bowl_released:
            self._steps_released_in_bowl += 1
            self._steps_out_of_bowl = 0
        elif self._was_in_bowl:
            self._steps_out_of_bowl += 1
            if self._steps_out_of_bowl > 10:
                self._steps_released_in_bowl = 0
                self._was_in_bowl = False
        else:
            self._steps_released_in_bowl = 0

        # --- Rewards ---
        r_reach: float   = float(np.exp(-2.5 * dist_gripper_obj)) * reach_mult
        r_grasp: float   = grasp_mult * grasp if grasped else 0.0
        r_place: float   = place_mult * np.exp(-dist_xy) * float(np.tanh(z_capped * 6.0)) * float(np.exp(-max(0.0, z_gain - 0.2) * 5)) if grasped else 0.0
        r_release: float = release_mult * np.exp(-dist_3d) * (1 - grasp) if in_placement_zone and action is not None else 0.0
        r_in_bowl: float = min(self._steps_released_in_bowl, 15)

        r_success: float = 0.0
        if self._steps_released_in_bowl >= CONSECUTIVE_STEPS_IN_BOWL_SUCCESS and not self._gave_success_bonus:
            per_step = reach_mult + grasp_mult + place_mult
            steps_remaining = min(max(1, self.horizon - self._rstep), self.horizon - 300)
            r_success = 0.5 * steps_remaining * per_step + 100.0
            self._gave_success_bonus = True

        # --- Penalties ---
        r_smooth: float = -0.05 * float(np.dot(action, action)) if action is not None else 0.0
        r_jerk: float = 0.0
        if action is not None and self._prev_action is not None:
            delta = np.asarray(action) - self._prev_action
            r_jerk = -0.02 * float(np.dot(delta, delta))
        if action is not None:
            self._prev_action = np.asarray(action, dtype=np.float32)

        bowl_body_name = self.sim.model.body_id2name(self.obj_body_id["distr_counter"])
        bowl_vel       = self.sim.data.get_body_xvelp(bowl_body_name)
        if self._bowl_initial_z is None:
            self._bowl_initial_z = float(bowl_pos[2])
        bowl_fell: bool = float(bowl_pos[2]) < self._bowl_initial_z - 0.15
        r_bowl: float = (
            -bowl_vel_penalty * min(float(np.linalg.norm(bowl_vel)), 1.0)
            - bowl_contact_penalty * float(arm_contacts_bowl)
            - (bowl_fall_penalty if bowl_fell else 0.0)
        )

        total: float = r_reach + r_grasp + r_place + r_release + r_in_bowl + r_success + r_bowl + r_jerk + r_smooth

        self._last_reward_info = {
            "r_reach":   r_reach,
            "r_grasp":   r_grasp,
            "r_lift":    0.0,
            "r_place":   r_place,
            "r_release": r_release,
            "r_in_bowl": r_in_bowl,
            "r_success": r_success,
            "r_bowl":    r_bowl,
            "r_smooth":  r_smooth,
            "r_jerk":    r_jerk,
            "r_total":   total,
        }

        return total


