"""
Custom PnPCounterToCab environment with modified reward function.

This class inherits from the original RoboCasa PnPCounterToCab environment
and allows you to customize the reward function without modifying the
original robocasa or skrl packages.

Usage:
    from env import MyPnPCounterToCab
    
    env = MyPnPCounterToCab(
        robots="PandaOmron",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["robot0_agentview_center"],
        camera_heights=128,
        camera_widths=128,
        control_freq=20,
        reward_shaping=True,
    )
"""

import sys
import os
import robocasa
# Add robocasa to path if not already there
robocasa_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'robocasa')
if robocasa_path not in sys.path:
    sys.path.insert(0, robocasa_path)

from robocasa.environments.kitchen.atomic.kitchen_pick_place import PickPlaceCounterToCabinet
import robocasa.utils.object_utils as OU
import numpy as np


class MyPnPCounterToBowl(PickPlaceCounterToCabinet):
    """
    PnPCounterToCab environment with modified reward function.
    
    This class inherits from the original PickPlaceCounterToCabinet and overrides
    the reward() method to implement a custom reward function.
    
    """
    
    def __init__(self, *args, **kwargs):
        """
        Initialize the custom environment.
        All arguments are passed to the parent PickPlaceCounterToCabinet class.
        
        This environment fixes the kitchen layout to a single configuration
        while allowing object positions to vary.
        """
        # Fix the kitchen layout to layout 0, style 0 (you can change these values)
        # This prevents the kitchen configuration from changing between episodes
        if 'layout_ids' not in kwargs:
            kwargs['layout_ids'] = [1]  # Use layout 1
        if 'style_ids' not in kwargs:
            kwargs['style_ids'] = [1]   # Use style 1
            
        # Capture the seed if provided
        self.custom_seed = kwargs.get('seed', 0)
        self.initial_obj_z = None
        self.prev_dist_r = None
        self.prev_dist_p = None 
        self.prev_dist_z = None         
        self.prev_gripper_pos = None
        self.prev_obj_pos = None
        self.obj_init_z = 0.0

        super().__init__(*args, **kwargs)
        
    
    def _get_obj_cfgs(self):
        """
        Override to set specific objects:
        - Sample object (obj): always apple_1
        - Distractor objects: always bowl_1
        """
        
        cfgs = []
        
        # Get the base path for robocasa objects
        base_path = os.path.join(robocasa.models.assets_root, "objects", "objaverse")
        # print("base_path", base_path)
        # Sample object: always apple_1 (using full path to model.xml)
        apple_1_path = os.path.join(base_path, "apple", "apple_1", "model.xml")
        # print("apple_1_path", apple_1_path)
        cfgs.append(
            dict(
                name="obj",
                obj_groups=apple_1_path,  # Force apple_1 as the sample object
                graspable=True,
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(
                        ref=self.cab,
                    ),
                    size=(0.60, 0.30),
                    pos=(0.0, -1.0),
                    offset=(0.0, 0.10),
                ),
            )
        )

        # Distractor on counter: always bowl_1 (using full path to model.xml)
        bowl_1_path = os.path.join(base_path, "bowl", "bowl_1", "model.xml")
        cfgs.append(
            dict(
                name="distr_counter",
                obj_groups=bowl_1_path,  # Force bowl_1 as distractor
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(
                        ref=self.cab,
                    ),
                    size=(1.0, 0.30),
                    pos=(0.0, 1.0),
                    offset=(0.0, -0.05),
                ),
            )
        )

        return cfgs
        
    def _get_placement_initializer(self, cfg_list, z_offset=0.01):
        """
        Override to enforce deterministic placement for fixtures (appliances),
        while allowing random placement for objects.
        """
        sampler = super()._get_placement_initializer(cfg_list, z_offset)
        
        # Check if this sampler is for fixtures (appliances)
        # Fixture configs usually have type="fixture"
        is_fixture_placement = False
        if cfg_list and len(cfg_list) > 0:
            if cfg_list[0].get("type") == "fixture":
                is_fixture_placement = True
        
        if is_fixture_placement:
            # Use the environment seed for fixture placement to ensure deterministic behavior
            # appliances will stay in place throughout the run (assuming constant seed for env)
            # but will change if you change the training run seed.
            
            # Retrieve the seed captured in __init__
            seed_val = getattr(self, "custom_seed", 0)
            if seed_val is None:
                seed_val = 0
                
            fixed_rng = np.random.default_rng(seed=seed_val)
            
            # Set the RNG for the main sampler
            sampler.rng = fixed_rng
            
            # Set the RNG for all sub-samplers
            if hasattr(sampler, "samplers"):
                for sub_sampler in sampler.samplers.values():
                    sub_sampler.rng = fixed_rng
                    
        return sampler
    
    def _apple_contacts_bowl(self) -> bool:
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
        return float(np.linalg.norm(apple_pos[:2] - bowl_pos[:2])) < 0.05
    
    def compute_diagnostics(self):
        """
        Single source of truth for:
        - reward components
        - logging
        - debugging
        """

        obj_pos     = self.sim.data.body_xpos[self.obj_body_id["obj"]]
        gripper_pos = self.sim.data.site_xpos[self.robots[0].eef_site_id["right"]]
        goal_pos    = self.sim.data.body_xpos[self.obj_body_id["distr_counter"]]

        # -------------------
        # distances
        # -------------------
        dist_r = np.linalg.norm(gripper_pos - obj_pos)
        dist_p = np.linalg.norm(obj_pos[:2] - goal_pos[:2])
        dist_z = obj_pos[2]
        delta_z = (obj_pos[2] - self.obj_init_z)/0.30

        reach = np.exp(-2.5 * dist_r)
        place = np.exp(-2.5 * dist_p)
        lift = np.clip(delta_z, 0.0, 1.0)

        if self.prev_dist_r is None:
            self.prev_dist_r = dist_r

        if self.prev_dist_p is None:
            self.prev_dist_p = dist_p

        if self.prev_dist_z is None:
            self.prev_dist_z = dist_z

        # -------------------
        # velocities (grasp signal)
        # -------------------
        dt = 1.0 / self.control_freq

        if self.prev_gripper_pos is None:
            self.prev_gripper_pos = gripper_pos.copy()
        if self.prev_obj_pos is None:
            self.prev_obj_pos = obj_pos.copy()

        hand_vel = (gripper_pos - self.prev_gripper_pos) / dt
        obj_vel  = (obj_pos - self.prev_obj_pos) / dt

        vel_diff = np.linalg.norm(hand_vel - obj_vel)

        grasp = np.exp(-10.0 * dist_r) * np.exp(-1.5 * vel_diff)

        # -------------------
        # success
        # -------------------
        lift_success = ((dist_z-self.obj_init_z)>0.02)
        released = not OU.check_obj_grasped(self, "obj")
        in_bowl = self._apple_contacts_bowl()
        success = float(in_bowl and released)

        obj_speed = np.linalg.norm(obj_vel)

        self.prev_gripper_pos = gripper_pos.copy()
        self.prev_obj_pos = obj_pos.copy()

        return {
            # core signals
            "reach": reach,
            "grasp": grasp,
            "lift": lift,
            "place": place,

            # geometry
            "dist_r": dist_r,
            "dist_p": dist_p,
            "dist_z": dist_z,

            # dynamics
            "obj_vel": obj_speed,

            # terminal
            "lift_success": lift_success,
            "final_success": success
        }

    def compute_reward(self, diag):

        reward = (
            1.0 * diag["reach"] +
            3.0 * (self.prev_dist_r - diag["dist_r"]) +
            2.0 * diag["grasp"] +
            3.0 * diag["grasp"] * diag["place"] +
            4.0 * diag["grasp"] * (self.prev_dist_z - diag["dist_z"]) +            
            5.0 * diag["lift"] * (self.prev_dist_p - diag["dist_p"]) +
            10.0 * diag["final_success"]
            )

        return reward

    def reset(self):
        obs = super().reset()
        self.prev_dist_r = None
        self.prev_dist_p = None
        self.prev_dist_z = None        
        self.prev_gripper_pos = None
        self.prev_obj_pos = None

        obj_pos = self.sim.data.body_xpos[self.obj_body_id["obj"]]
        self.obj_init_z = obj_pos[2]

        return obs
 
    def step(self, action):

        obs, _, done, info = super().step(action)

        diag = self.compute_diagnostics()

        reward = self.compute_reward(diag)

        # update info WITHOUT duplication
        info.update(diag)

        # update memory AFTER computation
        self.prev_dist_r = diag["dist_r"]
        self.prev_dist_p = diag["dist_p"]
        self.prev_dist_z = diag["dist_z"]       

        self.prev_gripper_pos = self.sim.data.site_xpos[
            self.robots[0].eef_site_id["right"]
        ].copy()

        self.prev_obj_pos = self.sim.data.body_xpos[
            self.obj_body_id["obj"]
        ].copy()

        return obs, reward, done, info
    
    def check_success(self):
        """Public method to check if task succeeded."""
        return self._check_success()
    
# Example of how to register this environment with robosuite if needed
def register_custom_env():
    """
    Register the custom environment with robosuite.
    This allows you to use robosuite.make("MyPnPCounterToCab", ...)
    """
    import robosuite
    from robosuite.environments.base import register_env
    
    register_env(MyPnPCounterToBowl)