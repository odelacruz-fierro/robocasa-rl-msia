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


class MyPnPCounterToCab(PickPlaceCounterToCabinet):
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
            kwargs['layout_ids'] = [6]  # Use layout 1
        if 'style_ids' not in kwargs:
            kwargs['style_ids'] = [6]   # Use style 1
            
        # Capture the seed if provided
        #self.custom_seed = kwargs.get('seed', 0)
        #self.initial_obj_z = None

        super().__init__(*args, **kwargs)

    def reward(self, action=None):  
        # Stage 1: sparse success  
        if self._check_success():  
            return 1.0  
  
        # Stage 2: grasp bonus  
        r_grasp = 0.5 if OU.check_obj_grasped(self, "obj") else 0.0  
  
        # Stage 3: reach reward (dense)  
        obj_pos = self.sim.data.body_xpos[self.obj_body_id["obj"]]  
        eef_pos = self.sim.data.site_xpos[self.robots[0].eef_site_id["right"]]  
        dist = np.linalg.norm(eef_pos - obj_pos)  
        r_reach = 1.0 - np.tanh(5.0 * dist)  # 1.0 when touching, ~0 when far  
  
        return 0.3 * r_reach + 0.5 * r_grasp

        
# Example of how to register this environment with robosuite if needed
def register_custom_env():
    """
    Register the custom environment with robosuite.
    This allows you to use robosuite.make("MyPnPCounterToCab", ...)
    """
    import robosuite
    from robosuite.environments.base import register_env
    
    register_env(MyPnPCounterToCab)
