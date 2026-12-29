"""avstack: a modular driving stack (perception -> prediction -> planning -> control).

Every module talks through the small data types in ``avstack.types`` so the same
planner and controller run in the toy 2D world (``avstack.sim``) and, later, in CARLA.
Code stays Python 3.8 compatible because the CARLA 0.9.15 client needs 3.7 or 3.8.
"""
