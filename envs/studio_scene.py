"""Studio-Grade Official Franka Emika Panda MuJoCo Scene Builder (MjSpec + Menagerie Meshes).

Loads the official Google DeepMind mujoco_menagerie Franka Emika Panda 67-mesh model
and composes an industrial robotics lab workbench, 3-point studio lighting, wrist
camera, sleek pusher end-effector, and detailed task props.
"""

from __future__ import annotations

from pathlib import Path
import mujoco
import numpy as np


PANDA_XML_PATH = Path(__file__).resolve().parent / "assets" / "franka_emika_panda" / "panda.xml"


def _look_at_quat(cam_pos: list[float], target: list[float], up: list[float] = (0.0, 0.0, 1.0)) -> list[float]:
    """Compute MuJoCo camera quaternion [w, x, y, z] pointing -Z from cam_pos toward target."""
    p = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    z_axis = p - t  # camera looks along -Z
    z_axis /= np.linalg.norm(z_axis) + 1e-12
    x_axis = np.cross(u, z_axis)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.array([0.0, 1.0, 0.0])
    else:
        x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])  # 3x3
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, rot.flatten())
    return quat.tolist()


def _add_box(
    body,
    name: str,
    pos: list[float],
    size: list[float],
    rgba: list[float],
    quat: list[float] | None = None,
    mass: float | None = None,
    friction: list[float] | None = None,
    solref: list[float] | None = None,
    visual_only: bool = False,
    material: str | None = None,
):
    g = body.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.pos = pos
    g.size = size
    if quat is not None:
        g.quat = quat
    if material is not None:
        g.material = material
    else:
        g.rgba = rgba
    if mass is not None:
        g.mass = mass
    if friction is not None:
        g.friction = friction
    if solref is not None:
        g.solref = solref
    if visual_only:
        g.contype = 0
        g.conaffinity = 0
    else:
        g.contype = 1
        g.conaffinity = 1
        g.condim = 4
    return g


def _add_cyl(
    body,
    name: str,
    pos: list[float],
    radius: float,
    half_height: float,
    rgba: list[float],
    mass: float | None = None,
    friction: list[float] | None = None,
    solref: list[float] | None = None,
    visual_only: bool = False,
    material: str | None = None,
):
    g = body.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g.pos = pos
    g.size = [radius, half_height, 0.0]
    if material is not None:
        g.material = material
    else:
        g.rgba = rgba
    if mass is not None:
        g.mass = mass
    if friction is not None:
        g.friction = friction
    if solref is not None:
        g.solref = solref
    if visual_only:
        g.contype = 0
        g.conaffinity = 0
    else:
        g.contype = 1
        g.conaffinity = 1
        g.condim = 4
    return g


def build_studio_panda_model(task: str) -> mujoco.MjModel:
    """Build and compile the official Franka Panda + Studio Workbench MjModel for a task."""
    assert PANDA_XML_PATH.exists(), (
        f"Official Panda MJCF not found at {PANDA_XML_PATH}. Run scripts/fetch_panda_assets.py first."
    )
    spec = mujoco.MjSpec.from_file(str(PANDA_XML_PATH))
    spec.modelname = f"studio_franka_{task}"
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # Remove keyframes from panda.xml since we add freejoint task objects (different nq)
    for k in list(spec.keys):
        spec.delete(k)

    # --- Studio Visual & Lighting Settings ---
    spec.visual.headlight.diffuse = [0.28, 0.30, 0.33]
    spec.visual.headlight.ambient = [0.18, 0.20, 0.23]
    spec.visual.headlight.specular = [0.12, 0.12, 0.14]
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480

    # --- Textures & Materials ---
    sky = spec.add_texture(name="studio_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX)
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1 = [0.16, 0.19, 0.24]
    sky.rgb2 = [0.08, 0.10, 0.13]
    sky.width = 256
    sky.height = 256

    floor_tex = spec.add_texture(name="lab_floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D)
    floor_tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    floor_tex.rgb1 = [0.22, 0.24, 0.27]
    floor_tex.rgb2 = [0.19, 0.21, 0.24]
    floor_tex.width = 512
    floor_tex.height = 512

    table_tex = spec.add_texture(name="slate_mat_tex", type=mujoco.mjtTexture.mjTEXTURE_2D)
    table_tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    table_tex.rgb1 = [0.20, 0.23, 0.27]
    table_tex.rgb2 = [0.18, 0.21, 0.25]
    table_tex.mark = mujoco.mjtMark.mjMARK_EDGE
    table_tex.markrgb = [0.25, 0.29, 0.34]
    table_tex.width = 512
    table_tex.height = 512

    m_floor = spec.add_material(name="lab_floor_mat")
    m_floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = "lab_floor_tex"
    m_floor.texrepeat = [12, 12]
    m_floor.reflectance = 0.08
    m_floor.specular = 0.12

    m_table = spec.add_material(name="slate_table_mat")
    m_table.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = "slate_mat_tex"
    m_table.texrepeat = [8, 6]
    m_table.specular = 0.18
    m_table.shininess = 0.25

    m_alum = spec.add_material(name="brushed_aluminum")
    m_alum.rgba = [0.74, 0.77, 0.81, 1.0]
    m_alum.metallic = 0.75
    m_alum.roughness = 0.35
    m_alum.specular = 0.6

    m_dark_metal = spec.add_material(name="anodized_dark")
    m_dark_metal.rgba = [0.13, 0.15, 0.18, 1.0]
    m_dark_metal.metallic = 0.5
    m_dark_metal.roughness = 0.4
    m_dark_metal.specular = 0.45

    m_pusher = spec.add_material(name="pusher_tip_mat")
    m_pusher.rgba = [0.98, 0.42, 0.10, 1.0]
    m_pusher.specular = 0.55
    m_pusher.shininess = 0.6

    # --- 3-Point Studio Lighting ---
    wb = spec.worldbody
    key_light = wb.add_light()
    key_light.name = "key_light"
    key_light.pos = [0.85, -0.55, 1.55]
    key_light.dir = [-0.30, 0.25, -0.90]
    key_light.diffuse = [0.88, 0.87, 0.84]
    key_light.specular = [0.35, 0.35, 0.35]
    key_light.castshadow = True

    fill_light = wb.add_light()
    fill_light.name = "fill_light"
    fill_light.pos = [0.25, 0.90, 1.25]
    fill_light.dir = [0.15, -0.60, -0.78]
    fill_light.diffuse = [0.34, 0.38, 0.46]
    fill_light.specular = [0.12, 0.14, 0.18]
    fill_light.castshadow = False

    rim_light = wb.add_light()
    rim_light.name = "rim_light"
    rim_light.pos = [-0.45, -0.20, 1.15]
    rim_light.dir = [0.70, 0.15, -0.70]
    rim_light.diffuse = [0.32, 0.30, 0.28]
    rim_light.castshadow = False

    # --- Studio Cameras ---
    c_iso = wb.add_camera()
    c_iso.name = "iso_cam"
    c_iso.pos = [1.14, -0.62, 0.68]
    c_iso.quat = _look_at_quat([1.14, -0.62, 0.68], [0.46, 0.0, 0.08])
    c_iso.fovy = 43

    c_front = wb.add_camera()
    c_front.name = "front_cam"
    c_front.pos = [1.22, 0.0, 0.66]
    c_front.quat = _look_at_quat([1.22, 0.0, 0.66], [0.45, 0.0, 0.08])
    c_front.fovy = 44

    c_top = wb.add_camera()
    c_top.name = "top_cam"
    c_top.pos = [0.52, 0.0, 0.94]
    c_top.quat = _look_at_quat([0.52, 0.0, 0.94], [0.52, 0.0, 0.0], up=[1.0, 0.0, 0.0])
    c_top.fovy = 46

    # --- Studio Lab Floor & Industrial Workbench ---
    floor = wb.add_geom()
    floor.name = "lab_floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.pos = [0.0, 0.0, -0.72]
    floor.size = [4.0, 4.0, 0.1]
    floor.material = "lab_floor_mat"
    floor.contype = 0
    floor.conaffinity = 0

    # Main matte slate tabletop (surface at z = 0.0)
    _add_box(
        wb,
        "table_top",
        pos=[0.44, 0.0, -0.025],
        size=[0.54, 0.40, 0.025],
        rgba=[0.2, 0.22, 0.26, 1.0],
        friction=[0.35, 0.005, 0.001],
        material="slate_table_mat",
    )
    # Brushed aluminum outer table frame & 4 legs
    _add_box(wb, "table_apron", [0.44, 0.0, -0.068], [0.51, 0.37, 0.018], [0.5, 0.5, 0.5, 1], visual_only=True, material="anodized_dark")
    for lx, ly, nm in [
        (-0.04, -0.34, "leg_fl"),
        (-0.04, 0.34, "leg_fr"),
        (0.92, -0.34, "leg_bl"),
        (0.92, 0.34, "leg_br"),
    ]:
        _add_box(wb, nm, [lx, ly, -0.39], [0.026, 0.026, 0.33], [0.7, 0.7, 0.7, 1], visual_only=True, material="brushed_aluminum")

    # Machined aluminum Panda base mounting plate
    _add_cyl(wb, "panda_mount_plate", [0.0, 0.0, 0.003], 0.105, 0.003, [0.75, 0.78, 0.82, 1], visual_only=True, material="brushed_aluminum")

    # Sleek anodized aluminum arena rails with silver accent trim
    rail_sol = [0.01, 0.3]
    _add_box(wb, "rail_back", [0.84, 0.0, 0.026], [0.014, 0.34, 0.026], [0.15, 0.17, 0.2, 1], solref=rail_sol, material="anodized_dark")
    _add_box(wb, "rail_back_trim", [0.84, 0.0, 0.053], [0.012, 0.34, 0.002], [0.8, 0.8, 0.8, 1], visual_only=True, material="brushed_aluminum")
    _add_box(wb, "rail_left", [0.51, 0.325, 0.026], [0.34, 0.014, 0.026], [0.15, 0.17, 0.2, 1], solref=rail_sol, material="anodized_dark")
    _add_box(wb, "rail_left_trim", [0.51, 0.325, 0.053], [0.34, 0.012, 0.002], [0.8, 0.8, 0.8, 1], visual_only=True, material="brushed_aluminum")
    _add_box(wb, "rail_right", [0.51, -0.325, 0.026], [0.34, 0.014, 0.026], [0.15, 0.17, 0.2, 1], solref=rail_sol, material="anodized_dark")
    _add_box(wb, "rail_right_trim", [0.51, -0.325, 0.053], [0.34, 0.012, 0.002], [0.8, 0.8, 0.8, 1], visual_only=True, material="brushed_aluminum")

    # --- Attach Pusher End-Effector + Wrist Camera onto Official Panda Hand ---
    hand_body = spec.body("hand")
    assert hand_body is not None, "Official Panda 'hand' body not found!"

    # Disable finger collision with tabletop objects so our smooth cylindrical pusher tip is the clean contact point
    for fname in ("left_finger", "right_finger"):
        fb = spec.body(fname)
        if fb is not None:
            for g in fb.geoms:
                g.contype = 0
                g.conaffinity = 0

    # Machined pusher rod + high-visibility orange silicone tip
    _add_cyl(hand_body, "pusher_collar", [0.0, 0.0, 0.068], 0.019, 0.012, [0.7, 0.7, 0.7, 1], mass=0.05, visual_only=True, material="brushed_aluminum")
    _add_cyl(hand_body, "pusher_rod", [0.0, 0.0, 0.100], 0.012, 0.024, [0.15, 0.17, 0.2, 1], mass=0.05, visual_only=True, material="anodized_dark")
    tip = hand_body.add_geom()
    tip.name = "pusher_tip"
    tip.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    tip.fromto = [0.0, 0.0, 0.116, 0.0, 0.0, 0.138]
    tip.size = [0.0165, 0.0, 0.0]
    tip.mass = 0.08
    tip.friction = [0.45, 0.005, 0.001]
    tip.material = "pusher_tip_mat"
    tip.contype = 1
    tip.conaffinity = 1
    tip.condim = 4

    site = hand_body.add_site()
    site.name = "pusher_site"
    site.pos = [0.0, 0.0, 0.138]
    site.size = [0.007, 0.007, 0.007]
    site.rgba = [1.0, 0.35, 0.1, 0.9]

    # Wrist first-person camera looking down along the pusher (+Z of hand points down!)
    wcam = hand_body.add_camera()
    wcam.name = "wrist_cam"
    wcam.pos = [0.06, 0.0, 0.02]
    wcam.quat = _look_at_quat([0.06, 0.0, 0.02], [0.0, 0.0, 0.24], up=[1.0, 0.0, 0.0])
    wcam.fovy = 60

    # --- Task-Specific Props & Visual Markings ---
    if task == "push_t":
        goal = wb.add_body(name="goal_marker", pos=[0.52, 0.0, 0.002])
        _add_box(goal, "goal_t_stem", [0.0, -0.02, 0.0], [0.019, 0.056, 0.002], [0.12, 0.92, 0.48, 0.55], visual_only=True)
        _add_box(goal, "goal_t_top", [0.0, 0.035, 0.0], [0.056, 0.019, 0.002], [0.12, 0.92, 0.48, 0.55], visual_only=True)
        # Orientation stripe on goal T-top for instant visual yaw alignment check
        _add_box(goal, "goal_t_stripe", [0.0, 0.044, 0.002], [0.042, 0.005, 0.001], [0.85, 1.0, 0.90, 0.85], visual_only=True)

        obj = wb.add_body(name="target_obj", pos=[0.42, -0.06, 0.023])
        j = obj.add_joint(name="obj_free", type=mujoco.mjtJoint.mjJNT_FREE)
        _add_box(obj, "t_stem", [0.0, -0.02, 0.0], [0.018, 0.055, 0.022], [0.18, 0.56, 0.98, 1.0], mass=0.22, friction=[0.35, 0.005, 0.001])
        _add_box(obj, "t_top", [0.0, 0.035, 0.0], [0.055, 0.018, 0.022], [0.12, 0.44, 0.88, 1.0], mass=0.22, friction=[0.35, 0.005, 0.001])
        # Matching crisp white orientation stripe on top of T-block
        _add_box(obj, "t_stripe", [0.0, 0.043, 0.023], [0.042, 0.005, 0.0015], [0.95, 0.97, 1.0, 1.0], visual_only=True)

    elif task == "obstacle_push":
        goal = wb.add_body(name="goal_marker", pos=[0.52, 0.14, 0.002])
        _add_cyl(goal, "goal_zone_outer", [0.0, 0.0, 0.0], 0.052, 0.0015, [0.12, 0.92, 0.48, 0.45], visual_only=True)
        _add_cyl(goal, "goal_zone_inner", [0.0, 0.0, 0.001], 0.028, 0.0015, [0.55, 1.0, 0.72, 0.65], visual_only=True)

        obs_b = wb.add_body(name="obstacle_body", pos=[0.48, 0.0, 0.045])
        _add_cyl(obs_b, "obstacle_geom", [0.0, 0.0, 0.0], 0.042, 0.045, [0.88, 0.20, 0.24, 1.0], friction=[0.4, 0.005, 0.001])
        _add_cyl(obs_b, "obstacle_cap", [0.0, 0.0, 0.046], 0.043, 0.003, [0.8, 0.8, 0.8, 1.0], visual_only=True, material="brushed_aluminum")
        _add_cyl(obs_b, "obstacle_base", [0.0, 0.0, -0.042], 0.046, 0.003, [0.8, 0.8, 0.8, 1.0], visual_only=True, material="brushed_aluminum")

        obj = wb.add_body(name="target_obj", pos=[0.46, -0.14, 0.025])
        obj.add_joint(name="obj_free", type=mujoco.mjtJoint.mjJNT_FREE)
        _add_box(obj, "cube_geom", [0.0, 0.0, 0.0], [0.028, 0.028, 0.024], [0.98, 0.52, 0.14, 1.0], mass=0.28, friction=[0.32, 0.005, 0.001])
        _add_box(obj, "cube_accent", [0.0, 0.0, 0.0245], [0.020, 0.020, 0.001], [1.0, 0.82, 0.55, 1.0], visual_only=True)

    elif task == "slide_shoot":
        # Air-hockey rink visual markings
        _add_box(wb, "rink_reach_line", [0.54, 0.0, 0.001], [0.003, 0.30, 0.001], [0.98, 0.78, 0.15, 0.85], visual_only=True)
        _add_box(wb, "rink_center_x", [0.54, 0.0, 0.001], [0.28, 0.002, 0.001], [0.40, 0.52, 0.68, 0.45], visual_only=True)

        goal = wb.add_body(name="goal_marker", pos=[0.72, 0.0, 0.002])
        _add_cyl(goal, "goal_zone", [0.0, 0.0, 0.0], 0.058, 0.002, [0.12, 0.92, 0.48, 0.55], visual_only=True)
        _add_cyl(goal, "goal_bullseye", [0.0, 0.0, 0.001], 0.024, 0.002, [0.75, 1.0, 0.85, 0.75], visual_only=True)

        obj = wb.add_body(name="target_obj", pos=[0.40, 0.0, 0.019])
        obj.add_joint(name="obj_free", type=mujoco.mjtJoint.mjJNT_FREE)
        _add_cyl(obj, "puck_geom", [0.0, 0.0, 0.0], 0.032, 0.018, [0.08, 0.82, 0.96, 1.0], mass=0.18, friction=[0.055, 0.002, 0.0005], solref=[0.01, 0.5])
        _add_cyl(obj, "puck_ring", [0.0, 0.0, 0.0185], 0.022, 0.001, [0.92, 0.98, 1.0, 1.0], visual_only=True)

    elif task == "clear_push":
        goal = wb.add_body(name="goal_marker", pos=[0.54, 0.08, 0.002])
        _add_cyl(goal, "goal_zone", [0.0, 0.0, 0.0], 0.050, 0.002, [0.12, 0.92, 0.48, 0.50], visual_only=True)
        _add_cyl(goal, "goal_inner", [0.0, 0.0, 0.001], 0.024, 0.002, [0.65, 1.0, 0.80, 0.70], visual_only=True)

        obj = wb.add_body(name="target_obj", pos=[0.42, -0.10, 0.025])
        obj.add_joint(name="obj_free", type=mujoco.mjtJoint.mjJNT_FREE)
        _add_box(obj, "target_cube", [0.0, 0.0, 0.0], [0.026, 0.026, 0.024], [0.10, 0.72, 0.98, 1.0], mass=0.25, friction=[0.32, 0.005, 0.001])
        _add_box(obj, "target_top", [0.0, 0.0, 0.0245], [0.018, 0.018, 0.001], [0.85, 0.96, 1.0, 1.0], visual_only=True)

        blk = wb.add_body(name="blocker_obj", pos=[0.50, 0.03, 0.029])
        blk.add_joint(name="blocker_free", type=mujoco.mjtJoint.mjJNT_FREE)
        _add_box(blk, "blocker_cube", [0.0, 0.0, 0.0], [0.032, 0.032, 0.028], [0.96, 0.72, 0.12, 1.0], mass=0.45, friction=[0.35, 0.005, 0.001])
        _add_box(blk, "blocker_stripe", [0.0, 0.0, 0.0285], [0.028, 0.007, 0.001], [0.15, 0.15, 0.18, 1.0], visual_only=True)
    else:
        raise ValueError(f"Unknown task: {task}")

    return spec.compile()
