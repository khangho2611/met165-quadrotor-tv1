"""Single source of truth for the 354mm True-X CFRP Quadrotor SolidWorks 2025 project.

All linear dimensions in this module are stored in millimeters (mm) unless
explicitly suffixed with ``_M`` (meters) or ``_KG_M3`` (density).
Convert to SolidWorks API units (meters) explicitly using ``MM = 0.001``.

Coordinate Frame Convention:
  - Body FLU (simulation / robotics):
      +X : Forward (nose)
      +Y : Left
      +Z : Up (opposite gravity)
      Origin (0, 0, 0) : Top face center of 01_bottom_plate (base_link_frame).
  - SolidWorks Assembly Upright Frame (Y-Up, Floor = Top Plane XZ):
      +X_sw = +X_flu (Forward)
      +Y_sw = +Z_flu (Up)
      +Z_sw = -Y_flu (Right)
      Rotated via R_FLU_TO_SW = Rx(-90 deg) so the quadrotor stands upright
      on its landing skids in SolidWorks Isometric / Front / Top / Right views.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

# ==============================================================================
# 1. UNIT CONVERSION & WORKSPACE PATHS
# ==============================================================================
MM: float = 0.001
INCH_TO_MM: float = 25.4

CAD_ROOT: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = CAD_ROOT.parent

PARTS_DIR: Path = CAD_ROOT / "parts"
ASSEMBLY_DIR: Path = CAD_ROOT / "assembly"
DRAWINGS_DIR: Path = CAD_ROOT / "drawings"
OUTPUT_DIR: Path = CAD_ROOT / "output"
STEP_DIR: Path = OUTPUT_DIR / "step"
STL_DIR: Path = OUTPUT_DIR / "stl"
SW_PDF_DIR: Path = OUTPUT_DIR / "sw_drawings_pdf"
SW_SCREENSHOTS_DIR: Path = OUTPUT_DIR / "sw_screenshots"
ISO_PNG_DIR: Path = OUTPUT_DIR / "isometric_png"

ASSEMBLY_NAME: str = "Quadrotor_Frame_354"
ASSEMBLY_PATH: Path = ASSEMBLY_DIR / f"{ASSEMBLY_NAME}.SLDASM"
MASS_PROPERTIES_JSON: Path = OUTPUT_DIR / "mass_properties.json"
MJCF_EXPORT_PATH: Path = OUTPUT_DIR / "quadrotor_cad_exported.xml"

# SolidWorks 2025 verified paths
SW_TEMPLATES: Dict[str, str] = {
    "part": r"C:\ProgramData\SOLIDWORKS\SOLIDWORKS 2025\templates\Part.PRTDOT",
    "assembly": r"C:\ProgramData\SOLIDWORKS\SOLIDWORKS 2025\templates\Assembly.ASMDOT",
    "drawing": r"C:\ProgramData\SOLIDWORKS\SOLIDWORKS 2025\templates\Drawing.DRWDOT",
    "sheet_a3": r"C:\ProgramData\SOLIDWORKS\SOLIDWORKS 2025\lang\english\sheetformat\a3 - iso.slddrt",
    "sheet_a4": r"C:\ProgramData\SOLIDWORKS\SOLIDWORKS 2025\lang\english\sheetformat\a4 - iso.slddrt",
}

SW_PROGIDS: Tuple[str, ...] = (
    "SldWorks.Application.33",
    "SldWorks.Application",
)

# ==============================================================================
# 2. MATERIALS & VISUAL APPEARANCE (RGB + SW MaterialPropertyValues 9-tuple)
# ==============================================================================
# Format: [R, G, B, Ambient, Diffuse, Specular, Shininess, Transparency, Emission]
MATERIALS: Dict[str, Dict[str, Any]] = {
    "CFRP": {
        "name": "Carbon Fiber Reinforced Polymer (CFRP)",
        "density_kg_m3": 1580.0,
        "sw_color": [0.42, 0.46, 0.52, 0.55, 0.85, 0.35, 0.35, 0.0, 0.0],
        "hex": "#6B7585",
    },
    "ALU_6061": {
        "name": "Aluminum 6061-T6",
        "density_kg_m3": 2700.0,
        "sw_color": [0.78, 0.81, 0.86, 0.50, 0.82, 0.65, 0.60, 0.0, 0.0],
        "hex": "#C7CFDB",
    },
    "PA12_CF": {
        "name": "Nylon PA12-CF (3D Printed)",
        "density_kg_m3": 1250.0,
        "sw_color": [0.50, 0.58, 0.68, 0.50, 0.82, 0.35, 0.35, 0.0, 0.0],
        "hex": "#8094AD",
    },
    "PAYLOAD_SIM": {
        "name": "Payload Box (300g Calibrated)",
        "density_kg_m3": 1250.0,  # 0.300 kg / (0.08 * 0.06 * 0.05 m^3)
        "sw_color": [0.92, 0.46, 0.14, 0.50, 0.85, 0.35, 0.40, 0.0, 0.0],
        "hex": "#EB7524",
    },
    "LIPO_BLUE": {
        "name": "6S LiPo Battery Pack (Mass-Calibrated)",
        "density_kg_m3": 2650.0,  # Calibrated dynamically in build_assembly.py so dry mass == 1.420 kg
        "sw_color": [0.18, 0.48, 0.88, 0.50, 0.85, 0.40, 0.40, 0.0, 0.0],
        "hex": "#2E7AE0",
    },
    "ESC_TEAL": {
        "name": "4-in-1 60A ESC PCB",
        "density_kg_m3": 1900.0,
        "sw_color": [0.12, 0.54, 0.42, 0.50, 0.85, 0.35, 0.35, 0.0, 0.0],
        "hex": "#1F8A6B",
    },
    "FC_CUBE_ORANGE": {
        "name": "Pixhawk Cube Orange+ Flight Controller",
        "density_kg_m3": 1800.0,
        "sw_color": [0.95, 0.40, 0.08, 0.50, 0.85, 0.45, 0.45, 0.0, 0.0],
        "hex": "#F26614",
    },
    "JETSON_GREEN": {
        "name": "NVIDIA Jetson Orin Nano + Heatsink",
        "density_kg_m3": 2100.0,
        "sw_color": [0.16, 0.60, 0.28, 0.50, 0.85, 0.40, 0.40, 0.0, 0.0],
        "hex": "#299947",
    },
    "GNSS_WHITE": {
        "name": "GNSS Mast & Antenna Dome",
        "density_kg_m3": 1400.0,
        "sw_color": [0.88, 0.90, 0.93, 0.55, 0.85, 0.40, 0.45, 0.0, 0.0],
        "hex": "#E0E6ED",
    },
    "MOTOR_COPPER": {
        "name": "2807 1300KV BLDC Motor",
        "density_kg_m3": 4200.0,
        "sw_color": [0.80, 0.52, 0.24, 0.50, 0.82, 0.65, 0.60, 0.0, 0.0],
        "hex": "#CC853D",
    },
    "PROP_SLATE": {
        "name": "7-inch 3-Blade Polycarbonate Propeller",
        "density_kg_m3": 1200.0,
        "sw_color": [0.30, 0.36, 0.44, 0.48, 0.82, 0.45, 0.45, 0.0, 0.0],
        "hex": "#4D5C70",
    },
}

# ==============================================================================
# 3. SYSTEM GEOMETRY & CLEARANCE PARAMETERS (mm)
# ==============================================================================
MOTOR_XY_MM: float = 125.0
ARM_MOTOR_RADIUS_MM: float = math.hypot(MOTOR_XY_MM, MOTOR_XY_MM)  # 176.7767 mm
WHEELBASE_DIAGONAL_MM: float = 2.0 * ARM_MOTOR_RADIUS_MM          # 353.5534 mm (~354 mm)
MOTOR_ADJACENT_SPACING_MM: float = 2.0 * MOTOR_XY_MM              # 250.0 mm

PROP_DIAMETER_IN: float = 7.0
PROP_DIAMETER_MM: float = PROP_DIAMETER_IN * INCH_TO_MM           # 177.8 mm
PROP_TIP_CLEARANCE_MM: float = MOTOR_ADJACENT_SPACING_MM - PROP_DIAMETER_MM  # 72.2 mm

# Vertical Z stack in FLU (mm)
Z_BOTTOM_PLATE_BOT: float = -2.0
Z_BOTTOM_PLATE_TOP: float = 0.0
Z_ARM_BOT: float = 0.0
Z_ARM_TOP: float = 5.0
Z_CLAMP_BOT: float = 5.0
Z_CLAMP_TOP: float = 7.0
Z_STANDOFF_BOT: float = 0.0
Z_STANDOFF_TOP: float = 40.0
Z_TOP_PLATE_BOT: float = 40.0
Z_TOP_PLATE_TOP: float = 42.0

Z_GROUND: float = -136.0
Z_SKID_CENTER: float = -125.0
Z_MOTOR_SITE: float = 20.0

PAYLOAD_CENTER_FLU_MM: Tuple[float, float, float] = (0.0, 0.0, -55.0)
PAYLOAD_SIZE_MM: Tuple[float, float, float] = (80.0, 60.0, 50.0)
PAYLOAD_GROUND_CLEARANCE_MM: float = (
    (PAYLOAD_CENTER_FLU_MM[2] - PAYLOAD_SIZE_MM[2] / 2.0) - Z_GROUND
)  # (-55 - 25) - (-136) = 56.0 mm

TARGET_DRY_MASS_KG: float = 1.42
TARGET_PAYLOAD_MASS_KG: float = 0.30
TARGET_FULL_MASS_KG: float = 1.72

# ==============================================================================
# 4. SHARED MOUNTING PATTERNS (mm)
# ==============================================================================
# Tapered octagon plate profile (shared by 01_bottom_plate and 02_top_plate)
PLATE_LENGTH_MM: float = 190.0       # X in [-95, +95]
PLATE_WAIST_WIDTH_MM: float = 86.0   # Y in [-43, +43] for X in [-55, +55]
PLATE_END_WIDTH_MM: float = 56.0     # Y in [-28, +28] at X = +/-95
PLATE_WAIST_HALF_X_MM: float = 55.0
PLATE_THICKNESS_MM: float = 2.0

PLATE_OCTAGON_VERTICES: List[Tuple[float, float]] = [
    (95.0, 28.0),
    (55.0, 43.0),
    (-55.0, 43.0),
    (-95.0, 28.0),
    (-95.0, -28.0),
    (-55.0, -43.0),
    (55.0, -43.0),
    (95.0, -28.0),
]

# 6 Standoff M3 mounting holes (shared between 01_bottom_plate and 02_top_plate)
STANDOFF_HOLE_DIA_MM: float = 3.2
STANDOFF_POSITIONS_MM: List[Tuple[float, float]] = [
    (85.0, 20.0),
    (85.0, -20.0),
    (0.0, 39.2),
    (0.0, -39.2),
    (-85.0, 20.0),
    (-85.0, -20.0),
]

# 8 Arm-clamp M3 holes (shared between 01_bottom_plate, 03_clamp_plate, and 4x 04_arm_cfrp)
ARM_CLAMP_HOLE_DIA_MM: float = 3.2
ARM_ROOT_HOLE_RADII_MM: Tuple[float, float] = (28.0, 40.0)
ARM_ANGLES_DEG: List[float] = [45.0, 135.0, -135.0, -45.0]  # FR/FL/RL/RR -> (+,+), (-,+), (-,-), (+,-)


def compute_arm_clamp_holes_xy() -> List[Tuple[float, float]]:
    holes: List[Tuple[float, float]] = []
    for ang_deg in ARM_ANGLES_DEG:
        rad = math.radians(ang_deg)
        c, s = math.cos(rad), math.sin(rad)
        for r in ARM_ROOT_HOLE_RADII_MM:
            holes.append((round(r * c, 4), round(r * s, 4)))
    return holes


ARM_CLAMP_HOLES_MM: List[Tuple[float, float]] = compute_arm_clamp_holes_xy()

# ==============================================================================
# 5. PART SPECIFICATIONS (11 PARTS)
# ==============================================================================
PART_SPECS: Dict[str, Dict[str, Any]] = {
    "01_bottom_plate": {
        "id": "01",
        "filename": "01_bottom_plate.SLDPRT",
        "title_vi": "Tấm đáy khung CFRP (Bottom Plate)",
        "material": "CFRP",
        "qty": 1,
        "thickness_mm": 2.0,
        "outer_vertices_mm": PLATE_OCTAGON_VERTICES,
        "bbox_mm": (190.0, 86.0, 2.0),
        "stack_holes_mm": [
            (15.25, 15.25, 3.2),
            (-15.25, 15.25, 3.2),
            (-15.25, -15.25, 3.2),
            (15.25, -15.25, 3.2),
        ],
        "strap_slots_mm": [
            # (cx, cy, length_x, width_y)
            (45.0, 26.0, 22.0, 4.0),
            (45.0, -26.0, 22.0, 4.0),
            (-45.0, 26.0, 22.0, 4.0),
            (-45.0, -26.0, 22.0, 4.0),
        ],
        "standoff_holes_mm": [(x, y, STANDOFF_HOLE_DIA_MM) for x, y in STANDOFF_POSITIONS_MM],
        "arm_clamp_holes_mm": [(x, y, ARM_CLAMP_HOLE_DIA_MM) for x, y in ARM_CLAMP_HOLES_MM],
    },
    "02_top_plate": {
        "id": "02",
        "filename": "02_top_plate.SLDPRT",
        "title_vi": "Tấm đỉnh khung CFRP (Top Plate)",
        "material": "CFRP",
        "qty": 1,
        "thickness_mm": 2.0,
        "outer_vertices_mm": PLATE_OCTAGON_VERTICES,
        "bbox_mm": (190.0, 86.0, 2.0),
        "standoff_holes_mm": [(x, y, STANDOFF_HOLE_DIA_MM) for x, y in STANDOFF_POSITIONS_MM],
        # FC 30.5x30.5 at X=+48mm
        "fc_holes_mm": [
            (48.0 + 15.25, 15.25, 3.2),
            (48.0 - 15.25, 15.25, 3.2),
            (48.0 - 15.25, -15.25, 3.2),
            (48.0 + 15.25, -15.25, 3.2),
        ],
        # Jetson/Pi 58x49 at X=-32mm
        "jetson_holes_mm": [
            (-32.0 + 29.0, 24.5, 2.8),
            (-32.0 - 29.0, 24.5, 2.8),
            (-32.0 - 29.0, -24.5, 2.8),
            (-32.0 + 29.0, -24.5, 2.8),
        ],
        # GNSS mast hole Ø12 at X=-82mm
        "gnss_hole_mm": (-82.0, 0.0, 12.0),
        # 4 triangular/trapezoidal truss cutouts
        "truss_cutouts_mm": [
            [(4.0, 7.0), (26.0, 7.0), (26.0, 28.0), (4.0, 31.0)],
            [(4.0, -7.0), (4.0, -31.0), (26.0, -28.0), (26.0, -7.0)],
            [(69.0, 5.0), (81.0, 5.0), (69.0, 21.0)],
            [(69.0, -5.0), (69.0, -21.0), (81.0, -5.0)],
        ],
    },
    "03_clamp_plate": {
        "id": "03",
        "filename": "03_clamp_plate.SLDPRT",
        "title_vi": "Tấm kẹp càng trung tâm CFRP (Clamp Plate)",
        "material": "CFRP",
        "qty": 1,
        "thickness_mm": 2.0,
        "size_mm": 72.0,
        "corner_chamfer_mm": 6.0,
        "outer_vertices_mm": [
            (36.0, 30.0),
            (30.0, 36.0),
            (-30.0, 36.0),
            (-36.0, 30.0),
            (-36.0, -30.0),
            (-30.0, -36.0),
            (30.0, -36.0),
            (36.0, -30.0),
        ],
        "bbox_mm": (72.0, 72.0, 2.0),
        "center_wire_hole_mm": (0.0, 0.0, 12.0),
        "arm_clamp_holes_mm": [(x, y, ARM_CLAMP_HOLE_DIA_MM) for x, y in ARM_CLAMP_HOLES_MM],
    },
    "04_arm_cfrp": {
        "id": "04",
        "filename": "04_arm_cfrp.SLDPRT",
        "title_vi": "Càng tay đòn CFRP 5mm (Arm)",
        "material": "CFRP",
        "qty": 4,
        "thickness_mm": 5.0,
        "root_x_mm": 14.0,
        "motor_x_mm": ARM_MOTOR_RADIUS_MM,        # 176.7767 mm
        "root_width_mm": 18.0,
        "tip_width_mm": 14.0,
        "motor_pad_dia_mm": 34.0,
        "motor_pad_radius_mm": 17.0,
        # Exact tangent-circle join X: 176.7767 - sqrt(17^2 - 7^2) = 161.2848 mm
        "pad_join_x_mm": ARM_MOTOR_RADIUS_MM - math.sqrt(17.0 ** 2 - 7.0 ** 2),
        "bbox_mm": (
            (ARM_MOTOR_RADIUS_MM + 17.0) - 14.0,  # 179.7767 mm
            34.0,
            5.0,
        ),
        "motor_shaft_hole_mm": (ARM_MOTOR_RADIUS_MM, 0.0, 8.0),
        "motor_mount_holes_mm": [
            (ARM_MOTOR_RADIUS_MM + 9.5, 9.5, 3.2),
            (ARM_MOTOR_RADIUS_MM - 9.5, 9.5, 3.2),
            (ARM_MOTOR_RADIUS_MM - 9.5, -9.5, 3.2),
            (ARM_MOTOR_RADIUS_MM + 9.5, -9.5, 3.2),
        ],
        "root_clamp_holes_mm": [
            (ARM_ROOT_HOLE_RADII_MM[0], 0.0, 3.2),
            (ARM_ROOT_HOLE_RADII_MM[1], 0.0, 3.2),
        ],
    },
    "05_standoff_m3x40": {
        "id": "05",
        "filename": "05_standoff_m3x40.SLDPRT",
        "title_vi": "Trụ nối lục giác Alu M3x40 (Standoff)",
        "material": "ALU_6061",
        "qty": 6,
        "across_flats_mm": 6.0,
        "circumradius_mm": 6.0 / math.sqrt(3.0),  # 3.4641 mm
        "length_mm": 40.0,
        "bore_dia_mm": 3.2,
        # Hex corners: flats parallel to X (Y = +/-3.0)
        "bbox_mm": (2.0 * (6.0 / math.sqrt(3.0)), 6.0, 40.0),
    },
    "06_landing_skid_tube": {
        "id": "06",
        "filename": "06_landing_skid_tube.SLDPRT",
        "title_vi": "Ống càng đáp ngang CFRP Ø14xØ12x290 (Skid Tube)",
        "material": "CFRP",
        "qty": 2,
        "od_mm": 14.0,
        "id_mm": 12.0,
        "length_mm": 290.0,
        # Built along Z in part coords, rotated to X in assembly
        "bbox_mm": (14.0, 14.0, 290.0),
    },
    "07_landing_leg_strut": {
        "id": "07",
        "filename": "07_landing_leg_strut.SLDPRT",
        "title_vi": "Ống chân đáp xiên CFRP Ø12xØ10 (Leg Strut V2)",
        "material": "CFRP",
        "qty": 4,
        "od_mm": 12.0,
        "id_mm": 10.0,
        "length_mm": 116.1,  # Recomputed from upper socket seat r=12.0 to lower hub seat r=11.5
        "bbox_mm": (12.0, 12.0, 116.1),
    },
    "08_landing_t_clamp": {
        "id": "08",
        "filename": "08_landing_t_clamp.SLDPRT",
        "title_vi": "Khối kẹp chữ T xoay đúng góc chân đáp (T-Clamp V2)",
        "material": "PA12_CF",
        "qty": 4,
        # Cylindrical hub OD22/ID14 (r in [7,11]) coaxial with skid + strut collar OD18/ID12 (y in [10,26])
        "hub_od_mm": 22.0,
        "depth_y_mm": 22.0,
        "skid_bore_dia_mm": 14.0,
        "strut_bore_dia_mm": 12.0,
        "collar_od_mm": 18.0,
        "collar_start_y_mm": 10.0,
        "collar_height_mm": 16.0,
        "bbox_mm": (22.0, 37.0, 22.0),
    },
    "18_landing_upper_socket": {
        "id": "18",
        "filename": "18_landing_upper_socket.SLDPRT",
        "title_vi": "Đế ngàm nghiêng bắt chân đáp dưới tấm đáy (Upper Leg Block V2)",
        "material": "PA12_CF",
        "qty": 4,
        # Built in local FLU coords centered at upper pivot (0,0,0 = Z_flu=-2.0) for +Y side:
        # Extruded X in [-9.5, +9.5] (19 mm wide, covers M3 standoff at X=+/-85 & collar R=9)
        "width_x_mm": 19.0,
        "y_in_mm": -6.0,
        "y_out_mm": 14.604,
        "bbox_mm": (19.0, 20.604, 16.838),
    },
    "19_landing_upper_collar": {
        "id": "19",
        "filename": "19_landing_upper_collar.SLDPRT",
        "title_vi": "Cổ kẹp ống chân đáp trên (Upper Leg Collar V2)",
        "material": "PA12_CF",
        "qty": 4,
        "od_mm": 18.0,
        "id_mm": 12.0,
        "length_mm": 14.0,
        "bbox_mm": (18.0, 18.0, 14.0),
    },
    "09_payload_rail_bracket": {
        "id": "09",
        "filename": "09_payload_rail_bracket.SLDPRT",
        "title_vi": "Thanh ray kép & ngàm kẹp tải trọng chính giữa (Payload Rail Bracket V3)",
        "material": "PA12_CF",
        "qty": 1,
        # V3 symmetric centered rail layout directly in FLU alignment:
        # Dual Ø8x150 rails along X (X in [-75, +75]) at Y = -14, +14 mm, Z = -10 mm
        "rail_dia_mm": 8.0,
        "rail_length_mm": 150.0,
        "rail_x_range_mm": (-75.0, 75.0),
        "rail_y_positions_mm": (-14.0, 14.0),
        "rail_z_center_mm": -10.0,
        # Hanger blocks at X = -68, +68 centered at Y=0 connecting Z=-14 up to Z=-2
        "hanger_x_positions_mm": (-68.0, 68.0),
        "hanger_y_center_mm": 0.0,
        "hanger_size_mm": (10.0, 38.0, 12.0),  # Y in [-19, +19], Z in [-14, -2]
        # Centered quick-release carriage at (0, 0, -20) spanning Z in [-30, -10]
        "bracket_center_mm": (0.0, 0.0, -20.0),
        "bracket_size_mm": (44.0, 38.0, 20.0),
        "bbox_mm": (150.0, 38.0, 28.0),
    },
    "10_payload_box_300g": {
        "id": "10",
        "filename": "10_payload_box_300g.SLDPRT",
        "title_vi": "Khối tải trọng thử nghiệm 300g (Payload Box)",
        "material": "PAYLOAD_SIM",
        "qty": 1,
        "size_mm": PAYLOAD_SIZE_MM,  # 80 x 60 x 50 mm
        "mass_kg": TARGET_PAYLOAD_MASS_KG,
        "bbox_mm": PAYLOAD_SIZE_MM,
    },
    "11_lipo_battery_6s": {
        "id": "11",
        "filename": "11_lipo_battery_6s.SLDPRT",
        "title_vi": "Pin LiPo 6S 4500mAh (Battery Pack)",
        "material": "LIPO_BLUE",
        "qty": 1,
        "size_mm": (136.0, 46.0, 24.0),
        "bbox_mm": (136.0, 46.0, 24.0),
    },
    "12_esc_4in1": {
        "id": "12",
        "filename": "12_esc_4in1.SLDPRT",
        "title_vi": "Mạch điều tốc ESC 4-in-1 60A",
        "material": "ESC_TEAL",
        "qty": 1,
        "size_mm": (38.0, 38.0, 5.0),
        "mount_holes_mm": [
            (15.25, 15.25, 3.2),
            (-15.25, 15.25, 3.2),
            (-15.25, -15.25, 3.2),
            (15.25, -15.25, 3.2),
        ],
        "bbox_mm": (38.0, 38.0, 5.0),
    },
    "13_fc_pixhawk_cube": {
        "id": "13",
        "filename": "13_fc_pixhawk_cube.SLDPRT",
        "title_vi": "Bộ điều khiển bay Pixhawk Cube Orange+ (FC)",
        "material": "FC_CUBE_ORANGE",
        "qty": 1,
        "carrier_size_mm": (54.0, 42.0, 6.0),
        "cube_size_mm": (38.0, 38.0, 10.0),
        "bbox_mm": (54.0, 42.0, 16.0),
    },
    "14_jetson_orin_nano": {
        "id": "14",
        "filename": "14_jetson_orin_nano.SLDPRT",
        "title_vi": "Máy tính nhúng NVIDIA Jetson Orin Nano",
        "material": "JETSON_GREEN",
        "qty": 1,
        "pcb_size_mm": (82.0, 68.0, 4.0),
        "heatsink_base_mm": (68.0, 54.0, 4.0),
        "fin_length_mm": 68.0,
        "fin_width_mm": 3.0,
        "fin_height_mm": 16.0,
        "fin_y_positions_mm": [-22.5, -13.5, -4.5, 4.5, 13.5, 22.5],
        "bbox_mm": (82.0, 68.0, 24.0),
    },
    "15_gnss_mast": {
        "id": "15",
        "filename": "15_gnss_mast.SLDPRT",
        "title_vi": "Cột ăng-ten GPS/GNSS M9N",
        "material": "GNSS_WHITE",
        "qty": 1,
        "foot_dia_mm": 16.0,
        "foot_h_mm": 4.0,
        "rod_dia_mm": 6.0,
        "rod_h_mm": 64.0,
        "puck_dia_mm": 44.0,
        "puck_h_mm": 12.0,
        "bbox_mm": (44.0, 44.0, 80.0),
    },
    "16_bldc_motor_2807": {
        "id": "16",
        "filename": "16_bldc_motor_2807.SLDPRT",
        "title_vi": "Động cơ BLDC 2807 1300KV",
        "material": "MOTOR_COPPER",
        "qty": 4,
        "bell_dia_mm": 33.0,
        "bell_h_mm": 14.0,
        "collar_dia_mm": 12.0,
        "collar_h_mm": 5.0,
        "shaft_dia_mm": 5.0,
        "shaft_h_mm": 8.0,
        "bbox_mm": (33.0, 33.0, 27.0),
    },
    "17_propeller_7in": {
        "id": "17",
        "filename": "17_propeller_7in.SLDPRT",
        "title_vi": "Cánh quạt 7 inch 3 lá (7040-3)",
        "material": "PROP_SLATE",
        "qty": 4,
        "hub_dia_mm": 14.0,
        "hub_h_mm": 6.0,
        "bore_dia_mm": 5.0,
        "blade_z_bot_mm": 1.5,
        "blade_thickness_mm": 2.5,
        "blade_angles_deg": [0.0, 120.0, 240.0],
        "blade_local_pts_mm": [
            (5.0, -7.0),
            (45.0, -7.5),
            (84.0, -4.5),
            (88.9, -2.0),
            (88.9, 2.0),
            (84.0, 4.5),
            (45.0, 7.5),
            (5.0, 7.0),
        ],
        # Exact bbox populated below after helper definition
        "bbox_mm": (140.2, 161.8, 6.0),
    },
}

ELECTRONICS_PART_KEYS: Tuple[str, ...] = (
    "11_lipo_battery_6s",
    "12_esc_4in1",
    "13_fc_pixhawk_cube",
    "14_jetson_orin_nano",
    "15_gnss_mast",
    "16_bldc_motor_2807",
    "17_propeller_7in",
)

# ==============================================================================
# 6. ASSEMBLY PLACEMENTS IN BODY FLU FRAME (mm, deg)
# ==============================================================================
# Landing leg kinematic geometry V2 (exact socket seats, zero interference):
# Upper pivot at (+/-92.0, +/-22.0, -2.0) under 01_bottom_plate
# Skid center at (X, +/-88.0, -125.0); X clearance to rail/nominal payload = 11.0 mm
LEG_X_MM: float = 92.0
LEG_TOP_Y_MM: float = 22.0
LEG_TOP_Z_MM: float = -2.0
SKID_Y_MM: float = 88.0
LEG_DZ_MM: float = LEG_TOP_Z_MM - Z_SKID_CENTER                      # 123.0 mm
LEG_DY_MM: float = SKID_Y_MM - LEG_TOP_Y_MM                          # 66.0 mm
LEG_AXIS_LEN_MM: float = math.hypot(LEG_DY_MM, LEG_DZ_MM)            # 139.5887 mm
LEG_SPLAY_DEG: float = math.degrees(math.atan2(LEG_DY_MM, LEG_DZ_MM))  # 28.217 deg
LEG_TOP_STOP_MM: float = 12.0   # Strut seats at r=12.0 from upper pivot (rim Z_max=-9.74 < -2.0)
LEG_BOT_STOP_MM: float = 11.5   # Strut seats at r=11.5 from skid axis (0.5mm off hub, 4.5mm off skid OD)
LEG_STRUT_LENGTH_MM: float = round(LEG_AXIS_LEN_MM - LEG_TOP_STOP_MM - LEG_BOT_STOP_MM, 1)  # 116.1 mm
PART_SPECS["07_landing_leg_strut"]["length_mm"] = LEG_STRUT_LENGTH_MM
PART_SPECS["07_landing_leg_strut"]["bbox_mm"] = (12.0, 12.0, LEG_STRUT_LENGTH_MM)


def _rot_x(deg: float) -> List[List[float]]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]


def _rot_y(deg: float) -> List[List[float]]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


def _rot_z(deg: float) -> List[List[float]]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def _matmul3(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def _matvec3(m: List[List[float]], v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


# Rotation aligning Body FLU (+Z up) into SolidWorks upright Y-up (Top Plane = floor)
R_FLU_TO_SW: List[List[float]] = _rot_x(-90.0)
R_SW_TO_FLU: List[List[float]] = _rot_x(90.0)


def _compute_prop_bbox_mm() -> Tuple[float, float, float]:
    spec = PART_SPECS["17_propeller_7in"]
    pts: List[Tuple[float, float]] = []
    for ang in spec["blade_angles_deg"]:
        rad = math.radians(ang)
        c, s = math.cos(rad), math.sin(rad)
        for lx, ly in spec["blade_local_pts_mm"]:
            pts.append((lx * c - ly * s, lx * s + ly * c))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (round(max(xs) - min(xs), 4), round(max(ys) - min(ys), 4), float(spec["hub_h_mm"]))


PART_SPECS["17_propeller_7in"]["bbox_mm"] = _compute_prop_bbox_mm()


def sw_transform_array(rot3: List[List[float]], tx_mm: float, ty_mm: float, tz_mm: float) -> List[float]:
    """Build SolidWorks MathTransform 16-double array (row-major 3x3 rot + trans in meters)."""
    return [
        float(rot3[0][0]), float(rot3[1][0]), float(rot3[2][0]),
        float(rot3[0][1]), float(rot3[1][1]), float(rot3[2][1]),
        float(rot3[0][2]), float(rot3[1][2]), float(rot3[2][2]),
        tx_mm * MM, ty_mm * MM, tz_mm * MM,
        1.0, 0.0, 0.0, 0.0,
    ]


def sw_transform_array_upright(
    rot3_flu: List[List[float]],
    tx_flu_mm: float,
    ty_flu_mm: float,
    tz_flu_mm: float,
) -> List[float]:
    """Convert FLU placement into SolidWorks Y-up upright assembly coordinates."""
    rot_sw = _matmul3(R_FLU_TO_SW, rot3_flu)
    tx_sw, ty_sw, tz_sw = _matvec3(R_FLU_TO_SW, (tx_flu_mm, ty_flu_mm, tz_flu_mm))
    return sw_transform_array(rot_sw, tx_sw, ty_sw, tz_sw)


def build_assembly_instances() -> List[Dict[str, Any]]:
    """Return all component instances with upright SolidWorks Y-up Transform2 arrays."""
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    instances: List[Dict[str, Any]] = []

    # 1. Bottom plate (Z_flu in [-2, 0])
    instances.append({
        "instance_name": "01_bottom_plate-1",
        "part_key": "01_bottom_plate",
        "transform": sw_transform_array_upright(eye, 0.0, 0.0, Z_BOTTOM_PLATE_BOT),
        "config_bare": True,
        "config_full": True,
    })

    # 2. Top plate (Z_flu in [40, 42])
    instances.append({
        "instance_name": "02_top_plate-1",
        "part_key": "02_top_plate",
        "transform": sw_transform_array_upright(eye, 0.0, 0.0, Z_TOP_PLATE_BOT),
        "config_bare": True,
        "config_full": True,
    })

    # 3. Clamp plate (Z_flu in [5, 7])
    instances.append({
        "instance_name": "03_clamp_plate-1",
        "part_key": "03_clamp_plate",
        "transform": sw_transform_array_upright(eye, 0.0, 0.0, Z_CLAMP_BOT),
        "config_bare": True,
        "config_full": True,
    })

    # 4. 4x CFRP arms (Z_flu in [0, 5])
    for idx, ang in enumerate(ARM_ANGLES_DEG, start=1):
        instances.append({
            "instance_name": f"04_arm_cfrp-{idx}",
            "part_key": "04_arm_cfrp",
            "transform": sw_transform_array_upright(_rot_z(ang), 0.0, 0.0, Z_ARM_BOT),
            "config_bare": True,
            "config_full": True,
        })

    # 5. 6x Standoffs (Z_flu in [0, 40])
    for idx, (sx, sy) in enumerate(STANDOFF_POSITIONS_MM, start=1):
        instances.append({
            "instance_name": f"05_standoff_m3x40-{idx}",
            "part_key": "05_standoff_m3x40",
            "transform": sw_transform_array_upright(eye, sx, sy, Z_STANDOFF_BOT),
            "config_bare": True,
            "config_full": True,
        })

    # 6. 2x Landing skid tubes (X_flu in [-145, +145], Z_flu = -125)
    rot_skid = _rot_y(90.0)
    for idx, sy in enumerate((SKID_Y_MM, -SKID_Y_MM), start=1):
        instances.append({
            "instance_name": f"06_landing_skid_tube-{idx}",
            "part_key": "06_landing_skid_tube",
            "transform": sw_transform_array_upright(rot_skid, -145.0, sy, Z_SKID_CENTER),
            "config_bare": True,
            "config_full": True,
        })

    # 7. 4x Landing leg struts (seated between r=12.0 upper socket and r=11.5 lower T-clamp)
    splay_rad = math.radians(LEG_SPLAY_DEG)
    leg_idx = 0
    for lx in (LEG_X_MM, -LEG_X_MM):
        for side_sign in (1.0, -1.0):
            leg_idx += 1
            theta = -(180.0 - LEG_SPLAY_DEG) if side_sign > 0 else (180.0 - LEG_SPLAY_DEG)
            uy = side_sign * math.sin(splay_rad)
            uz = -math.cos(splay_rad)
            instances.append({
                "instance_name": f"07_landing_leg_strut-{leg_idx}",
                "part_key": "07_landing_leg_strut",
                "transform": sw_transform_array_upright(
                    _rot_x(theta),
                    lx,
                    side_sign * LEG_TOP_Y_MM + LEG_TOP_STOP_MM * uy,
                    LEG_TOP_Z_MM + LEG_TOP_STOP_MM * uz,
                ),
                "config_bare": True,
                "config_full": True,
            })

    # 8. 4x Landing T-clamps (rotated about skid X axis by +/-LEG_SPLAY_DEG to align bore!)
    rot_tclamp_base = _matmul3(_rot_z(90.0), _rot_x(90.0))
    clamp_idx = 0
    for lx in (LEG_X_MM, -LEG_X_MM):
        for side_sign in (1.0, -1.0):
            clamp_idx += 1
            rot_tclamp = _matmul3(_rot_x(side_sign * LEG_SPLAY_DEG), rot_tclamp_base)
            instances.append({
                "instance_name": f"08_landing_t_clamp-{clamp_idx}",
                "part_key": "08_landing_t_clamp",
                "transform": sw_transform_array_upright(
                    rot_tclamp,
                    lx,
                    side_sign * SKID_Y_MM,
                    Z_SKID_CENTER,
                ),
                "config_bare": True,
                "config_full": True,
            })

    # 18. 4x Upper angled mounting blocks (flat top flush at Z_flu=-2.0, angled bottom at r=12.0)
    sock_idx = 0
    for lx in (LEG_X_MM, -LEG_X_MM):
        for side_sign in (1.0, -1.0):
            sock_idx += 1
            rot_blk = eye if side_sign > 0 else _rot_z(180.0)
            instances.append({
                "instance_name": f"18_landing_upper_socket-{sock_idx}",
                "part_key": "18_landing_upper_socket",
                "transform": sw_transform_array_upright(
                    rot_blk,
                    lx,
                    side_sign * LEG_TOP_Y_MM,
                    LEG_TOP_Z_MM,
                ),
                "config_bare": True,
                "config_full": True,
            })

    # 19. 4x Upper hollow collars (coaxial with struts from r=12.0 to r=26.0, flush on block face)
    col_idx = 0
    for lx in (LEG_X_MM, -LEG_X_MM):
        for side_sign in (1.0, -1.0):
            col_idx += 1
            theta = -(180.0 - LEG_SPLAY_DEG) if side_sign > 0 else (180.0 - LEG_SPLAY_DEG)
            uy = side_sign * math.sin(splay_rad)
            uz = -math.cos(splay_rad)
            instances.append({
                "instance_name": f"19_landing_upper_collar-{col_idx}",
                "part_key": "19_landing_upper_collar",
                "transform": sw_transform_array_upright(
                    _rot_x(theta),
                    lx,
                    side_sign * LEG_TOP_Y_MM + LEG_TOP_STOP_MM * uy,
                    LEG_TOP_Z_MM + LEG_TOP_STOP_MM * uz,
                ),
                "config_bare": True,
                "config_full": True,
            })

    # 9. Payload rail bracket (Part built in FLU coords)
    instances.append({
        "instance_name": "09_payload_rail_bracket-1",
        "part_key": "09_payload_rail_bracket",
        "transform": sw_transform_array_upright(eye, 0.0, 0.0, 0.0),
        "config_bare": True,
        "config_full": True,
    })

    # 10. Payload box 300g (Part built Z in [0, 50], placed at (+35, -20, -80) -> center at (+35, -20, -55))
    instances.append({
        "instance_name": "10_payload_box_300g-1",
        "part_key": "10_payload_box_300g",
        "transform": sw_transform_array_upright(
            eye,
            PAYLOAD_CENTER_FLU_MM[0],
            PAYLOAD_CENTER_FLU_MM[1],
            PAYLOAD_CENTER_FLU_MM[2] - PAYLOAD_SIZE_MM[2] / 2.0,
        ),
        "config_bare": True,
        "config_full": True,
    })

    # 11. 6S LiPo battery inside 40mm bay (X=+4, Y=0, Z_flu in [14, 38])
    instances.append({
        "instance_name": "11_lipo_battery_6s-1",
        "part_key": "11_lipo_battery_6s",
        "transform": sw_transform_array_upright(eye, 4.0, 0.0, 14.0),
        "config_bare": False,
        "config_full": True,
    })

    # 12. 4-in-1 ESC on clamp plate stack (X=0, Y=0, Z_flu in [7.5, 12.5])
    instances.append({
        "instance_name": "12_esc_4in1-1",
        "part_key": "12_esc_4in1",
        "transform": sw_transform_array_upright(eye, 0.0, 0.0, 7.5),
        "config_bare": False,
        "config_full": True,
    })

    # 13. Cube Orange+ FC on top plate front (X=+48, Y=0, Z_flu in [42, 58])
    instances.append({
        "instance_name": "13_fc_pixhawk_cube-1",
        "part_key": "13_fc_pixhawk_cube",
        "transform": sw_transform_array_upright(eye, 48.0, 0.0, Z_TOP_PLATE_TOP),
        "config_bare": False,
        "config_full": True,
    })

    # 14. Jetson Orin Nano + heatsink on top plate rear (X=-28, Y=0, Z_flu in [42, 66])
    instances.append({
        "instance_name": "14_jetson_orin_nano-1",
        "part_key": "14_jetson_orin_nano",
        "transform": sw_transform_array_upright(eye, -28.0, 0.0, Z_TOP_PLATE_TOP),
        "config_bare": False,
        "config_full": True,
    })

    # 15. GNSS mast & dome on tail (X=-82, Y=0, Z_flu in [42, 122])
    instances.append({
        "instance_name": "15_gnss_mast-1",
        "part_key": "15_gnss_mast",
        "transform": sw_transform_array_upright(eye, -82.0, 0.0, Z_TOP_PLATE_TOP),
        "config_bare": False,
        "config_full": True,
    })

    # 16. 4x BLDC 2807 Motors at (+/-125, +/-125, Z_flu=5..32)
    motor_xy_order = [
        (MOTOR_XY_MM, -MOTOR_XY_MM),   # motor_0 FR
        (-MOTOR_XY_MM, MOTOR_XY_MM),   # motor_1 RL
        (MOTOR_XY_MM, MOTOR_XY_MM),    # motor_2 FL
        (-MOTOR_XY_MM, -MOTOR_XY_MM),  # motor_3 RR
    ]
    for idx, (mx, my) in enumerate(motor_xy_order, start=1):
        instances.append({
            "instance_name": f"16_bldc_motor_2807-{idx}",
            "part_key": "16_bldc_motor_2807",
            "transform": sw_transform_array_upright(eye, mx, my, Z_ARM_TOP),
            "config_bare": False,
            "config_full": True,
        })

    # 17. 4x 7-inch 3-blade Propellers at (+/-125, +/-125, Z_flu=24..30)
    prop_phases = [15.0, 45.0, 75.0, 105.0]
    for idx, ((mx, my), phi) in enumerate(zip(motor_xy_order, prop_phases), start=1):
        instances.append({
            "instance_name": f"17_propeller_7in-{idx}",
            "part_key": "17_propeller_7in",
            "transform": sw_transform_array_upright(_rot_z(phi), mx, my, Z_ARM_TOP + 19.0),
            "config_bare": False,
            "config_full": True,
        })

    return instances


ASSEMBLY_INSTANCES: List[Dict[str, Any]] = build_assembly_instances()

# Drawings to generate in SolidWorks (.SLDDRW + .PDF)
SW_DRAWING_TARGETS: List[Dict[str, Any]] = [
    {"key": "01_bottom_plate", "type": "part", "sheet": "sheet_a4", "scale": (1, 2)},
    {"key": "02_top_plate", "type": "part", "sheet": "sheet_a4", "scale": (1, 2)},
    {"key": "04_arm_cfrp", "type": "part", "sheet": "sheet_a4", "scale": (1, 2)},
    {"key": "10_payload_box_300g", "type": "part", "sheet": "sheet_a4", "scale": (1, 1)},
    {"key": ASSEMBLY_NAME, "type": "assembly", "sheet": "sheet_a3", "scale": (1, 3)},
]
