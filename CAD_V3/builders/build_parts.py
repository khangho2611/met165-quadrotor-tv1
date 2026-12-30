"""Build all 11 parametric SolidWorks 2025 parts (.SLDPRT) from params.py."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import params
import sw_utils
from params import MM


def _sketch_polygon_mm(skmgr: Any, pts_mm: Sequence[Tuple[float, float]]) -> None:
    """Create a closed polygon loop in the active Front-Plane sketch (units: mm)."""
    n = len(pts_mm)
    for i in range(n):
        x1, y1 = pts_mm[i]
        x2, y2 = pts_mm[(i + 1) % n]
        seg = skmgr.CreateLine(x1 * MM, y1 * MM, 0.0, x2 * MM, y2 * MM, 0.0)
        if seg is None:
            raise RuntimeError(f"CreateLine returned None for ({x1},{y1})->({x2},{y2})")


def _sketch_rect_mm(skmgr: Any, cx_mm: float, cy_mm: float, lx_mm: float, ly_mm: float) -> None:
    """Create an axis-aligned closed rectangle centered at (cx_mm, cy_mm)."""
    hx, hy = lx_mm * 0.5, ly_mm * 0.5
    pts = [
        (cx_mm - hx, cy_mm - hy),
        (cx_mm + hx, cy_mm - hy),
        (cx_mm + hx, cy_mm + hy),
        (cx_mm - hx, cy_mm + hy),
    ]
    _sketch_polygon_mm(skmgr, pts)


def _sketch_circle_mm(skmgr: Any, cx_mm: float, cy_mm: float, dia_mm: float) -> None:
    """Create a circle at (cx_mm, cy_mm) with given diameter (mm)."""
    r_m = (dia_mm * 0.5) * MM
    cx_m = cx_mm * MM
    cy_m = cy_mm * MM
    circ = skmgr.CreateCircleByRadius(cx_m, cy_m, 0.0, r_m)
    if circ is None:
        circ = skmgr.CreateCircle(cx_m, cy_m, 0.0, cx_m + r_m, cy_m, 0.0)
    if circ is None:
        raise RuntimeError(f"CreateCircle failed at ({cx_mm}, {cy_mm}) D={dia_mm}")


def _begin_sketch_on_plane(doc: Any, plane_en: str = "Front Plane", plane_cn: str = "前视基准面") -> Any:
    sw_utils.safe_select_plane(doc, plane_en, plane_cn)
    skmgr = doc.SketchManager
    skmgr.InsertSketch(True)
    skmgr.AddToDB = True
    skmgr.DisplayWhenAdded = False
    return skmgr


def _begin_sketch_on_offset_plane(
    doc: Any,
    base_en: str,
    base_cn: str,
    offset_mm: float,
) -> Any:
    plane_feat = sw_utils.create_offset_plane(doc, base_en, base_cn, offset_mm * MM)
    if plane_feat is not None:
        doc.ClearSelection2(True)
        if not plane_feat.Select2(False, 0):
            raise RuntimeError(f"Could not select newly created offset plane at {offset_mm} mm")
    skmgr = doc.SketchManager
    skmgr.InsertSketch(True)
    skmgr.AddToDB = True
    skmgr.DisplayWhenAdded = False
    return skmgr


def _end_sketch(skmgr: Any) -> None:
    try:
        skmgr.DisplayWhenAdded = True
        skmgr.AddToDB = False
    finally:
        skmgr.InsertSketch(True)


def _assert_part_war(
    doc: Any,
    expected_bbox_mm: Tuple[float, float, float],
    min_bodies: int = 1,
    tol_mm: float = 0.5,
) -> Dict[str, Any]:
    """Assert solid body count, bounding box dimensions, and positive volume."""
    body_count = sw_utils.get_body_count(doc)
    if body_count < min_bodies:
        raise RuntimeError(f"W-A-R body count failed: {body_count} < {min_bodies}")

    bbox_m = sw_utils.get_part_bbox_m(doc)
    dims_mm = (
        (bbox_m[3] - bbox_m[0]) / MM,
        (bbox_m[4] - bbox_m[1]) / MM,
        (bbox_m[5] - bbox_m[2]) / MM,
    )
    for axis, got, exp in zip(("X", "Y", "Z"), dims_mm, expected_bbox_mm):
        if abs(got - exp) > tol_mm:
            raise RuntimeError(
                f"W-A-R bbox {axis} mismatch: got {got:.3f} mm, expected {exp:.3f} mm (tol {tol_mm})"
            )

    mp = sw_utils.get_doc_mass_props(doc)
    if mp["volume_m3"] <= 0.0 or mp["mass_kg"] <= 0.0:
        raise RuntimeError(f"W-A-R invalid mass/volume: {mp}")

    return {
        "feature_count": int(sw_utils.get_com_member(doc, "GetFeatureCount")),
        "body_count": body_count,
        "bbox_m": list(bbox_m),
        "dims_mm": [round(v, 4) for v in dims_mm],
        **mp,
    }


def _finalize_part(
    sw_app: Any,
    doc: Any,
    spec: Dict[str, Any],
    min_bodies: int = 1,
) -> Dict[str, Any]:
    mat = params.MATERIALS[spec["material"]]
    sw_utils.set_part_material_and_density(doc, mat["density_kg_m3"], mat["sw_color"])
    try:
        doc.ShowNamedView2("*Isometric", -1)
        sw_utils.get_com_member(doc, "ViewZoomtofit2")
    except Exception:
        pass
    info = _assert_part_war(doc, spec["bbox_mm"], min_bodies=min_bodies)
    out_path = params.PARTS_DIR / spec["filename"]
    sw_utils.safe_save_as(doc, out_path)
    info["file"] = str(out_path)
    info["material"] = mat["name"]
    info["density_kg_m3"] = mat["density_kg_m3"]
    return info


def build_01_bottom_plate(sw_app: Any) -> Dict[str, Any]:
    spec = params.PART_SPECS["01_bottom_plate"]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        skmgr = _begin_sketch_on_plane(doc)
        try:
            _sketch_polygon_mm(skmgr, spec["outer_vertices_mm"])
            for hx, hy, hd in spec["stack_holes_mm"]:
                _sketch_circle_mm(skmgr, hx, hy, hd)
            for cx, cy, lx, ly in spec["strap_slots_mm"]:
                _sketch_rect_mm(skmgr, cx, cy, lx, ly)
            for hx, hy, hd in spec["standoff_holes_mm"]:
                _sketch_circle_mm(skmgr, hx, hy, hd)
            for hx, hy, hd in spec["arm_clamp_holes_mm"]:
                _sketch_circle_mm(skmgr, hx, hy, hd)
        finally:
            _end_sketch(skmgr)

        sw_utils.extrude_boss(doc, spec["thickness_mm"] * MM)
        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


def build_02_top_plate(sw_app: Any) -> Dict[str, Any]:
    spec = params.PART_SPECS["02_top_plate"]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        skmgr = _begin_sketch_on_plane(doc)
        try:
            _sketch_polygon_mm(skmgr, spec["outer_vertices_mm"])
            for poly in spec["truss_cutouts_mm"]:
                _sketch_polygon_mm(skmgr, poly)
            for hx, hy, hd in spec["standoff_holes_mm"]:
                _sketch_circle_mm(skmgr, hx, hy, hd)
            for hx, hy, hd in spec["fc_holes_mm"]:
                _sketch_circle_mm(skmgr, hx, hy, hd)
            for hx, hy, hd in spec["jetson_holes_mm"]:
                _sketch_circle_mm(skmgr, hx, hy, hd)
            gx, gy, gd = spec["gnss_hole_mm"]
            _sketch_circle_mm(skmgr, gx, gy, gd)
        finally:
            _end_sketch(skmgr)

        sw_utils.extrude_boss(doc, spec["thickness_mm"] * MM)
        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


def build_03_clamp_plate(sw_app: Any) -> Dict[str, Any]:
    spec = params.PART_SPECS["03_clamp_plate"]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        skmgr = _begin_sketch_on_plane(doc)
        try:
            _sketch_polygon_mm(skmgr, spec["outer_vertices_mm"])
            cx, cy, cd = spec["center_wire_hole_mm"]
            _sketch_circle_mm(skmgr, cx, cy, cd)
            for hx, hy, hd in spec["arm_clamp_holes_mm"]:
                _sketch_circle_mm(skmgr, hx, hy, hd)
        finally:
            _end_sketch(skmgr)

        sw_utils.extrude_boss(doc, spec["thickness_mm"] * MM)
        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


def build_04_arm_cfrp(sw_app: Any) -> Dict[str, Any]:
    spec = params.PART_SPECS["04_arm_cfrp"]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        rx = spec["root_x_mm"]
        jx = spec["pad_join_x_mm"]
        mx = spec["motor_x_mm"]
        hrw = spec["root_width_mm"] * 0.5
        htw = spec["tip_width_mm"] * 0.5

        skmgr = _begin_sketch_on_plane(doc)
        try:
            # Closed outer contour: 3 lines + 1 CCW circular arc around motor pad
            skmgr.CreateLine(rx * MM, hrw * MM, 0.0, rx * MM, -hrw * MM, 0.0)
            skmgr.CreateLine(rx * MM, -hrw * MM, 0.0, jx * MM, -htw * MM, 0.0)
            arc = skmgr.CreateArc(
                mx * MM, 0.0, 0.0,
                jx * MM, -htw * MM, 0.0,
                jx * MM, htw * MM, 0.0,
                1,
            )
            if arc is None:
                raise RuntimeError("CreateArc returned None on 04_arm_cfrp motor pad")
            skmgr.CreateLine(jx * MM, htw * MM, 0.0, rx * MM, hrw * MM, 0.0)

            sx, sy, sd = spec["motor_shaft_hole_mm"]
            _sketch_circle_mm(skmgr, sx, sy, sd)
            for hx, hy, hd in spec["motor_mount_holes_mm"]:
                _sketch_circle_mm(skmgr, hx, hy, hd)
            for hx, hy, hd in spec["root_clamp_holes_mm"]:
                _sketch_circle_mm(skmgr, hx, hy, hd)
        finally:
            _end_sketch(skmgr)

        sw_utils.extrude_boss(doc, spec["thickness_mm"] * MM)
        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


def build_05_standoff_m3x40(sw_app: Any) -> Dict[str, Any]:
    spec = params.PART_SPECS["05_standoff_m3x40"]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        r_hex = spec["circumradius_mm"]
        hex_pts = [
            (r_hex * math.cos(math.radians(60.0 * k)), r_hex * math.sin(math.radians(60.0 * k)))
            for k in range(6)
        ]
        skmgr = _begin_sketch_on_plane(doc)
        try:
            _sketch_polygon_mm(skmgr, hex_pts)
            _sketch_circle_mm(skmgr, 0.0, 0.0, spec["bore_dia_mm"])
        finally:
            _end_sketch(skmgr)

        sw_utils.extrude_boss(doc, spec["length_mm"] * MM)
        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


def _build_hollow_tube(sw_app: Any, spec: Dict[str, Any]) -> Dict[str, Any]:
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        skmgr = _begin_sketch_on_plane(doc)
        try:
            _sketch_circle_mm(skmgr, 0.0, 0.0, spec["od_mm"])
            _sketch_circle_mm(skmgr, 0.0, 0.0, spec["id_mm"])
        finally:
            _end_sketch(skmgr)

        sw_utils.extrude_boss(doc, spec["length_mm"] * MM)
        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


def build_06_landing_skid_tube(sw_app: Any) -> Dict[str, Any]:
    return _build_hollow_tube(sw_app, params.PART_SPECS["06_landing_skid_tube"])


def build_07_landing_leg_strut(sw_app: Any) -> Dict[str, Any]:
    return _build_hollow_tube(sw_app, params.PART_SPECS["07_landing_leg_strut"])


def build_08_landing_t_clamp(sw_app: Any) -> Dict[str, Any]:
    """V2 cylindrical hub (OD22/ID14) coaxial with skid + strut collar (OD18/ID12) from r=10 to 26."""
    spec = params.PART_SPECS["08_landing_t_clamp"]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        # 1. Cylindrical hub coaxial with Z_part (skid axis), Z in [-11, +11]
        skmgr = _begin_sketch_on_plane(doc, "Front Plane", "前视基准面")
        try:
            _sketch_circle_mm(skmgr, 0.0, 0.0, spec["hub_od_mm"])
            _sketch_circle_mm(skmgr, 0.0, 0.0, spec["skid_bore_dia_mm"])
        finally:
            _end_sketch(skmgr)

        half_z_m = (spec["depth_y_mm"] * 0.5) * MM
        sw_utils.extrude_boss(doc, half_z_m, both_dirs=True, depth2_m=half_z_m)

        # 2. Strut collar (OD 18, ID 12) along +Y_part from y=10.0 to y=26.0 (merges into R=11 hub wall)
        skmgr2 = _begin_sketch_on_offset_plane(
            doc, "Top Plane", "上视基准面", spec["collar_start_y_mm"]
        )
        try:
            sx, sy = sw_utils.model_to_sketch_xy(doc, 0.0, spec["collar_start_y_mm"] * MM, 0.0)
            _sketch_circle_mm(skmgr2, sx / MM, sy / MM, spec["collar_od_mm"])
            _sketch_circle_mm(skmgr2, sx / MM, sy / MM, spec["strut_bore_dia_mm"])
        finally:
            _end_sketch(skmgr2)

        sw_utils.extrude_boss(doc, spec["collar_height_mm"] * MM, merge=True)
        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


def build_18_landing_upper_socket(sw_app: Any) -> Dict[str, Any]:
    """V2 flat-top trapezoidal mounting block matching bottom plate (Z=0) and angled strut seat (r=12)."""
    spec = params.PART_SPECS["18_landing_upper_socket"]
    splay_rad = math.radians(params.LEG_SPLAY_DEG)
    c, s = math.cos(splay_rad), math.sin(splay_rad)
    y_in = spec["y_in_mm"]
    y_out = spec["y_out_mm"]
    z_in = (y_in * s - params.LEG_TOP_STOP_MM) / c
    z_out = (y_out * s - params.LEG_TOP_STOP_MM) / c
    pts_yz = [
        (y_in, 0.0),
        (y_out, 0.0),
        (y_out, z_out),
        (y_in, z_in),
    ]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        skmgr = _begin_sketch_on_plane(doc, "Right Plane", "右视基准面")
        try:
            sk_pts = [sw_utils.model_to_sketch_xy(doc, 0.0, py * MM, pz * MM) for py, pz in pts_yz]
            _sketch_polygon_mm(skmgr, [(sx / MM, sy / MM) for sx, sy in sk_pts])
        finally:
            _end_sketch(skmgr)

        half_x_m = (spec["width_x_mm"] * 0.5) * MM
        sw_utils.extrude_boss(doc, half_x_m, both_dirs=True, depth2_m=half_x_m)
        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


def build_19_landing_upper_collar(sw_app: Any) -> Dict[str, Any]:
    """V2 hollow upper strut collar (OD 18, ID 12, L 14) coaxial with leg strut."""
    return _build_hollow_tube(sw_app, params.PART_SPECS["19_landing_upper_collar"])


def build_09_payload_rail_bracket(sw_app: Any) -> Dict[str, Any]:
    spec = params.PART_SPECS["09_payload_rail_bracket"]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        # 1. Servo quick-release bracket block at (+35, -20, -20), size (50, 44, 20) -> Z in [-30, -10]
        bx, by, bz = spec["bracket_center_mm"]
        bsx, bsy, bsz = spec["bracket_size_mm"]
        z_bot = bz - bsz * 0.5  # -30.0 mm
        skmgr1 = _begin_sketch_on_offset_plane(doc, "Front Plane", "前视基准面", z_bot)
        try:
            sx, sy = sw_utils.model_to_sketch_xy(doc, bx * MM, by * MM, z_bot * MM)
            _sketch_rect_mm(skmgr1, sx / MM, sy / MM, bsx, bsy)
        finally:
            _end_sketch(skmgr1)
        sw_utils.extrude_boss(doc, bsz * MM, merge=True)

        # 2. Two rail hangers connecting Z=-14 up to Z=-2 (symmetric at hanger_y_center_mm)
        hsx, hsy, hsz = spec["hanger_size_mm"]
        hy_center = float(spec.get("hanger_y_center_mm", 0.0))
        skmgr2 = _begin_sketch_on_offset_plane(doc, "Front Plane", "前视基准面", -14.0)
        try:
            for hx in spec["hanger_x_positions_mm"]:
                sx, sy = sw_utils.model_to_sketch_xy(doc, hx * MM, hy_center * MM, -14.0 * MM)
                _sketch_rect_mm(skmgr2, sx / MM, sy / MM, hsx, hsy)
        finally:
            _end_sketch(skmgr2)
        sw_utils.extrude_boss(doc, hsz * MM, merge=True)

        # 3. Dual Ø8mm x 150mm rails along X (X in [-75, +75]) at Y=-35, -5, Z=-10
        x_start, x_end = spec["rail_x_range_mm"]
        skmgr3 = _begin_sketch_on_offset_plane(doc, "Right Plane", "右视基准面", x_start)
        try:
            for ry in spec["rail_y_positions_mm"]:
                sx, sy = sw_utils.model_to_sketch_xy(
                    doc, x_start * MM, ry * MM, spec["rail_z_center_mm"] * MM
                )
                _sketch_circle_mm(skmgr3, sx / MM, sy / MM, spec["rail_dia_mm"])
        finally:
            _end_sketch(skmgr3)
        sw_utils.extrude_boss(doc, (x_end - x_start) * MM, merge=True)

        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


def build_10_payload_box_300g(sw_app: Any) -> Dict[str, Any]:
    spec = params.PART_SPECS["10_payload_box_300g"]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        lx, ly, lz = spec["size_mm"]
        skmgr = _begin_sketch_on_plane(doc)
        try:
            _sketch_rect_mm(skmgr, 0.0, 0.0, lx, ly)
        finally:
            _end_sketch(skmgr)

        sw_utils.extrude_boss(doc, lz * MM)
        info = _finalize_part(sw_app, doc, spec)
        if abs(info["mass_kg"] - spec["mass_kg"]) > 0.005:
            raise RuntimeError(
                f"10_payload_box_300g mass mismatch: {info['mass_kg']:.4f} kg vs {spec['mass_kg']}"
            )
        return info
    finally:
        sw_utils.close_doc(sw_app, doc)


def build_11_lipo_battery_6s(sw_app: Any) -> Dict[str, Any]:
    spec = params.PART_SPECS["11_lipo_battery_6s"]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        lx, ly, lz = spec["size_mm"]
        skmgr = _begin_sketch_on_plane(doc)
        try:
            _sketch_rect_mm(skmgr, 0.0, 0.0, lx, ly)
        finally:
            _end_sketch(skmgr)
        sw_utils.extrude_boss(doc, lz * MM)
        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


def build_12_esc_4in1(sw_app: Any) -> Dict[str, Any]:
    spec = params.PART_SPECS["12_esc_4in1"]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        lx, ly, lz = spec["size_mm"]
        skmgr = _begin_sketch_on_plane(doc)
        try:
            _sketch_rect_mm(skmgr, 0.0, 0.0, lx, ly)
            for hx, hy, hd in spec["mount_holes_mm"]:
                _sketch_circle_mm(skmgr, hx, hy, hd)
        finally:
            _end_sketch(skmgr)
        sw_utils.extrude_boss(doc, lz * MM)
        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


def build_13_fc_pixhawk_cube(sw_app: Any) -> Dict[str, Any]:
    spec = params.PART_SPECS["13_fc_pixhawk_cube"]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        bx, by, bz = spec["carrier_size_mm"]
        cx, cy, cz = spec["cube_size_mm"]
        skmgr1 = _begin_sketch_on_plane(doc)
        try:
            _sketch_rect_mm(skmgr1, 0.0, 0.0, bx, by)
        finally:
            _end_sketch(skmgr1)
        sw_utils.extrude_boss(doc, bz * MM)

        skmgr2 = _begin_sketch_on_offset_plane(doc, "Front Plane", "前视基准面", bz)
        try:
            _sketch_rect_mm(skmgr2, 0.0, 0.0, cx, cy)
        finally:
            _end_sketch(skmgr2)
        sw_utils.extrude_boss(doc, cz * MM, merge=True)
        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


def build_14_jetson_orin_nano(sw_app: Any) -> Dict[str, Any]:
    spec = params.PART_SPECS["14_jetson_orin_nano"]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        px, py, pz = spec["pcb_size_mm"]
        hx, hy, hz = spec["heatsink_base_mm"]
        skmgr1 = _begin_sketch_on_plane(doc)
        try:
            _sketch_rect_mm(skmgr1, 0.0, 0.0, px, py)
        finally:
            _end_sketch(skmgr1)
        sw_utils.extrude_boss(doc, pz * MM)

        skmgr2 = _begin_sketch_on_offset_plane(doc, "Front Plane", "前视基准面", pz)
        try:
            _sketch_rect_mm(skmgr2, 0.0, 0.0, hx, hy)
        finally:
            _end_sketch(skmgr2)
        sw_utils.extrude_boss(doc, hz * MM, merge=True)

        # 6 extruded cooling fins on top of heatsink base
        fin_z = pz + hz
        skmgr3 = _begin_sketch_on_offset_plane(doc, "Front Plane", "前视基准面", fin_z)
        try:
            for fy in spec["fin_y_positions_mm"]:
                _sketch_rect_mm(skmgr3, 0.0, fy, spec["fin_length_mm"], spec["fin_width_mm"])
        finally:
            _end_sketch(skmgr3)
        sw_utils.extrude_boss(doc, spec["fin_height_mm"] * MM, merge=True)
        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


def build_15_gnss_mast(sw_app: Any) -> Dict[str, Any]:
    spec = params.PART_SPECS["15_gnss_mast"]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        skmgr1 = _begin_sketch_on_plane(doc)
        try:
            _sketch_circle_mm(skmgr1, 0.0, 0.0, spec["foot_dia_mm"])
        finally:
            _end_sketch(skmgr1)
        sw_utils.extrude_boss(doc, spec["foot_h_mm"] * MM)

        skmgr2 = _begin_sketch_on_offset_plane(doc, "Front Plane", "前视基准面", spec["foot_h_mm"])
        try:
            _sketch_circle_mm(skmgr2, 0.0, 0.0, spec["rod_dia_mm"])
        finally:
            _end_sketch(skmgr2)
        sw_utils.extrude_boss(doc, spec["rod_h_mm"] * MM, merge=True)

        puck_z = spec["foot_h_mm"] + spec["rod_h_mm"]
        skmgr3 = _begin_sketch_on_offset_plane(doc, "Front Plane", "前视基准面", puck_z)
        try:
            _sketch_circle_mm(skmgr3, 0.0, 0.0, spec["puck_dia_mm"])
        finally:
            _end_sketch(skmgr3)
        sw_utils.extrude_boss(doc, spec["puck_h_mm"] * MM, merge=True)
        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


def build_16_bldc_motor_2807(sw_app: Any) -> Dict[str, Any]:
    spec = params.PART_SPECS["16_bldc_motor_2807"]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        skmgr1 = _begin_sketch_on_plane(doc)
        try:
            _sketch_circle_mm(skmgr1, 0.0, 0.0, spec["bell_dia_mm"])
        finally:
            _end_sketch(skmgr1)
        sw_utils.extrude_boss(doc, spec["bell_h_mm"] * MM)

        skmgr2 = _begin_sketch_on_offset_plane(doc, "Front Plane", "前视基准面", spec["bell_h_mm"])
        try:
            _sketch_circle_mm(skmgr2, 0.0, 0.0, spec["collar_dia_mm"])
        finally:
            _end_sketch(skmgr2)
        sw_utils.extrude_boss(doc, spec["collar_h_mm"] * MM, merge=True)

        shaft_z = spec["bell_h_mm"] + spec["collar_h_mm"]
        skmgr3 = _begin_sketch_on_offset_plane(doc, "Front Plane", "前视基准面", shaft_z)
        try:
            _sketch_circle_mm(skmgr3, 0.0, 0.0, spec["shaft_dia_mm"])
        finally:
            _end_sketch(skmgr3)
        sw_utils.extrude_boss(doc, spec["shaft_h_mm"] * MM, merge=True)
        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


def build_17_propeller_7in(sw_app: Any) -> Dict[str, Any]:
    spec = params.PART_SPECS["17_propeller_7in"]
    doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["part"])
    try:
        skmgr1 = _begin_sketch_on_plane(doc)
        try:
            _sketch_circle_mm(skmgr1, 0.0, 0.0, spec["hub_dia_mm"])
            _sketch_circle_mm(skmgr1, 0.0, 0.0, spec["bore_dia_mm"])
        finally:
            _end_sketch(skmgr1)
        sw_utils.extrude_boss(doc, spec["hub_h_mm"] * MM)

        skmgr2 = _begin_sketch_on_offset_plane(
            doc, "Front Plane", "前视基准面", spec["blade_z_bot_mm"]
        )
        try:
            for ang_deg in spec["blade_angles_deg"]:
                rad = math.radians(ang_deg)
                c, s = math.cos(rad), math.sin(rad)
                rot_pts = [
                    (lx * c - ly * s, lx * s + ly * c)
                    for lx, ly in spec["blade_local_pts_mm"]
                ]
                _sketch_polygon_mm(skmgr2, rot_pts)
        finally:
            _end_sketch(skmgr2)
        sw_utils.extrude_boss(doc, spec["blade_thickness_mm"] * MM, merge=True)
        return _finalize_part(sw_app, doc, spec)
    finally:
        sw_utils.close_doc(sw_app, doc)


PART_BUILDERS = {
    "01_bottom_plate": build_01_bottom_plate,
    "02_top_plate": build_02_top_plate,
    "03_clamp_plate": build_03_clamp_plate,
    "04_arm_cfrp": build_04_arm_cfrp,
    "05_standoff_m3x40": build_05_standoff_m3x40,
    "06_landing_skid_tube": build_06_landing_skid_tube,
    "07_landing_leg_strut": build_07_landing_leg_strut,
    "08_landing_t_clamp": build_08_landing_t_clamp,
    "09_payload_rail_bracket": build_09_payload_rail_bracket,
    "10_payload_box_300g": build_10_payload_box_300g,
    "11_lipo_battery_6s": build_11_lipo_battery_6s,
    "12_esc_4in1": build_12_esc_4in1,
    "13_fc_pixhawk_cube": build_13_fc_pixhawk_cube,
    "14_jetson_orin_nano": build_14_jetson_orin_nano,
    "15_gnss_mast": build_15_gnss_mast,
    "16_bldc_motor_2807": build_16_bldc_motor_2807,
    "17_propeller_7in": build_17_propeller_7in,
    "18_landing_upper_socket": build_18_landing_upper_socket,
    "19_landing_upper_collar": build_19_landing_upper_collar,
}


def build_all_parts(sw_app: Any) -> Dict[str, Dict[str, Any]]:
    """Build all 17 SolidWorks part files and return W-A-R telemetry per part."""
    params.PARTS_DIR.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Dict[str, Any]] = {}
    for key, builder in PART_BUILDERS.items():
        print(f"[PART] Building {key}...")
        results[key] = builder(sw_app)
        print(
            f"  [OK] {key}: dims={results[key]['dims_mm']} mm, "
            f"mass={results[key]['mass_kg']:.4f} kg, bodies={results[key]['body_count']}"
        )
    return results
