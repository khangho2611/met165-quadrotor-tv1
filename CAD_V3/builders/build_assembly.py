"""Build Quadrotor_Frame_354.SLDASM in SolidWorks 2025, calibrate mass, and export CAD/MJCF."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pythoncom
import win32com.client

import params
import sw_utils
from builders import build_parts


def _create_base_link_csys(doc: Any) -> str:
    """Create Reference Coordinate System 'base_link_frame' at (0,0,0) FLU."""
    doc.ClearSelection2(True)
    selected = False
    for name, stype in (
        ("Point1@Origin", "EXTSKETCHPOINT"),
        ("Origin", "ORIGINS"),
        ("Point1@Origin", "DATUMPOINT"),
    ):
        if sw_utils.safe_select_by_id(doc, name, stype):
            selected = True
            break

    if not selected:
        feat = sw_utils.get_com_member(doc, "FirstFeature")
        while feat is not None:
            ftype = sw_utils.get_com_member(feat, "GetTypeName2")
            if "Origin" in str(ftype):
                if feat.Select2(False, 0):
                    selected = True
                    break
            feat = sw_utils.get_com_member(feat, "GetNextFeature")

    if not selected:
        print("  [ASM] Warning: Could not select assembly origin for base_link_frame.")
        return ""

    cs_feat = doc.FeatureManager.InsertCoordinateSystem(False, False, False)
    if cs_feat is None:
        print("  [ASM] Warning: InsertCoordinateSystem returned None.")
        return ""

    try:
        cs_feat.Name = "base_link_frame"
    except Exception:
        pass
    return str(sw_utils.get_com_member(cs_feat, "Name"))


def _make_sw_transform(sw_app: Any, arr16: List[float]) -> Any:
    math_util = sw_utils.get_com_member(sw_app, "GetMathUtility")
    try:
        math_util._FlagAsMethod("CreateTransform")
    except Exception:
        pass
    var = win32com.client.VARIANT(pythoncom.VT_ARRAY | pythoncom.VT_R8, [float(v) for v in arr16])
    xform = math_util.CreateTransform(var)
    if xform is None:
        raise RuntimeError(f"CreateTransform returned None for {arr16}")
    return xform


def _find_component(doc: Any, part_filename: str, instance_index_1based: int) -> Any:
    """Locate an inserted IComponent2 by matching model path/name."""
    comps = doc.GetComponents(True) or []
    stem = Path(part_filename).stem
    matches = []
    for c in comps:
        cname = str(sw_utils.get_com_member(c, "Name2"))
        if cname.startswith(stem + "-") or cname == stem:
            matches.append(c)
    if instance_index_1based - 1 < len(matches):
        return matches[instance_index_1based - 1]
    return None


def _set_component_suppression(comp: Any, suppressed: bool) -> None:
    # 0 = swComponentSuppressed, 2 = swComponentFullyResolved
    state = 0 if suppressed else 2
    try:
        comp._FlagAsMethod("SetSuppression2")
    except Exception:
        pass
    comp.SetSuppression2(state)


def _set_suppression_by_prefix(doc: Any, prefix: str, suppressed: bool) -> None:
    """Re-fetch active config components via GetComponents(True) and set suppression."""
    comps = doc.GetComponents(True) or []
    matched = 0
    for c in comps:
        cname = str(sw_utils.get_com_member(c, "Name2"))
        if cname.startswith(prefix):
            _set_component_suppression(c, suppressed=suppressed)
            matched += 1
    if matched == 0:
        raise RuntimeError(f"No component found matching prefix '{prefix}'")


def _get_comp_by_prefix(doc: Any, prefix: str) -> Any:
    for c in (doc.GetComponents(True) or []):
        cname = str(sw_utils.get_com_member(c, "Name2"))
        if cname.startswith(prefix):
            return c
    raise RuntimeError(f"Component not found for prefix '{prefix}'")


def _ensure_configs(doc: Any) -> None:
    """Create 'Full_Sim_Mass' and 'Bare_Frame' configurations cleanly."""
    cfg_names = list(sw_utils.get_com_member(doc, "GetConfigurationNames") or [])
    if "Full_Sim_Mass" not in cfg_names:
        # Rename Default if present, else add
        if "Default" in cfg_names:
            active_cfg = sw_utils.get_com_member(doc, "GetActiveConfiguration")
            active_cfg.Name = "Full_Sim_Mass"
        else:
            doc.AddConfiguration3("Full_Sim_Mass", "All 11 parts active (dry + 300g payload)", "", 0)

    cfg_names = list(sw_utils.get_com_member(doc, "GetConfigurationNames") or [])
    if "Bare_Frame" not in cfg_names:
        doc.AddConfiguration3("Bare_Frame", "Mechanical frame 01..10 (avionics suppressed)", "", 0)


def _check_inertia_matrix(
    diag: List[float],
    prod_raw: List[float],
    negate_products: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble symmetric 3x3 inertia tensor J and return (J, eigenvalues)."""
    ixx, iyy, izz = diag
    s = -1.0 if negate_products else 1.0
    ixy, ixz, iyz = s * prod_raw[0], s * prod_raw[1], s * prod_raw[2]
    j = np.array(
        [
            [ixx, ixy, ixz],
            [ixy, iyy, iyz],
            [ixz, iyz, izz],
        ],
        dtype=float,
    )
    eigs = np.linalg.eigvalsh(j)
    return j, eigs


def _extract_verified_mass_props(doc: Any, label: str) -> Dict[str, Any]:
    """Read GetMassProperties() in SW upright frame, rotate to Body FLU, and verify SPD."""
    doc.ForceRebuild3(False)
    mp = sw_utils.get_doc_mass_props(doc)
    diag = mp["moments_diag_kgm2"]
    prod = mp["products_raw_kgm2"]

    # Check both conventions in SolidWorks axes; SW UI displays Pxy = +int(xy dm) so J_xy = -Pxy
    j_neg, eigs_neg = _check_inertia_matrix(diag, prod, negate_products=True)
    j_pos, eigs_pos = _check_inertia_matrix(diag, prod, negate_products=False)

    if np.all(eigs_neg > 0.0) and (eigs_neg[0] + eigs_neg[1] > eigs_neg[2]):
        j_sw, eigs_use, sign_note = j_neg, eigs_neg, "negated_Pxy (-Pxy, -Pxz, -Pyz)"
    elif np.all(eigs_pos > 0.0) and (eigs_pos[0] + eigs_pos[1] > eigs_pos[2]):
        j_sw, eigs_use, sign_note = j_pos, eigs_pos, "raw_Ixy"
    else:
        raise RuntimeError(
            f"Inertia matrix for {label} failed SPD/triangle check: eigs_neg={eigs_neg}, eigs_pos={eigs_pos}"
        )

    # Rotate CoM and Inertia tensor from SW upright (+Y up) to Body FLU (+Z up)
    r_sw_to_flu = np.array(params.R_SW_TO_FLU, dtype=float)
    com_flu = r_sw_to_flu @ np.array(mp["com_m"], dtype=float)
    j_flu = r_sw_to_flu @ j_sw @ r_sw_to_flu.T
    j_flu = 0.5 * (j_flu + j_flu.T)
    eigs_flu = np.linalg.eigvalsh(j_flu)

    if not (np.all(eigs_flu > 0.0) and (eigs_flu[0] + eigs_flu[1] > eigs_flu[2])):
        raise RuntimeError(f"Rotated FLU inertia matrix for {label} failed SPD check: {eigs_flu}")

    return {
        "label": label,
        "mass_kg": round(mp["mass_kg"], 6),
        "volume_m3": mp["volume_m3"],
        "surface_area_m2": mp["surface_area_m2"],
        "com_m": [round(float(v), 6) for v in com_flu.tolist()],
        "com_sw_upright_m": [round(float(v), 6) for v in mp["com_m"]],
        "sw_raw_diag_kgm2": [float(v) for v in diag],
        "sw_raw_products_kgm2": [float(v) for v in prod],
        "fullinertia_mjcf": [
            float(j_flu[0, 0]),
            float(j_flu[1, 1]),
            float(j_flu[2, 2]),
            float(j_flu[0, 1]),
            float(j_flu[0, 2]),
            float(j_flu[1, 2]),
        ],
        "inertia_matrix_3x3": j_flu.tolist(),
        "principal_inertias_kgm2": [float(v) for v in eigs_flu],
        "spd_valid": bool(np.all(eigs_flu > 0.0)),
        "triangle_inequality_valid": bool(eigs_flu[0] + eigs_flu[1] > eigs_flu[2]),
        "sign_convention_used": sign_note,
    }


def _write_mjcf(
    mjcf_path: Path,
    dry_props: Dict[str, Any],
    payload_props: Dict[str, Any],
) -> None:
    """Export MuJoCo MJCF model using real SolidWorks mass, CoM, and 3x3 inertia."""
    mjcf_path.parent.mkdir(parents=True, exist_ok=True)
    cx, cy, cz = dry_props["com_m"]
    fi = dry_props["fullinertia_mjcf"]
    p_fi = payload_props["fullinertia_mjcf"]
    px = params.PAYLOAD_CENTER_FLU_MM[0] * params.MM
    py = params.PAYLOAD_CENTER_FLU_MM[1] * params.MM
    pz = params.PAYLOAD_CENTER_FLU_MM[2] * params.MM
    hx, hy, hz = [v * 0.5 * params.MM for v in params.PAYLOAD_SIZE_MM]

    z_mot = params.Z_MOTOR_SITE * params.MM
    m_xy = params.MOTOR_XY_MM * params.MM

    xml_text = f"""<mujoco model="solidworks_quadrotor_354">
  <compiler angle="radian" meshdir="stl/" inertiafromgeom="false" balanceinertia="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="RK4"/>
  <asset>
    <!-- V3: Dry frame mesh (NO payload box inside) to prevent double-payload rendering -->
    <mesh name="frame_body" file="{params.ASSEMBLY_NAME}_Dry.STL"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <body name="base_link" pos="0 0 1.0">
      <freejoint name="root"/>
      <!-- Real SolidWorks V3 Mass Properties in base_link_frame (FLU) for dry UAV (no payload) -->
      <inertial pos="{cx:.6f} {cy:.6f} {cz:.6f}" mass="{dry_props['mass_kg']:.6f}"
                fullinertia="{fi[0]:.8f} {fi[1]:.8f} {fi[2]:.8f} {fi[3]:.8f} {fi[4]:.8f} {fi[5]:.8f}"/>
      <geom name="frame_visual" type="mesh" mesh="frame_body" euler="1.57079633 0 0" rgba="0.42 0.46 0.52 1" contype="0" conaffinity="0"/>
      <geom name="frame_collision" type="box" pos="0 0 -0.02" size="0.14 0.14 0.06" rgba="0.2 0.2 0.2 0.15"/>
      <!-- 4 BLDC Motor thrust sites (FLU: +X Forward, +Y Left, +Z Up) -->
      <site name="motor_0" pos="{ m_xy:.4f} {-m_xy:.4f} {z_mot:.4f}" size="0.012" rgba="0.9 0.2 0.2 1"/>
      <site name="motor_1" pos="{-m_xy:.4f} { m_xy:.4f} {z_mot:.4f}" size="0.012" rgba="0.9 0.2 0.2 1"/>
      <site name="motor_2" pos="{ m_xy:.4f} { m_xy:.4f} {z_mot:.4f}" size="0.012" rgba="0.2 0.6 0.9 1"/>
      <site name="motor_3" pos="{-m_xy:.4f} {-m_xy:.4f} {z_mot:.4f}" size="0.012" rgba="0.2 0.6 0.9 1"/>
      <!-- Centered baseline payload (80x60x50mm, 300g, 56mm ground clearance) -->
      <body name="payload_attached" pos="{px:.4f} {py:.4f} {pz:.4f}">
        <inertial pos="0 0 0" mass="{payload_props['mass_kg']:.6f}"
                  fullinertia="{p_fi[0]:.8f} {p_fi[1]:.8f} {p_fi[2]:.8f} {p_fi[3]:.8f} {p_fi[4]:.8f} {p_fi[5]:.8f}"/>
        <geom name="payload_geom" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" rgba="0.85 0.32 0.12 1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    mjcf_path.write_text(xml_text, encoding="utf-8")


def build_assembly_and_exports(
    sw_app: Any,
    part_telemetry: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Assemble Quadrotor_Frame_354.SLDASM, configure variants, calibrate mass, and export."""
    params.ASSEMBLY_DIR.mkdir(parents=True, exist_ok=True)
    params.STEP_DIR.mkdir(parents=True, exist_ok=True)
    params.STL_DIR.mkdir(parents=True, exist_ok=True)
    params.SW_SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Pre-open unique parts silently so AddComponent5 resolves every part cleanly
    opened_parts: List[Any] = []
    for pkey, pspec in params.PART_SPECS.items():
        ppath = params.PARTS_DIR / pspec["filename"]
        opened_parts.append(sw_utils.open_document(sw_app, str(ppath), 1, silent=True))

    asm_doc = sw_utils.new_document(sw_app, params.SW_TEMPLATES["assembly"])
    try:
        sw_app.ActivateDoc3(
            sw_utils.get_com_member(asm_doc, "GetTitle"), True, 0, sw_utils.byref_i4(0)
        )
        csys_name = _create_base_link_csys(asm_doc)

        # Track per-part instance counters and resulting Component2 handles
        part_counts: Dict[str, int] = {}
        comp_by_instance: Dict[str, Any] = {}

        for inst in params.ASSEMBLY_INSTANCES:
            pkey = inst["part_key"]
            part_counts[pkey] = part_counts.get(pkey, 0) + 1
            ppath = str(params.PARTS_DIR / params.PART_SPECS[pkey]["filename"])

            before_comps = len(asm_doc.GetComponents(True) or [])
            comp = asm_doc.AddComponent5(ppath, 0, "", False, "", 0.0, 0.0, 0.0)
            if comp is None:
                comp = _find_component(asm_doc, params.PART_SPECS[pkey]["filename"], part_counts[pkey])
            after_comps = len(asm_doc.GetComponents(True) or [])
            if comp is None or after_comps <= before_comps:
                raise RuntimeError(f"AddComponent5 failed for {inst['instance_name']} ({ppath})")

            comp.SetSuppression2(2)
            xform = _make_sw_transform(sw_app, inst["transform"])
            comp.Transform2 = xform
            comp_by_instance[inst["instance_name"]] = comp

        # Fix all components at their exact FLU transforms
        for cname, comp in comp_by_instance.items():
            try:
                asm_doc.ClearSelection2(True)
                comp.Select4(False, sw_utils.callout_none(), False)
                sw_utils.get_com_member(asm_doc, "FixComponent")
            except Exception:
                pass

        asm_doc.ForceRebuild3(False)

        # Configure Bare_Frame and Full_Sim_Mass
        _ensure_configs(asm_doc)
        asm_doc.ShowConfiguration2("Full_Sim_Mass")
        for c in (asm_doc.GetComponents(True) or []):
            _set_component_suppression(c, suppressed=False)
        asm_doc.ForceRebuild3(False)

        # Auto-calibrate 11_lipo_battery_6s density so dry UAV mass (01..09 + 11..17) == 1.420 kg
        _set_suppression_by_prefix(asm_doc, "10_payload_box_300g", suppressed=True)
        _set_suppression_by_prefix(asm_doc, "11_lipo_battery_6s", suppressed=True)
        without_lipo_props = _extract_verified_mass_props(asm_doc, "Dry_Without_LiPo")

        _set_suppression_by_prefix(asm_doc, "11_lipo_battery_6s", suppressed=False)
        dry_props_initial = _extract_verified_mass_props(asm_doc, "Dry_UAV_Initial")
        m_11_initial = dry_props_initial["mass_kg"] - without_lipo_props["mass_kg"]
        old_density = params.MATERIALS["LIPO_BLUE"]["density_kg_m3"]
        target_m11 = params.TARGET_DRY_MASS_KG - without_lipo_props["mass_kg"]
        if target_m11 <= 0.05:
            raise RuntimeError(
                f"Unexpectedly high non-LiPo dry mass ({without_lipo_props['mass_kg']:.4f} kg) for 1.42 kg target"
            )
        if m_11_initial > 0 and abs(dry_props_initial["mass_kg"] - params.TARGET_DRY_MASS_KG) > 0.002:
            comp_lipo = _get_comp_by_prefix(asm_doc, "11_lipo_battery_6s")
            mdoc = sw_utils.get_com_member(comp_lipo, "GetModelDoc2")
            try:
                cur_d = float(mdoc.Extension.GetUserPreferenceDouble(7, 0))
                if cur_d > 0.0:
                    old_density = cur_d
            except Exception:
                pass
            calibrated_density = old_density * (target_m11 / m_11_initial)
            print(
                f"  [CALIB] Non-LiPo dry={without_lipo_props['mass_kg']:.4f} kg, "
                f"LiPo={m_11_initial:.4f} kg -> updating 11_lipo_battery_6s density {old_density:.1f} -> {calibrated_density:.1f} kg/m3"
            )
            mp11 = sw_utils.set_part_material_and_density(
                mdoc, calibrated_density, params.MATERIALS["LIPO_BLUE"]["sw_color"]
            )
            err, warn = sw_utils.byref_i4(0), sw_utils.byref_i4(0)
            ok = mdoc.Save3(1, err, warn)  # 1 = swSaveAsOptions_Silent
            if not ok:
                raise RuntimeError(
                    f"Save3 failed for 11_lipo_battery_6s (err={err.value}, warn={warn.value})"
                )
            part_telemetry["11_lipo_battery_6s"].update(mp11)
            part_telemetry["11_lipo_battery_6s"]["density_kg_m3"] = calibrated_density
            asm_doc.ForceRebuild3(True)

        dry_props = _extract_verified_mass_props(asm_doc, "Dry_UAV_BaseLink")
        _set_suppression_by_prefix(asm_doc, "10_payload_box_300g", suppressed=False)
        full_props = _extract_verified_mass_props(asm_doc, "Full_Sim_Mass")

        # Configure Bare_Frame (suppresses all electronics 11..17)
        asm_doc.ShowConfiguration2("Bare_Frame")
        for inst in params.ASSEMBLY_INSTANCES:
            _set_suppression_by_prefix(
                asm_doc,
                inst["instance_name"],
                suppressed=(not inst["config_bare"]),
            )
        asm_doc.ForceRebuild3(False)
        bare_props = _extract_verified_mass_props(asm_doc, "Bare_Frame")
        if bare_props["mass_kg"] >= full_props["mass_kg"] - 0.5:
            raise RuntimeError(
                f"Bare_Frame suppression did not reduce mass: Bare={bare_props['mass_kg']}, Full={full_props['mass_kg']}"
            )
        bare_shots = sw_utils.capture_views(
            asm_doc,
            params.SW_SCREENSHOTS_DIR,
            f"{params.ASSEMBLY_NAME}_bare",
            views=(("iso", "*Isometric"),),
        )

        # Switch back to Full_Sim_Mass as saved active config with Shaded With Edges
        asm_doc.ShowConfiguration2("Full_Sim_Mass")
        for c in (asm_doc.GetComponents(True) or []):
            _set_component_suppression(c, suppressed=False)
        asm_doc.ForceRebuild3(False)
        sw_utils.set_shaded_with_edges(asm_doc)
        try:
            asm_doc.ShowNamedView2("*Isometric", -1)
            sw_utils.get_com_member(asm_doc, "ViewZoomtofit2")
        except Exception:
            pass

        # Close pre-opened part docs before saving/exporting assembly
        for pdoc in opened_parts:
            sw_utils.close_doc(sw_app, pdoc)
        opened_parts.clear()

        # Save .SLDASM
        sw_utils.safe_save_as(asm_doc, params.ASSEMBLY_PATH)

        # Export STEP & STL for full assembly + CLEAN DRY STL (no payload) for MuJoCo!
        asm_step_path = params.STEP_DIR / f"{params.ASSEMBLY_NAME}.STEP"
        asm_stl_path = params.STL_DIR / f"{params.ASSEMBLY_NAME}.STL"
        asm_full_stl_path = params.STL_DIR / f"{params.ASSEMBLY_NAME}_Full.STL"
        asm_dry_stl_path = params.STL_DIR / f"{params.ASSEMBLY_NAME}_Dry.STL"
        try:
            asm_doc.SetUserPreferenceIntegerValue(78, 0)  # STL Fine
        except Exception:
            pass
        sw_utils.safe_save_as(asm_doc, asm_step_path)
        sw_utils.safe_save_as(asm_doc, asm_full_stl_path)

        # Capture full assembly screenshots (iso/top/front/right)
        asm_shots = sw_utils.capture_views(asm_doc, params.SW_SCREENSHOTS_DIR, params.ASSEMBLY_NAME)
        asm_shots.extend(bare_shots)

        # Full SolidWorks InterferenceDetectionManager check (NO exclusions!)
        interference_records: List[Dict[str, Any]] = []
        try:
            idm = sw_utils.get_com_member(asm_doc, "InterferenceDetectionManager")
            idm.TreatCoincidenceAsInterference = False
            idm.TreatSubAssembliesAsComponents = False
            idm.IncludeMultibodyPartInterferences = True
            idm.MakeInterferingPartsTransparent = False
            idm.UseTransform = False
            cnt_raw = sw_utils.get_com_member(idm, "GetInterferenceCount")
            interferences = sw_utils.get_com_member(idm, "GetInterferences")
            if interferences:
                for idx_i, inter in enumerate(interferences, start=1):
                    try:
                        comps_i = sw_utils.get_com_member(inter, "Components")
                        names_i = [str(sw_utils.get_com_member(c, "Name2")) for c in (comps_i or [])]
                    except Exception:
                        names_i = []
                    try:
                        vol_m3 = float(sw_utils.get_com_member(inter, "Volume"))
                    except Exception:
                        vol_m3 = -1.0
                    interference_records.append({
                        "index": idx_i,
                        "components": names_i,
                        "volume_m3": vol_m3,
                        "volume_mm3": round(vol_m3 * 1e9, 4) if vol_m3 >= 0 else None,
                    })
            try:
                idm.Done()
            except Exception:
                pass
        except Exception as exc:
            raise RuntimeError(f"InterferenceDetectionManager failed: {exc}")

        # Export CLEAN DRY STL (suppress payload 10 temporarily, then restore Full_Sim_Mass)
        _set_suppression_by_prefix(asm_doc, "10_payload_box_300g", suppressed=True)
        asm_doc.ForceRebuild3(False)
        sw_utils.safe_save_as(asm_doc, asm_dry_stl_path)
        sw_utils.safe_save_as(asm_doc, asm_stl_path)  # Keep Quadrotor_Frame_354.STL dry for legacy loaders
        _set_suppression_by_prefix(asm_doc, "10_payload_box_300g", suppressed=False)
        asm_doc.ForceRebuild3(False)
        sw_utils.safe_save_as(asm_doc, params.ASSEMBLY_PATH)

        # Verify zero external (non-CAD_V3) references
        external_paths = []
        for c in (asm_doc.GetComponents(True) or []):
            try:
                p = str(sw_utils.get_com_member(c, "GetPathName"))
            except Exception:
                p = ""
            if str(params.CAD_ROOT).lower() not in p.lower():
                external_paths.append({"component": str(sw_utils.get_com_member(c, "Name2")), "path": p})

        inter_path = params.OUTPUT_DIR / "interference_report.json"
        inter_path.parent.mkdir(parents=True, exist_ok=True)
        inter_path.write_text(
            json.dumps(
                {
                    "assembly": str(params.ASSEMBLY_PATH),
                    "version": "V3_centered_payload",
                    "component_count": len(asm_doc.GetComponents(True) or []),
                    "external_reference_count": len(external_paths),
                    "interference_count_api": int(cnt_raw) if cnt_raw is not None else 0,
                    "interference_count": len(interference_records),
                    "interferences": interference_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  [INTF] Full assembly check: {len(interference_records)} interference(s), ext_refs={len(external_paths)}")

        # Record assembly bbox
        asm_bbox_m = sw_utils.get_asm_bbox_m(asm_doc)

    finally:
        for pdoc in opened_parts:
            sw_utils.close_doc(sw_app, pdoc)
        sw_utils.close_doc(sw_app, asm_doc)

    # Export individual STL meshes for all 11 parts + key part screenshots
    for pkey, pspec in params.PART_SPECS.items():
        ppath = params.PARTS_DIR / pspec["filename"]
        pdoc = sw_utils.open_document(sw_app, str(ppath), 1, silent=True)
        try:
            try:
                pdoc.SetUserPreferenceIntegerValue(78, 0)
            except Exception:
                pass
            sw_utils.safe_save_as(pdoc, params.STL_DIR / f"{pkey}.STL")
            if pkey in (
                "01_bottom_plate",
                "02_top_plate",
                "08_landing_t_clamp",
                "09_payload_rail_bracket",
                "18_landing_upper_socket",
                "19_landing_upper_collar",
            ):
                sw_utils.capture_views(
                    pdoc,
                    params.SW_SCREENSHOTS_DIR,
                    pkey,
                    views=(("iso", "*Isometric"),),
                )
        finally:
            sw_utils.close_doc(sw_app, pdoc)

    # Extract payload 10 mass properties for MJCF child body
    p10 = part_telemetry["10_payload_box_300g"]
    j10, eigs10 = _check_inertia_matrix(
        p10["moments_diag_kgm2"], p10["products_raw_kgm2"], negate_products=True
    )
    payload_props = {
        "mass_kg": p10["mass_kg"],
        "fullinertia_mjcf": [
            float(j10[0, 0]),
            float(j10[1, 1]),
            float(j10[2, 2]),
            float(j10[0, 1]),
            float(j10[0, 2]),
            float(j10[1, 2]),
        ],
    }

    # Export MuJoCo MJCF
    _write_mjcf(params.MJCF_EXPORT_PATH, dry_props, payload_props)

    # Save mass_properties.json
    summary = {
        "assembly": params.ASSEMBLY_NAME,
        "assembly_path": str(params.ASSEMBLY_PATH),
        "version": "V3_centered_payload",
        "payload_center_flu_mm": list(params.PAYLOAD_CENTER_FLU_MM),
        "density_calibration_note": "11_lipo_battery_6s density is calibrated in CAD to match 1.420 kg dry mass assumption; NOT a physical scale measurement.",
        "coordinate_frame": "FLU (+X Forward, +Y Left, +Z Up)",
        "sw_orientation": "Y-up upright (Top Plane = Floor, +X Forward, +Y Up, +Z Right)",
        "base_link_csys_name": csys_name,
        "wheelbase_diagonal_mm": round(params.WHEELBASE_DIAGONAL_MM, 4),
        "prop_tip_clearance_mm": round(params.PROP_TIP_CLEARANCE_MM, 2),
        "payload_ground_clearance_mm": round(params.PAYLOAD_GROUND_CLEARANCE_MM, 2),
        "assembly_bbox_m": list(asm_bbox_m),
        "configurations": {
            "Bare_Frame": bare_props,
            "Full_Sim_Mass": full_props,
            "Dry_UAV_BaseLink": dry_props,
        },
        "parts": part_telemetry,
        "exports": {
            "step": str(asm_step_path),
            "assembly_stl": str(asm_stl_path),
            "dry_frame_stl": str(asm_dry_stl_path),
            "full_assembly_stl": str(asm_full_stl_path),
            "mjcf": str(params.MJCF_EXPORT_PATH),
            "interference_report": str(inter_path),
            "screenshots": [str(p) for p in asm_shots],
        },
        "external_reference_count": len(external_paths),
        "interference_count": len(interference_records),
    }
    params.MASS_PROPERTIES_JSON.parent.mkdir(parents=True, exist_ok=True)
    params.MASS_PROPERTIES_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"[ASM] {params.ASSEMBLY_NAME} complete: "
        f"Bare_Frame={bare_props['mass_kg']:.4f} kg, "
        f"Dry_UAV={dry_props['mass_kg']:.4f} kg, "
        f"Full_Sim_Mass={full_props['mass_kg']:.4f} kg"
    )
    return summary
