"""SolidWorks 2025 COM utility wrappers with W-A-R verification and safe fallbacks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pythoncom
import win32com.client
from PIL import Image

import params


def get_com_member(obj: Any, attr_name: str, *args: Any) -> Any:
    """Safely access a pywin32 COM member that may be exposed as property or method."""
    member = getattr(obj, attr_name)
    if args:
        return member(*args)
    if not callable(member):
        return member
    try:
        return member()
    except TypeError:
        return member
    except Exception as exc:
        message = str(exc)
        if "-2147352573" in message or "Member not found" in message or "找不到成员" in message:
            return member
        raise


def callout_none() -> win32com.client.VARIANT:
    return win32com.client.VARIANT(pythoncom.VT_DISPATCH, None)


def byref_i4(init: int = 0) -> win32com.client.VARIANT:
    return win32com.client.VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, init)


_LAUNCHED_SW_IDS: set[int] = set()


def connect_sw() -> Any:
    """Connect to an active SolidWorks 2025 session or launch a new one."""
    sw = None
    launched_by_script = False
    try:
        sw = win32com.client.GetActiveObject("SldWorks.Application")
        print("  [SW-COM] Connected to active SldWorks.Application")
    except Exception:
        pass

    if sw is None:
        for progid in params.SW_PROGIDS:
            try:
                sw = win32com.client.Dispatch(progid)
                launched_by_script = True
                print(f"  [SW-COM] Launched SolidWorks via {progid}")
                break
            except Exception:
                pass

    if sw is None:
        raise ConnectionError("Unable to connect to or launch SolidWorks 2025.")

    sw.Visible = True
    sw.UserControl = True
    if launched_by_script:
        _LAUNCHED_SW_IDS.add(id(sw))
    return sw


def disconnect_sw(sw_app: Any) -> None:
    """Exit SolidWorks cleanly only if this script launched the instance."""
    if sw_app is None:
        return
    if id(sw_app) in _LAUNCHED_SW_IDS:
        _LAUNCHED_SW_IDS.discard(id(sw_app))
        try:
            get_com_member(sw_app, "ExitApp")
        except Exception:
            pass


def force_mmgs_units(doc: Any) -> None:
    """Force MMGS document units safely without crashing if enum differs."""
    # swUnitSystem = 76, swUnitSystem_MMGS = 2
    for fn in (
        lambda: doc.SetUserPreferenceIntegerValue(76, 2),
        lambda: doc.Extension.SetUserPreferenceInteger(247, 0, 2),
    ):
        try:
            fn()
        except Exception:
            pass


def new_document(sw_app: Any, template_path: str, width_m: float = 0.0, height_m: float = 0.0) -> Any:
    """Open a new SolidWorks document from verified template."""
    if not os.path.exists(template_path):
        raise FileNotFoundError(f"SolidWorks template not found: {template_path}")
    doc = sw_app.NewDocument(template_path, 0, width_m, height_m)
    if doc is None:
        raise RuntimeError(f"NewDocument returned None for template: {template_path}")
    force_mmgs_units(doc)
    return doc


def open_document(sw_app: Any, file_path: str, doc_type: int, silent: bool = True) -> Any:
    """Open an existing SolidWorks document (1=Part, 2=Assembly, 3=Drawing)."""
    errors = byref_i4(0)
    warnings = byref_i4(0)
    options = 1 if silent else 0  # 1 = swOpenDocOptions_Silent
    doc = sw_app.OpenDoc6(str(file_path), doc_type, options, "", errors, warnings)
    if doc is None:
        raise RuntimeError(
            f"OpenDoc6 returned None for {file_path} (err={errors.value}, warn={warnings.value})"
        )
    return doc


def close_doc(sw_app: Any, doc: Any) -> None:
    """Close a SolidWorks document cleanly by title."""
    if doc is None:
        return
    try:
        title = get_com_member(doc, "GetTitle")
        if title:
            sw_app.CloseDoc(title)
    except Exception as exc:
        print(f"  [SW-COM] Warning closing doc: {exc}")


def safe_select_by_id(
    doc: Any,
    name: str,
    sel_type: str,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    append: bool = False,
    mark: int = 0,
) -> bool:
    """Call Extension.SelectByID2 with required 9-arg signature and COM null VARIANT."""
    return bool(
        doc.Extension.SelectByID2(
            name, sel_type, float(x), float(y), float(z), bool(append), int(mark), callout_none(), 0
        )
    )


def safe_select_plane(
    doc: Any,
    plane_en: str = "Front Plane",
    plane_cn: str = "前视基准面",
) -> str:
    """Select a reference plane with EN/CN fallback and RefPlane feature-tree scan."""
    doc.ClearSelection2(True)
    for candidate in (plane_en, plane_cn):
        if safe_select_by_id(doc, candidate, "PLANE"):
            return candidate

    # Fallback: scan feature tree for RefPlane matching index order
    target_idx = {"Front Plane": 0, "Top Plane": 1, "Right Plane": 2}.get(plane_en, 0)
    ref_planes: List[Any] = []
    feat = get_com_member(doc, "FirstFeature")
    while feat is not None:
        ftype = get_com_member(feat, "GetTypeName2")
        if ftype == "RefPlane":
            ref_planes.append(feat)
        feat = get_com_member(feat, "GetNextFeature")

    if target_idx < len(ref_planes):
        chosen = ref_planes[target_idx]
        chosen_name = get_com_member(chosen, "Name")
        if chosen.Select2(False, 0):
            return chosen_name

    raise RuntimeError(f"Failed to select reference plane: {plane_en} / {plane_cn}")


def create_offset_plane(
    doc: Any,
    base_plane_en: str,
    base_plane_cn: str,
    offset_m: float,
) -> Any:
    """Create a parallel reference plane offset from base plane by offset_m (meters)."""
    if abs(offset_m) < 1e-9:
        safe_select_plane(doc, base_plane_en, base_plane_cn)
        return None

    safe_select_plane(doc, base_plane_en, base_plane_cn)
    # 8 = swRefPlaneReferenceConstraint_Distance, 256 = OptionFlip
    constraint = 8 if offset_m > 0 else (8 | 256)
    plane_feat = doc.FeatureManager.InsertRefPlane(constraint, abs(float(offset_m)), 0, 0, 0, 0)
    if plane_feat is None:
        raise RuntimeError(
            f"InsertRefPlane failed for {base_plane_en} offset={offset_m:.6f} m"
        )
    return plane_feat


def model_to_sketch_xy(doc: Any, mx_m: float, my_m: float, mz_m: float) -> Tuple[float, float]:
    """Transform 3D model coordinates (meters) into current active sketch 2D (x, y)."""
    sk = get_com_member(doc.SketchManager, "ActiveSketch")
    if sk is None:
        return mx_m, my_m
    xform = get_com_member(sk, "ModelToSketchTransform")
    if xform is None:
        return mx_m, my_m
    arr = get_com_member(xform, "ArrayData")
    if not arr or len(arr) < 13:
        return mx_m, my_m
    scale = float(arr[12]) if arr[12] else 1.0
    sx = (arr[0] * mx_m + arr[3] * my_m + arr[6] * mz_m) * scale + arr[9]
    sy = (arr[1] * mx_m + arr[4] * my_m + arr[7] * mz_m) * scale + arr[10]
    return float(sx), float(sy)


def extrude_boss(
    doc: Any,
    depth_m: float,
    flip: bool = False,
    both_dirs: bool = False,
    depth2_m: float = 0.0,
    merge: bool = True,
) -> Any:
    """Execute 23-arg FeatureExtrusion2 with ForceRebuild3 and W-A-R feature count assertion."""
    before_feats = int(get_com_member(doc, "GetFeatureCount"))
    feat = doc.FeatureManager.FeatureExtrusion2(
        not both_dirs,        # 1: Sd (True = single direction)
        bool(flip),           # 2: Flip
        False,                # 3: Dir
        0, 0,                 # 4-5: T1, T2 (0 = Blind)
        float(depth_m),       # 6: D1 (meters)
        float(depth2_m),      # 7: D2 (meters)
        False, False,         # 8-9: Dchk1, Dchk2
        False, False,         # 10-11: Ddir1, Ddir2
        0.0, 0.0,             # 12-13: Dang1, Dang2
        False,                # 14: Ofr
        False,                # 15: Ofc
        False, False,         # 16-17: Tf1, Tf2
        bool(merge),          # 18: Merge
        False, False,         # 19-20: UseFeatScope, UseAutoSelect
        0.0, False, False,    # 21-23: StartOffset, IsAuto, FlipStart
    )
    doc.ForceRebuild3(False)
    after_feats = int(get_com_member(doc, "GetFeatureCount"))
    if feat is None or after_feats <= before_feats:
        raise RuntimeError(
            f"W-A-R Assertion failed in extrude_boss: feat={feat}, "
            f"features {before_feats} -> {after_feats}"
        )
    return feat


def get_body_count(doc: Any) -> int:
    """Count solid bodies (swSolidBody = 0) in a PartDoc."""
    try:
        bodies = doc.GetBodies2(0, True)
        return len(bodies) if bodies else 0
    except Exception:
        try:
            bodies = doc.GetBodies2(0, False)
            return len(bodies) if bodies else 0
        except Exception:
            return 0


def get_part_bbox_m(doc: Any) -> Tuple[float, float, float, float, float, float]:
    """Return (xmin, ymin, zmin, xmax, ymax, zmax) in meters from GetPartBox(True)."""
    box = doc.GetPartBox(True)
    if box is None or len(box) < 6:
        raise RuntimeError(f"GetPartBox(True) returned invalid box: {box}")
    return tuple(float(v) for v in box[:6])


def get_asm_bbox_m(doc: Any) -> Tuple[float, float, float, float, float, float]:
    """Return (xmin, ymin, zmin, xmax, ymax, zmax) in meters from AssemblyDoc.GetBox."""
    box = None
    for getter in (
        lambda: doc.GetBox(0),
        lambda: doc.GetPartBox(True),
    ):
        try:
            box = getter()
            if box is not None and len(box) >= 6:
                break
        except Exception:
            box = None
    if box is None or len(box) < 6:
        raise RuntimeError(f"Assembly GetBox(0) returned invalid box: {box}")
    return tuple(float(v) for v in box[:6])


def get_doc_mass_props(doc: Any) -> Dict[str, Any]:
    """Read raw SolidWorks GetMassProperties() (12 floats) into structured SI dict.

    SW GetMassProperties() returns:
      [CoMx, CoMy, CoMz, Volume, SurfaceArea, Mass, Ixx, Iyy, Izz, Pxy, Pxz, Pyz]
    Note on SW convention:
      Elements 9,10,11 returned by ModelDoc2.GetMassProperties() are Lxy, Lxz, Lyz
      taken at the Center of Mass and aligned with the default output coordinate system.
      Verify sign carefully!
    """
    mp = get_com_member(doc, "GetMassProperties")
    if mp is None or len(mp) < 12:
        raise RuntimeError(f"GetMassProperties() returned invalid tuple: {mp}")
    vals = [float(v) for v in mp[:12]]
    return {
        "com_m": vals[0:3],
        "volume_m3": vals[3],
        "surface_area_m2": vals[4],
        "mass_kg": vals[5],
        "moments_diag_kgm2": vals[6:9],     # [Ixx, Iyy, Izz]
        "products_raw_kgm2": vals[9:12],    # [Ixy_raw, Ixz_raw, Iyz_raw]
    }


def set_shaded_with_edges(doc: Any) -> None:
    """Force Shaded With Edges display mode (DisplayMode=5) and hide ref planes for crisp rendering."""
    try:
        v = get_com_member(doc, "ActiveView")
        if v is not None:
            v.DisplayMode = 5  # swViewDisplayMode_ShadedWithEdges (verified on SW 2025)
    except Exception:
        pass
    try:
        # swDisplayPlanes = 19 (hide blue reference plane outlines in viewport/screenshots)
        doc.SetUserPreferenceToggle(19, False)
    except Exception:
        pass


def set_part_material_and_density(
    doc: Any,
    density_kg_m3: float,
    color_rgba_9: Sequence[float],
) -> Dict[str, Any]:
    """Apply appearance color and material density, verifying via GetMassProperties()."""
    # Clear any template-assigned database material so density override takes cleanly
    try:
        doc.SetMaterialPropertyName2("", "", "")
    except Exception:
        pass

    # swMaterialPropertyDensity = 7 (verified on SolidWorks 2025)
    for fn in (
        lambda: doc.SetUserPreferenceDoubleValue(7, float(density_kg_m3)),
        lambda: doc.Extension.SetUserPreferenceDouble(7, 0, float(density_kg_m3)),
    ):
        try:
            fn()
        except Exception:
            pass

    try:
        doc.MaterialPropertyValues = win32com.client.VARIANT(
            pythoncom.VT_ARRAY | pythoncom.VT_R8, [float(v) for v in color_rgba_9]
        )
    except Exception as exc:
        print(f"  [SW-COM] Warning setting MaterialPropertyValues: {exc}")

    set_shaded_with_edges(doc)
    doc.ForceRebuild3(False)
    mp = get_doc_mass_props(doc)
    vol = mp["volume_m3"]
    if vol <= 0.0:
        raise RuntimeError(f"Zero/negative solid volume after rebuild: {vol}")

    expected_mass = vol * float(density_kg_m3)
    if abs(mp["mass_kg"] - expected_mass) / max(expected_mass, 1e-9) > 0.02:
        # Fallback: IMassProperty override if UserPreference 197 did not apply
        try:
            ext_mp = get_com_member(doc.Extension, "CreateMassProperty")
            ext_mp.OverrideMass = True
            ext_mp.Mass = expected_mass
            doc.ForceRebuild3(False)
            mp = get_doc_mass_props(doc)
        except Exception as exc:
            print(f"  [SW-COM] Warning CreateMassProperty fallback: {exc}")

    return mp


def safe_save_as(doc: Any, output_path: Path | str) -> Path:
    """Save or export a SolidWorks document using Extension.SaveAs + file existence check."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    errors = byref_i4(0)
    warnings = byref_i4(0)
    ok = doc.Extension.SaveAs(
        str(out),
        0,              # swSaveAsCurrentVersion
        1,              # swSaveAsOptions_Silent
        callout_none(),
        errors,
        warnings,
    )
    if not ok or not out.exists() or out.stat().st_size == 0:
        raise RuntimeError(
            f"Extension.SaveAs failed for {out} (ok={ok}, err={errors.value}, warn={warnings.value})"
        )
    return out


def capture_views(
    doc: Any,
    out_dir: Path,
    prefix: str,
    views: Sequence[Tuple[str, str]] = (
        ("iso", "*Isometric"),
        ("top", "*Top"),
        ("front", "*Front"),
        ("right", "*Right"),
    ),
) -> List[Path]:
    """Capture named view PNG screenshots from an open Part or Assembly document."""
    out_dir.mkdir(parents=True, exist_ok=True)
    set_shaded_with_edges(doc)
    saved: List[Path] = []
    for tag, sw_view in views:
        png_path = out_dir / f"{prefix}_{tag}.png"
        try:
            doc.ShowNamedView2(sw_view, -1)
        except Exception:
            pass
        try:
            get_com_member(doc, "ViewZoomtofit2")
            get_com_member(doc, "GraphicsRedraw2")
        except Exception:
            pass

        # Prefer direct SaveAs(.png), fallback to SaveBMP + Pillow conversion
        ok_direct = False
        try:
            safe_save_as(doc, png_path)
            ok_direct = True
        except Exception:
            ok_direct = False

        if not ok_direct:
            bmp_path = out_dir / f"{prefix}_{tag}.bmp"
            try:
                doc.SaveBMP(str(bmp_path), 1600, 1000)
                if bmp_path.exists() and bmp_path.stat().st_size > 0:
                    with Image.open(bmp_path) as im:
                        im.save(png_path, format="PNG")
                    bmp_path.unlink(missing_ok=True)
            except Exception as exc:
                print(f"  [Screenshot] Warning capturing {png_path.name}: {exc}")
                continue

        if png_path.exists() and png_path.stat().st_size > 0:
            saved.append(png_path)
    return saved
