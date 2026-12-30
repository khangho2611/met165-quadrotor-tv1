"""Build isolated CAD V3 (centered payload baseline + dry-only STL for MuJoCo)."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import params
import sw_utils
from builders import build_assembly, build_parts


def main() -> int:
    sw_app = None
    try:
        sw_app = sw_utils.connect_sw()
        print(f"[V3] Output root: {params.CAD_ROOT}")
        print(f"[V3] Payload baseline FLU: {params.PAYLOAD_CENTER_FLU_MM} mm")
        part_telemetry = build_parts.build_all_parts(sw_app)
        summary = build_assembly.build_assembly_and_exports(sw_app, part_telemetry)
        print(
            f"[V3] DONE. interference_count={summary.get('interference_count')}, "
            f"external_reference_count={summary.get('external_reference_count')}"
        )
        return 0
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        sw_utils.disconnect_sw(sw_app)


if __name__ == "__main__":
    raise SystemExit(main())
