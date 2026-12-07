"""Download official Google DeepMind mujoco_menagerie Franka Emika Panda meshes & MJCF."""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path
import mujoco


def main() -> None:
    raw_base = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/franka_emika_panda"
    dst = Path(__file__).resolve().parent.parent / "envs" / "assets" / "franka_emika_panda"
    (dst / "assets").mkdir(parents=True, exist_ok=True)

    xml_path = dst / "panda.xml"
    print(f"Downloading {raw_base}/panda.xml ...")
    urllib.request.urlretrieve(f"{raw_base}/panda.xml", xml_path)
    xml_txt = xml_path.read_text(encoding="utf-8")

    files = sorted(set(re.findall(r'file="([^"]+\.(?:obj|stl))"', xml_txt)))
    print(f"Found {len(files)} official mesh files. Downloading...")
    for i, fn in enumerate(files, 1):
        out = dst / "assets" / fn
        if not out.exists():
            urllib.request.urlretrieve(f"{raw_base}/assets/{fn}", out)
        if i % 10 == 0 or i == len(files):
            print(f"  [{i}/{len(files)}] {fn}")

    m = mujoco.MjModel.from_xml_path(str(xml_path))
    print(f"SUCCESS! Official Menagerie Franka Panda compiled: nq={m.nq}, nu={m.nu}, nmesh={m.nmesh}")


if __name__ == "__main__":
    main()
