#!/usr/bin/env python3
"""Builds a "painted" FR5 URDF for the Rerun view: the orange ring on the cap of
each joint cylinder becomes its own mesh with its own colour; the tool flange
(wrist3_link) is silver; the upperarm tube-to-collar chamfers are grey.

Input  (from spectra/scripts/get_fairino_urdf.sh, never modified):
    spectra/acquisition/fairino_description/urdf/fairino5_v6.urdf
    spectra/acquisition/fairino_description/meshes/fairino5_v6/*.STL
Output:
    spectra/acquisition/fairino_description/urdf/fairino5_v6_painted.urdf
    spectra/acquisition/fairino_description/meshes/fairino5_v6_painted/<link>_{body,ring}.stl

Only <visual> changes: <collision> keeps the original meshes, so the collision
checks are unaffected. The ring = the raised outer rim of the cap (with its
screws) found from the mesh geometry:
  - shoulder, forearm, wrist1, wrist2: the cap is a separate solid in the STL;
    the ring is the part of it beyond a radius from the cap axis;
  - upperarm: both caps are fused to the body; the ring is selected around the
    two end axes above the cylinder wall, minus the flat inner disk.

Sticker: an image wrapped around the middle of the forearm tube (or the
upperarm: --sticker-link), a textured .glb cylinder patch 0.3 mm outside the
tube's facet corners. Default image: spectra/acquisition/assets/sticker.png
(transparent pixels get no geometry: the arm shows through), else a dummy
test pattern; --no-sticker leaves it out.

    uv run python spectra/scripts/paint_fr5_urdf.py [--sticker IMG] [--sticker-link forearm_link]
        [--sticker-length-mm 200] [--sticker-facing-deg 270] [--no-sticker]
"""
from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

DESC = Path(__file__).resolve().parents[2] / "spectra" / "acquisition" / "fairino_description"
SRC_URDF = DESC / "urdf" / "fairino5_v6.urdf"
DST_URDF = DESC / "urdf" / "fairino5_v6_painted.urdf"
SRC_MESH = DESC / "meshes" / "fairino5_v6"
DST_DIR = "fairino5_v6_painted"
PKG = "package://fairino_description/meshes/"

BODY_RGBA = "0.89804 0.91765 0.92941 1"      # the URDF's own grey


def _srgb(r: int, g: int, b: int) -> str:
    """URDF rgba from an on-screen sRGB colour: Rerun reads URDF colours as
    linear and converts them to sRGB (0.678 would show as 215, not 173)."""
    def lin(c):
        c /= 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return " ".join(f"{lin(c):.5f}" for c in (r, g, b)) + " 1"


RING_RGBA = _srgb(173, 44, 0)                 # orange joint rings
SILVER_RGBA = _srgb(170, 172, 176)            # tool flange
CHAMFER_RGBA = _srgb(120, 122, 126)           # upperarm tube -> collar cones
PART_RGBA = {"ring": RING_RGBA, "chamfer": CHAMFER_RGBA}
# whole links in a colour other than the body grey
LINK_RGBA = {"wrist3_link": SILVER_RGBA}

# separate cap solid: ring = cap faces at radius >= r_in (m) from the cap axis
CAP_RING_R_IN = {"shoulder_link": 0.046, "forearm_link": 0.030,
                 "wrist1_link": 0.030, "wrist2_link": 0.030}
# upperarm: both caps fused; end axes along z at these (x, y)
UPPERARM_ENDS = [(0.0, 0.0), (-0.425, 0.0)]
# upperarm tube (axis along x, at y=0 z=UPPERARM_TUBE_Z) flares from r 44.4 to
# the collar r 57 mm in a ~35 deg cone, 80-93 mm from each joint axis
UPPERARM_TUBE_Z = 0.138
UPPERARM_CONE = dict(dx=(0.0795, 0.0935), r=(0.0446, 0.0575))


def _cap_ring(m: trimesh.Trimesh, r_in: float) -> np.ndarray:
    """Face indices (in m) of the rim of the separate cap solid."""
    labels = trimesh.graph.connected_component_labels(m.face_adjacency, len(m.faces))
    ids, counts = np.unique(labels, return_counts=True)
    order = ids[np.argsort(-counts)]
    cap = np.flatnonzero(labels == order[1])          # 2nd largest = the cap
    if len(cap) < 1000:
        raise RuntimeError(f"no cap solid found (2nd component has {len(cap)} faces)")
    n, a = m.face_normals[cap], m.area_faces[cap]
    _, v = np.linalg.eigh((n * a[:, None]).T @ n)
    axis = v[:, -1]                                   # dominant normal = cap axis
    ctr = m.vertices[np.unique(m.faces[cap])].mean(0)
    p = m.triangles_center[cap] - ctr
    h = p @ axis
    r = np.linalg.norm(p - np.outer(h, axis), axis=1)
    # the flat inner disk (largest axial plane) is fanned with long triangles
    # that cross r_in: keep it all grey, so the ring's inner edge is clean
    axial = np.abs(n @ axis) > 0.95
    hq = np.round(h / 5e-5).astype(int)
    planes, inv = np.unique(hq[axial], return_inverse=True)
    disk = planes[np.argmax(np.bincount(inv, weights=a[axial]))]
    in_disk = axial & (np.abs(hq - disk) <= 1)
    return cap[(r >= r_in) & ~in_disk]


def _upperarm_rings(m: trimesh.Trimesh) -> np.ndarray:
    tc, n = m.triangles_center, m.face_normals
    flat_disk = (np.abs(n[:, 2]) > 0.95) & (np.abs(tc[:, 2] - 0.2029) < 0.00005)
    sel = np.zeros(len(m.faces), bool)
    for x, y in UPPERARM_ENDS:
        r = np.hypot(tc[:, 0] - x, tc[:, 1] - y)
        sel |= (r < 0.060) & (r >= 0.0455) & (tc[:, 2] >= 0.1990) & ~flat_disk
    return np.flatnonzero(sel)


def _upperarm_chamfers(m: trimesh.Trimesh) -> np.ndarray:
    tc, n = m.triangles_center, m.face_normals
    dx = np.min(np.abs(tc[:, [0]] - np.array([[x for x, _ in UPPERARM_ENDS]])), axis=1)
    r = np.hypot(tc[:, 1], tc[:, 2] - UPPERARM_TUBE_Z)
    nx = np.abs(n[:, 0])
    (d0, d1), (r0, r1) = UPPERARM_CONE["dx"], UPPERARM_CONE["r"]
    return np.flatnonzero((dx >= d0) & (dx <= d1) & (r >= r0) & (r <= r1)
                          & (nx > 0.3) & (nx < 0.98))


def part_faces(link: str, m: trimesh.Trimesh) -> dict[str, np.ndarray]:
    """{part name: face indices} of the painted parts of a link (rest = body)."""
    if link in CAP_RING_R_IN:
        return {"ring": _cap_ring(m, CAP_RING_R_IN[link])}
    if link == "upperarm_link":
        return {"ring": _upperarm_rings(m), "chamfer": _upperarm_chamfers(m)}
    return {}


def _visual(origin: ET.Element | None, mesh: str, rgba: str, name: str) -> ET.Element:
    vis = ET.Element("visual", name=name)
    if origin is not None:
        vis.append(origin)
    geo = ET.SubElement(vis, "geometry")
    ET.SubElement(geo, "mesh", filename=PKG + f"{DST_DIR}/{mesh}")
    mat = ET.SubElement(vis, "material", name=f"{name}_mat")
    ET.SubElement(mat, "color", rgba=rgba)
    return vis


# tubes that can carry the sticker (link frame, axis along x): the sticker
# radius is 0.3 mm outside the facet corners, the length fits between collars
STICKER_TUBES = {
    # 54 facets, corners r 40.0 mm, clean from x -78 to -346 mm
    "forearm_link": dict(yz=(0.0, 0.0), r=0.0403, x_mid=-0.212, max_len=0.250, facing=270.0,
                         rotate=180),
    # 18 facets, corners r 45.0 mm, from x -89.8 to -335.2 mm
    "upperarm_link": dict(yz=(0.0, UPPERARM_TUBE_Z), r=0.0453, x_mid=-0.2125, max_len=0.230,
                          facing=90.0, rotate=0),
}
STICKER_LINK = "forearm_link"
#: default image (versioned); without it a dummy test pattern is used
STICKER_IMAGE = DESC.parent / "assets" / "sticker.png"
#: transparent images: the sticker is cut to the opaque pixels on a grid of
#: this many cells across (200 mm / 500 = 0.4 mm)
STICKER_CELLS = 500


def _dummy_sticker(path: Path) -> Path:
    """A test pattern: grid, border, title, arrows that show the orientation."""
    from PIL import Image, ImageDraw, ImageFont
    w, h = 1400, 1000
    img = Image.new("RGB", (w, h), (20, 24, 32))
    d = ImageDraw.Draw(img)
    for x in range(0, w, 100):
        d.line([(x, 0), (x, h)], fill=(50, 60, 75), width=2)
    for y in range(0, h, 100):
        d.line([(0, y), (w, y)], fill=(50, 60, 75), width=2)
    d.rectangle([0, 0, w - 1, h - 1], outline=(173, 44, 0), width=24)

    def font(sz):
        try:
            return ImageFont.load_default(size=sz)
        except TypeError:                     # Pillow < 10.1
            return ImageFont.load_default()
    d.text((w / 2, h * 0.36), "SPECTRA", font=font(230), fill=(240, 240, 240), anchor="mm")
    d.text((w / 2, h * 0.60), "BREAST", font=font(150), fill=(173, 44, 0), anchor="mm")
    d.text((w / 2, h * 0.80), "dummy sticker - replace with --sticker IMG",
           font=font(48), fill=(150, 160, 175), anchor="mm")
    d.text((60, 60), "TOP-LEFT", font=font(44), fill=(0, 200, 180))
    d.polygon([(w - 60, h / 2), (w - 140, h / 2 - 50), (w - 140, h / 2 + 50)], fill=(0, 200, 180))
    img.save(path)
    return path


def make_sticker(image: Path, out: Path, tube: dict, length: float, facing_deg: float,
                 rotate: int = 0) -> str:
    """Writes the sticker .glb (link frame, metres). The image's width runs
    along the tube (left -> right = +x -> -x, i.e. from the link's joint
    towards the next one), its height around it; the arc follows the image
    aspect ratio (at most 360 deg)."""
    R, (yc, zc) = tube["r"], tube["yz"]
    from PIL import Image
    img = Image.open(image)
    rgba = np.asarray(img.convert("RGBA"))
    if rotate % 360 == 180:                     # in the sticker's plane
        rgba = rgba[::-1, ::-1]
    H, W = rgba.shape[:2]
    alpha = rgba[..., 3] >= 128
    length = min(length, tube["max_len"])
    arc = min(length * H / W, 2 * np.pi * R * 0.999)
    theta = arc / R
    if alpha.all():
        # opaque image: one patch, straight along x, 3 deg steps around
        cols, rows = 1, max(8, int(np.degrees(theta) / 3))
        keep = np.ones((rows, cols), bool)
        tex = rgba[..., :3]
    else:
        # transparent pixels: no geometry there, the arm shows through.
        # Cells of `step` px (~0.4 mm), kept where the logo is mostly opaque.
        step = max(1, int(np.ceil(W / STICKER_CELLS)))
        cols, rows = int(np.ceil(W / step)), int(np.ceil(H / step))
        pad = np.zeros((rows * step, cols * step), bool)
        pad[:H, :W] = alpha
        keep = pad.reshape(rows, step, cols, step).mean((1, 3)) >= 0.5
        # bleed the logo colours into the transparent pixels, so the texture
        # filtering at the cut edges does not pull in their (black/white) RGB
        from scipy import ndimage
        _, (iy, ix) = ndimage.distance_transform_edt(~alpha, return_indices=True)
        tex = rgba[..., :3][iy, ix]
    img = Image.fromarray(np.ascontiguousarray(tex), "RGB")
    # vertex grid: (cols+1) x (rows+1); u = image left -> right, v = bottom -> top
    u = np.minimum(np.arange(cols + 1) / cols, 1.0)
    v = 1.0 - np.minimum(np.arange(rows + 1) / rows, 1.0)    # image row 0 = top
    U, V = np.meshgrid(u, v, indexing="xy")                   # [row, col]
    x = tube["x_mid"] + (0.5 - U) * length                   # image left = +x side
    phi = np.radians(facing_deg) + (V - 0.5) * theta         # around x, from +y to +z
    y = yc + R * np.cos(phi)
    z = zc + R * np.sin(phi)
    verts = np.stack([x, y, z], -1).reshape(-1, 3)
    uv = np.stack([U, V], -1).reshape(-1, 2)
    r_, c_ = np.nonzero(keep)
    a = r_ * (cols + 1) + c_                                   # top-left of each cell
    b, c, d = a + 1, a + cols + 2, a + cols + 1                # top-right, bottom-right, bottom-left
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    used = np.unique(faces)
    remap = np.full(len(verts), -1)
    remap[used] = np.arange(len(used))
    verts, uv, faces = verts[used], uv[used], remap[faces]
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img, metallicFactor=0.0,
                                              roughnessFactor=0.8, doubleSided=False)
    mesh = trimesh.Trimesh(verts, faces, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uv, material=mat))
    radial = mesh.triangles_center.copy()
    radial[:, 0] = 0.0
    radial[:, 1] -= yc
    radial[:, 2] -= zc
    if np.mean(np.einsum("ij,ij->i", mesh.face_normals, radial) > 0) < 0.5:
        mesh.faces = mesh.faces[:, ::-1]                      # normals outward
    mesh.export(out)
    return (f"sticker {length * 1e3:.0f} x {arc * 1e3:.0f} mm ({np.degrees(theta):.0f} deg, "
            f"{len(mesh.faces)} faces)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sticker", type=Path,
                    help="sticker image (default: spectra/acquisition/assets/"
                         "sticker.png, else a dummy)")
    ap.add_argument("--sticker-link", choices=sorted(STICKER_TUBES), default=STICKER_LINK,
                    help=f"link that carries it (default {STICKER_LINK})")
    ap.add_argument("--sticker-length-mm", type=float, default=200.0,
                    help="along the tube, max 250 forearm / 230 upperarm (default 200)")
    ap.add_argument("--sticker-facing-deg", type=float, default=None,
                    help="centre of the sticker around the tube: 0=+y, 90=+z, 270=-z "
                         "(link frame; default 270 forearm, 90 upperarm)")
    ap.add_argument("--sticker-rotate", type=int, choices=(0, 180), default=None,
                    help="turn the image in the sticker's plane (default 180 forearm, 0 upperarm)")
    ap.add_argument("--no-sticker", action="store_true")
    args = ap.parse_args()
    if not SRC_URDF.exists():
        print(f"missing {SRC_URDF}: run spectra/scripts/get_fairino_urdf.sh first", file=sys.stderr)
        return 1
    out_dir = DESC / "meshes" / DST_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*_sticker.glb"):           # the sticker may have moved
        old.unlink()
    tree = ET.parse(SRC_URDF)
    for link in tree.getroot().iter("link"):
        name = link.get("name")
        vis = link.find("visual")
        if vis is None:
            continue
        m = trimesh.load(SRC_MESH / f"{name}.STL", force="mesh")
        parts = {k: v for k, v in part_faces(name, m).items() if len(v)}
        origin = vis.find("origin")
        idx = list(link).index(vis)
        link.remove(vis)
        taken = np.zeros(len(m.faces), bool)
        visuals, info = [], []
        for part, faces in parts.items():
            faces = faces[~taken[faces]]              # a face belongs to one part
            taken[faces] = True
            m.submesh([faces], append=True).export(out_dir / f"{name}_{part}.stl")
            visuals.append(_visual(origin, f"{name}_{part}.stl", PART_RGBA[part], part))
            info.append(f"{part} {len(faces)}")
        m.submesh([np.flatnonzero(~taken)], append=True).export(out_dir / f"{name}_body.stl")
        rgba = LINK_RGBA.get(name, BODY_RGBA)
        visuals.insert(0, _visual(origin, f"{name}_body.stl", rgba, "body"))
        if name == args.sticker_link and not args.no_sticker:
            image = args.sticker or (STICKER_IMAGE if STICKER_IMAGE.exists()
                                     else _dummy_sticker(out_dir / "sticker_dummy.png"))
            info.append(make_sticker(image, out_dir / f"{name}_sticker.glb", STICKER_TUBES[name],
                                     args.sticker_length_mm / 1000.0,
                                     STICKER_TUBES[name]["facing"] if args.sticker_facing_deg is None
                                     else args.sticker_facing_deg,
                                     STICKER_TUBES[name]["rotate"] if args.sticker_rotate is None
                                     else args.sticker_rotate))
            # white: the URDF colour multiplies the texture
            visuals.append(_visual(origin, f"{name}_sticker.glb", "1 1 1 1", "sticker"))
        for k, v in enumerate(visuals):
            link.insert(idx + k, v)
        print(f"  {name:15s} body {int((~taken).sum())}" + "".join(f" + {s}" for s in info)
              + ("" if rgba == BODY_RGBA else f" (body {rgba})"))
    ET.indent(tree)
    tree.write(DST_URDF, encoding="utf-8", xml_declaration=True)
    print(f"painted URDF: {DST_URDF}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
