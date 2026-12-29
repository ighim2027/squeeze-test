"""Printable parts for the probe and the gel mold (mm). python make_cad.py writes STL files and checks that they are watertight.
These are designs. Nothing here has been printed or tested yet. z = 0 is the pressing face of the tip."""
import trimesh, numpy as np
from trimesh.creation import box, cylinder, revolve
D = lambda a, *b: trimesh.boolean.difference([a, *b], engine="manifold"); U = lambda *a: trimesh.boolean.union(list(a), engine="manifold")
def bx(x0, x1, y0, y1, z0, z1): m = box((x1 - x0, y1 - y0, z1 - z0)); m.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)); return m
def cyl(r, z0, z1, x=0, y=0): m = cylinder(r, z1 - z0, sections=96); m.apply_translation((x, y, (z0 + z1) / 2)); return m
def rod(r, y0, y1, x, z): m = cylinder(r, y1 - y0, sections=64); m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0))); m.apply_translation((x, (y0 + y1) / 2, z)); return m
PINS = [(x, y) for x in (-5.5, 5.5) for y in (-5.5, 5.5)]; GX = 10.5                       # four contacts in an 11 mm square; two guide screws at x = +-10.5
def tip():      # 10 mm flat face with a 1 mm rounded edge, so it can't cut the latex. Two M3 screws come down through the load cell; two more hang below as guides.
    a = np.linspace(0, np.pi / 2, 13); m = U(revolve(np.r_[[[0, 0]], np.c_[4 + np.sin(a), 1 - np.cos(a)], [[5, 19], [0, 19]]], sections=128), bx(-15, 15, -7, 7, 18, 30))
    return D(m, cyl(1.25, 20, 31, 0, -3), cyl(1.25, 20, 31, 0, 3), cyl(1.25, 17, 27, GX), cyl(1.25, 17, 27, -GX))
def ring():     # rests on the gel by its own few grams and slides on the guide screws, so the load cell feels only the tip
    m = U(cyl(12, 1, 4), bx(-GX, GX, -4.2, 4.2, 1, 4), *[cyl(4.2, 1, 10, s * GX) for s in (-1, 1)], *[cyl(1.9, 1, 9, x, y) for x, y in PINS])
    return D(m, cyl(5.4, 0, 11), *[cyl(.55, 0, 11, x, y) for x, y in PINS], *[cyl(3.1, 0, 8, s * GX) for s in (-1, 1)], *[cyl(1.7, 0, 11, s * GX) for s in (-1, 1)])
RODS = [(-14, 6.5), (-7, 6.5), (7, 6.5), (14, 6.5), (-4, 14), (4, 14)]                       # (across, depth under the pressed face), same as in the computer model
def mold():     # 90 x 60 x 35 mm inside. The gel's pressed face forms on the smooth floor. Six 4 mm rods slide out after it sets.
    return D(D(bx(-34, 34, -49, 49, 0, 39), bx(-30, 30, -45, 45, 4, 40)), *[rod(2.1, -55, 55, x, 4 + d) for x, d in RODS])
def cell():     # TAL221 500 g load cell, from its data sheet, only for the drawing
    return D(U(bx(-3.5, 7, -6, 6, 30, 36), bx(33, 43.5, -6, 6, 30, 36), bx(6.9, 33.1, -4.5, 4.5, 30, 36)), rod(2.2, -9, 9, 12, 33), rod(2.2, -9, 9, 28, 33), bx(12, 28, -9, 9, 31.6, 34.4), *[cyl(1.6, 29, 37, x, y) for x in (0, 40) for y in (-3, 3)])
def arm():      # the end holes get drilled to match the printer's head once we have it
    return D(U(bx(33.5, 52, -8, 8, 36, 42), bx(47, 52, -14, 14, 36, 72)), *[cyl(1.7, 35, 43, 40, y) for y in (-3, 3)], *[bx(46, 53, y - 1.7, y + 1.7, 52, 66) for y in (-9, 9)])
if __name__ == "__main__":
    for n, m in (("tip", tip()), ("electrode_ring", ring()), ("arm", arm()), ("six_channel_mold", mold())): m.export(n + ".stl"); print(f"{n}: watertight {m.is_watertight}, one piece {len(m.split()) == 1}, size {np.round(m.extents, 1)} mm, {m.volume / 1000:.2f} cm3, {m.volume / 1000 * 1.27:.1f} g if solid PETG")
