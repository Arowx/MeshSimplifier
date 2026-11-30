import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)
import trimesh, numpy as np
ASSETS = {  # file, geometry name (None = largest)
 'Duck':('Duck',None), 'BoomBox':('BoomBox',None), 'DamagedHelmet':('DamagedHelmet',None),
 'CesiumMan':('CesiumMan',None), 'BarramundiFish':('BarramundiFish',None), 'WaterBottle':('WaterBottle',None),
 'Corset':('Corset',None), 'AntiqueCamera':('AntiqueCamera','camera_uv'),
 'Lantern':('Lantern','LanternPole_Lantern'), 'SheenChairWood':('SheenChair','SheenChair_wood'),
 'ToyCar':('ToyCar','ToyCar'),
}
def load(name):
    if name.endswith("_x4"):   # loop-subdivided copy (UVs and normals interpolated): large textured test meshes
        V, F, uv, N, tex = load(name[:-3])
        V, F, attr = trimesh.remesh.subdivide(V, F, vertex_attributes={"uv": uv, "n": N})
        return np.asarray(V), np.asarray(F), np.asarray(attr["uv"]), np.asarray(attr["n"]), tex
    f, g = ASSETS[name]
    s = trimesh.load(os.path.join(HERE, 'assets', f'{f}.glb'), process=False)
    geo = s.geometry
    m = geo[g] if g else max(geo.values(), key=lambda x: len(x.faces))
    V = np.asarray(m.vertices, float); F = np.asarray(m.faces, np.int64)
    uv = np.asarray(m.visual.uv, float)
    N = np.asarray(m.vertex_normals, float)
    mat = m.visual.material
    tex = getattr(mat, 'baseColorTexture', None) or getattr(mat, 'image', None)
    tex = np.asarray(tex.convert('RGB'), np.float32) / 255.0 if tex is not None else None
    return V, F, uv, N, tex
