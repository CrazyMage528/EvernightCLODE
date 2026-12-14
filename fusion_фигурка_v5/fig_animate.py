# Фигурка-качалка, итоговая версия: проиграть движение во Fusion (документ, собранный fig_build.py).
# CYCLES циклов по 54 кадра; в конце ставит кадр 16 (поза рисунка).
import adsk.core, adsk.fusion, json, math, time, os

FOLDER = r'C:\Users\ursae\Desktop\Фигурка-качалка\fusion_фигурка_v5'
DATA = os.path.join(FOLDER, 'fig_fusion.json')
CYCLES = 3
DT = 0.9 / 54          # реальный цикл 0.9 с


def pose_matrix(x, y, a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    m = adsk.core.Matrix3D.create()
    m.setWithCoordinateSystem(adsk.core.Point3D.create(x / 10, 0, y / 10), adsk.core.Vector3D.create(c, 0, s),
                              adsk.core.Vector3D.create(0, 1, 0), adsk.core.Vector3D.create(-s, 0, c))
    return m


def run(_context: str):
    app = adsk.core.Application.get()
    D = json.load(open(DATA, encoding='utf-8'))
    root = adsk.fusion.Design.cast(app.activeProduct).rootComponent
    om = {}
    for i in range(root.occurrences.count):
        o = root.occurrences.item(i)
        if ' ' in o.component.name:
            om[o.component.name.split(' ', 1)[1]] = o
    vp = app.activeViewport
    for c in range(CYCLES):
        for k in range(D['N']):
            t0 = time.time()
            for name, occ in om.items():
                if name in D['pose'] and D['parts'].get(name, {}).get('driver'):
                    occ.transform = pose_matrix(*D['pose'][name][k])
            vp.refresh()
            adsk.doEvents()
            while time.time() - t0 < DT:
                adsk.doEvents()
    for name, occ in om.items():
        if name in D['pose'] and D['parts'].get(name, {}).get('driver'):
            occ.transform = pose_matrix(*D['pose'][name][16])
