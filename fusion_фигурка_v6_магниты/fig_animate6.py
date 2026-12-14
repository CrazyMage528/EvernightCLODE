# Фигурка-качалка v6: проиграть движение во Fusion (документ, собранный fig_build6.py).
# CYCLES циклов по 54 кадра; в конце ставит кадр 16 (поза рисунка).
import adsk.core, adsk.fusion, json, math, time, os

FOLDER = r'C:\Users\ursae\Desktop\Фигурка-качалка\fusion_фигурка_v6_магниты'
DATA = os.path.join(FOLDER, 'fig6.json')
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
    om = []                                   # (occurrence, moving part): каркас и рисунок одной детали двигаются вместе
    for i in range(root.occurrences.count):
        o = root.occurrences.item(i)
        c = D['comps'].get(o.component.name)
        if c and c['part']:
            om.append((o, c['part']))
    vp = app.activeViewport
    for c in range(CYCLES):
        for k in range(D['N']):
            t0 = time.time()
            for occ, p in om:
                occ.transform = pose_matrix(*D['pose'][p][k])
            vp.refresh()
            adsk.doEvents()
            while time.time() - t0 < DT:
                adsk.doEvents()
    for occ, p in om:
        occ.transform = pose_matrix(*D['pose'][p][16])
