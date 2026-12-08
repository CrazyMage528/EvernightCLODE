# Фигурка-качалка v3: проиграть движение во Fusion (документ, собранный v3_build2.py).
# Двигает вхождения по позам из v3_fusion.json. CYCLES циклов по 54 кадра; в конце возвращает кадр 0.
import adsk.core, adsk.fusion, json, math, time

DATA = r'C:\Users\ursae\Desktop\Фигурка-качалка\tools\v3_fusion.json'
CYCLES = 3
DT = 1.0 / 30   # пауза между кадрами, с (реальный цикл 0.9 с)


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
                if name in D['pose']:
                    occ.transform = pose_matrix(*D['pose'][name][k])
            vp.refresh()
            adsk.doEvents()
            while time.time() - t0 < DT:
                adsk.doEvents()
    for name, occ in om.items():
        if name in D['pose']:
            occ.transform = pose_matrix(*D['pose'][name][0])
