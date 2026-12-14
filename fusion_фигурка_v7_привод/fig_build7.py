# Фигурка-качалка v7: магнитный фронт v6 + привод (одобренное движение mech v5, совпадение 0.000 мм).
# Мотор N20 за задней стенкой -> шестерня 10z (смещение +0.4) -> колесо 40z m1 на валу d3 (лыска).
# На валу: колесо (кривошип K1 кулисы), кривошип K2 (паз торса), эксцентрик K3 (тяга кос), двухгорбый кулачок (каретка).
# Каждая деталь фигурки = белый каркас (оси) + пластина с рисунком на двух магнитах d4x1 (ключ полярности как в v6).
# Стальные штифты: d2 привод, d3 оси/стойки/вал; запрессованы в деталь-хозяина (отверстие d-0.1), в остальных ходят.
# Оси: X вправо, Z вверх, -Y к зрителю. Компонент «уровень имя», положение = трансформация вхождения (поза кадра).
# Запуск во Fusion: «Сценарии и надстройки» -> скрипт -> Run. STAGE='all' строит всё в новом документе.
import adsk.core, adsk.fusion, json, math, os

FOLDER = r'C:\Users\ursae\Desktop\Фигурка-качалка\fusion_фигурка_v7_привод'
DATA = os.path.join(FOLDER, 'fig7.json')
STAGE = 'all'        # 'new' | 'parts' | 'extras' | 'decals' | 'all'
A, B = 0, 999        # range of components for 'parts'
FRAME = 16
DECALS = True

COLORS = {'leg': (250, 210, 200), 'hair': (240, 190, 210), 'dress': (60, 55, 60), 'white': (245, 245, 245), 'dark': (70, 65, 75),
          'wall': (250, 250, 250), 'box': (215, 205, 190), 'pin': (80, 80, 88), 'frame': (235, 240, 250), 'magnet': (150, 150, 160),
          'magN': (210, 40, 40), 'magS': (40, 80, 210), 'mech': (55, 60, 70), 'lever': (230, 130, 40), 'motor': (190, 190, 195)}

def P(x, y, yy=0.0):
    return adsk.core.Point3D.create(x / 10, yy / 10, y / 10)


def get_appearance(design, app, key):
    nm = 'fig_' + key
    ap = design.appearances.itemByName(nm)
    if ap:
        return ap
    base = None
    for i in range(app.materialLibraries.count):
        lib = app.materialLibraries.item(i)
        if 'ppearance' not in lib.name:
            continue
        for j in range(lib.appearances.count):
            a = lib.appearances.item(j)
            if 'Plastic' in a.name and 'Matte' in a.name:
                base = a
                break
        if base:
            break
    if base is None:
        return None
    ap = design.appearances.addByCopy(base, nm)
    r, g, b = COLORS[key]
    for pi in range(ap.appearanceProperties.count):
        pr = ap.appearanceProperties.item(pi)
        if isinstance(pr, adsk.core.ColorProperty) and pr.value:
            pr.value = adsk.core.Color.create(r, g, b, 0)
            break
    return ap


def sketch_polys(comp, polys):
    sk = comp.sketches.add(comp.xZConstructionPlane)
    sk.isComputeDeferred = True
    hole_lines = set()
    lines = sk.sketchCurves.sketchLines

    def draw(pts, is_hole):
        q = [sk.modelToSketchSpace(P(p[0], p[1])) for p in pts]
        first = lines.addByTwoPoints(q[0], q[1]); prev = first
        toks = [first]
        for i in range(1, len(q) - 1):
            ln = lines.addByTwoPoints(prev.endSketchPoint, q[i + 1]); prev = ln; toks.append(ln)
        toks.append(lines.addByTwoPoints(prev.endSketchPoint, first.startSketchPoint))
        if is_hole:
            for t in toks:
                hole_lines.add(t.entityToken)
    for poly in polys:
        draw(poly['ext'], False)
        for h in poly['holes']:
            draw(h, True)
    sk.isComputeDeferred = False
    profs = adsk.core.ObjectCollection.create()
    for pi in range(sk.profiles.count):
        pr = sk.profiles.item(pi)
        outer = [lp for lp in pr.profileLoops if lp.isOuter][0]
        ents = [c.sketchEntity.entityToken for c in outer.profileCurves]
        if all(e in hole_lines for e in ents):
            continue
        profs.add(pr)
    return sk, profs


def make_body(comp, polys, y0, y1):
    """XZ-sketch the polygons, extrude and move so the new bodies span Fusion Y in [y0, y1] (mm)"""
    sk, profs = sketch_polys(comp, polys)
    ext = comp.features.extrudeFeatures
    inp = ext.createInput(profs, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
    inp.setOneSideExtent(adsk.fusion.DistanceExtentDefinition.create(adsk.core.ValueInput.createByReal((y1 - y0) / 10)),
                         adsk.fusion.ExtentDirections.PositiveExtentDirection)
    f = ext.add(inp)
    bodies = [f.bodies.item(i) for i in range(f.bodies.count)]
    ymin = min(b.boundingBox.minPoint.y for b in bodies) * 10
    coll = adsk.core.ObjectCollection.create()
    for b in bodies:
        coll.add(b)
    tr = adsk.core.Matrix3D.create()
    tr.translation = adsk.core.Vector3D.create(0, (y0 - ymin) / 10, 0)
    mi = comp.features.moveFeatures.createInput2(coll)
    mi.defineAsFreeMove(tr)
    comp.features.moveFeatures.add(mi)
    sk.isVisible = False
    return bodies


def pose_matrix(x, y, a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    m = adsk.core.Matrix3D.create()
    m.setWithCoordinateSystem(adsk.core.Point3D.create(x / 10, 0, y / 10), adsk.core.Vector3D.create(c, 0, s),
                              adsk.core.Vector3D.create(0, 1, 0), adsk.core.Vector3D.create(-s, 0, c))
    return m


def front_face(comp, ymin):
    best = None
    for bi in range(comp.bRepBodies.count):
        for f in comp.bRepBodies.item(bi).faces:
            g = f.geometry
            if isinstance(g, adsk.core.Plane) and abs(abs(g.normal.y) - 1) < 1e-6 and abs(f.pointOnFace.y * 10 - ymin) < 1e-3:
                if best is None or f.area > best.area:
                    best = f
    return best


def occ_by_name(root):
    return {root.occurrences.item(i).component.name: root.occurrences.item(i) for i in range(root.occurrences.count)}


def set_frame(root, D, k):
    for name, occ in occ_by_name(root).items():
        c = D['comps'].get(name)
        if c and c['pose']:
            occ.transform = pose_matrix(*D['pose'][c['pose']][k])


def build_comp(root, design, app, name, c, pockets):
    occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
    comp = occ.component
    comp.name = name
    for spec in c['bodies']:
        make_body(comp, spec['polys'], spec['Y'][0], spec['Y'][1])
    for pk in pockets:
        if pk['comp'] != name:
            continue
        bodies = [comp.bRepBodies.item(i) for i in range(comp.bRepBodies.count)]
        tools = make_body(comp, pk['polys'], pk['Y'][0], pk['Y'][1])
        for b in bodies:
            if not b.isValid:
                continue
            tc = adsk.core.ObjectCollection.create()
            for t in tools:
                tc.add(t)
            ci = comp.features.combineFeatures.createInput(b, tc)
            ci.operation = adsk.fusion.FeatureOperations.CutFeatureOperation
            ci.isKeepToolBodies = True
            comp.features.combineFeatures.add(ci)
        for t in tools:
            t.deleteMe()
    ap = get_appearance(design, app, c['kind'])
    for bi in range(comp.bRepBodies.count):
        b = comp.bRepBodies.item(bi)
        b.name = name.split(' ', 1)[1]
        if ap:
            b.appearance = ap
    return occ


def add_decal(comp, dc, scale_k):
    ymin = dc['face_Y']
    face = front_face(comp, ymin)
    if face is None:
        return 'no front face'
    fn = os.path.join(FOLDER, 'decals', dc['file'])
    cx, cy = dc['center']
    pt = P(cx, cy, ymin)
    inp = comp.decals.createInput(fn, [face], pt)
    a = math.radians(dc['angle'])
    m = adsk.core.Matrix3D.create()
    xs, ys = dc['w'] * scale_k[0], dc['h'] * scale_k[1]
    m.setWithCoordinateSystem(pt, adsk.core.Vector3D.create(math.cos(a) * xs, 0, math.sin(a) * xs),
                              adsk.core.Vector3D.create(-math.sin(a) * ys, 0, math.cos(a) * ys), adsk.core.Vector3D.create(0, -1, 0))
    inp.transform = m
    inp.isChainFaces = bool(dc.get('chain'))     # без цепочки граней рисунок платья во Fusion не отображается (проверено)
    d = comp.decals.add(inp)
    d.name = 'рисунок'
    return d


def cyl(tbm, x, y, Y0, Y1, r):
    return tbm.createCylinderOrCone(P(x, y, Y0), r / 10, P(x, y, Y1), r / 10)


def run(_context: str):
    app = adsk.core.Application.get()
    D = json.load(open(DATA, encoding='utf-8'))
    if STAGE in ('new', 'all'):
        app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
        design = adsk.fusion.Design.cast(app.activeProduct)
        design.designType = adsk.fusion.DesignTypes.DirectDesignType
    design = adsk.fusion.Design.cast(app.activeProduct)
    root = design.rootComponent
    names = sorted(D['comps'], key=lambda n: (float(n.split()[0]), n))
    if STAGE in ('new', 'parts', 'all'):
        have = occ_by_name(root)
        for name in names[A:B]:
            if name not in have:
                build_comp(root, design, app, name, D['comps'][name], D['pockets'])
        print('components:', root.occurrences.count, 'of', len(names))
    if STAGE in ('extras', 'all'):
        tbm = adsk.fusion.TemporaryBRepManager.get()
        om = occ_by_name(root)
        pap, map_ = get_appearance(design, app, 'pin'), get_appearance(design, app, 'magnet')
        for q in D['pins']:
            if q['comp'] not in om: continue
            comp = om[q['comp']].component
            if any(comp.bRepBodies.item(j).name == 'штифт ' + q['name'] for j in range(comp.bRepBodies.count)):
                continue
            x, y = q['pt']
            b = comp.bRepBodies.add(cyl(tbm, x, y, q['Y'][0], q['Y'][1], q['r']))
            b.name = 'штифт ' + q['name']
            if pap: b.appearance = pap
        have_mag = {n for n, o in om.items() if any(o.component.bRepBodies.item(j).name.startswith('магнит') for j in range(o.component.bRepBodies.count))}
        for i, mg in enumerate(D['magnets']):
            if mg['comp'] in have_mag:
                continue
            comp = om[mg['comp']].component
            x, y = mg['pt']
            b = comp.bRepBodies.add(cyl(tbm, x, y, mg['Y'][0], mg['Y'][1], mg['r']))
            pole = mg.get('pole', 'N')
            b.name = 'магнит %s к стыку' % pole       # красный: к стыку каркас/рисунок обращён N, синий: S
            ap = get_appearance(design, app, 'mag' + pole)
            if ap: b.appearance = ap
        if 'корпус' not in om:
            occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
            comp = occ.component
            comp.name = 'корпус'
            bap = get_appearance(design, app, 'box')
            for bl in D['blocks']:
                (x0, x1), (y0, y1), (Y0, Y1) = bl['x'], bl['y'], bl['Y']
                c = P((x0 + x1) / 2, (y0 + y1) / 2, (Y0 + Y1) / 2)
                obb = adsk.core.OrientedBoundingBox3D.create(c, adsk.core.Vector3D.create(1, 0, 0), adsk.core.Vector3D.create(0, 1, 0),
                                                             (x1 - x0) / 10, (Y1 - Y0) / 10, (y1 - y0) / 10)
                b = comp.bRepBodies.add(tbm.createBox(obb))
                b.name = bl['name']
                ap = get_appearance(design, app, 'motor') if 'мотор' in bl['name'] else bap
                if ap: b.appearance = ap
        print('pins', len(D['pins']), 'magnets', len(D['magnets']))
    if STAGE in ('decals', 'all') and DECALS:
        om = occ_by_name(root)
        n = 0
        for name, dc in D['decals'].items():
            comp = om[name].component
            if comp.decals.count:
                continue
            r = add_decal(comp, dc, D.get('decal_scale', [0.1, 0.1]))
            n += 0 if isinstance(r, str) else 1
        print('decals', n)
    set_frame(root, D, FRAME)
    app.activeViewport.fit()
