# Фигурка-качалка, механизм v3 (архитектура с панелью): сборка во Fusion из v3_fusion.json.
# Каждая деталь — отдельный компонент «±zz имя»; геометрия в системе детали, положение — трансформация вхождения.
# Оси: X вправо, Z вверх, -Y к зрителю. Слой z занимает Y в [-z*3-2.5, -z*3] мм.
# Запуск: STAGE='all' — новый документ и всё сразу (из «Сценарии и надстройки» во Fusion).
# Частями (для удалённого запуска): 'new' (новый документ + детали [A:B]), 'parts' (детали [A:B]), 'pins' (штифты, корпус, кадр 0).
import adsk.core, adsk.fusion, json, math

DATA = r'C:\Users\ursae\Desktop\Фигурка-качалка\tools\v3_fusion.json'
STAGE = 'all'
A, B = 0, 999
FRAME = 0

COLORS = {'front': (235, 235, 235), 'back': (120, 170, 220), 'gear': (230, 180, 90), 'wall': (250, 250, 250),
          'link': (200, 120, 120), 'pin': (80, 80, 88), 'motor': (50, 50, 50), 'box': (215, 205, 190)}


def P(x, y, yy=0.0):
    return adsk.core.Point3D.create(x / 10, yy / 10, y / 10)


def get_appearance(design, app, key):
    nm = 'v3_' + key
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


def occ_map(root):
    m = {}
    for i in range(root.occurrences.count):
        o = root.occurrences.item(i)
        nm = o.component.name
        if ' ' in nm:
            m[nm.split(' ', 1)[1]] = o
    return m


def build_part(root, design, app, name, part, PITCH, T):
    z = part['z']
    occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
    comp = occ.component
    comp.name = '%+03d %s' % (z, name)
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
    for poly in part['polys']:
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
    ext = comp.features.extrudeFeatures
    inp = ext.createInput(profs, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
    inp.setOneSideExtent(adsk.fusion.DistanceExtentDefinition.create(adsk.core.ValueInput.createByReal(T / 10)),
                         adsk.fusion.ExtentDirections.PositiveExtentDirection)
    f = ext.add(inp)
    ymin = min(f.bodies.item(i).boundingBox.minPoint.y for i in range(f.bodies.count)) * 10
    coll = adsk.core.ObjectCollection.create()
    for bi in range(f.bodies.count):
        coll.add(f.bodies.item(bi))
    tr = adsk.core.Matrix3D.create()
    tr.translation = adsk.core.Vector3D.create(0, (-z * PITCH - T - ymin) / 10, 0)
    mi = comp.features.moveFeatures.createInput2(coll)
    mi.defineAsFreeMove(tr)
    comp.features.moveFeatures.add(mi)
    for bi in range(comp.bRepBodies.count):
        comp.bRepBodies.item(bi).name = name
    ap = get_appearance(design, app, part['kind'])
    if ap:
        for bi in range(comp.bRepBodies.count):
            comp.bRepBodies.item(bi).appearance = ap
    sk.isVisible = False
    return occ


def pose_matrix(x, y, a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    m = adsk.core.Matrix3D.create()
    m.setWithCoordinateSystem(adsk.core.Point3D.create(x / 10, 0, y / 10), adsk.core.Vector3D.create(c, 0, s),
                              adsk.core.Vector3D.create(0, 1, 0), adsk.core.Vector3D.create(-s, 0, c))
    return m


def set_frame(root, D, k):
    for name, occ in occ_map(root).items():
        if name in D['pose']:
            x, y, a = D['pose'][name][k]
            occ.transform = pose_matrix(x, y, a)


def run(_context: str):
    app = adsk.core.Application.get()
    D = json.load(open(DATA, encoding='utf-8'))
    PITCH, T = D['PITCH'], D['T']
    if STAGE in ('new', 'all'):
        app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
        design = adsk.fusion.Design.cast(app.activeProduct)
        design.designType = adsk.fusion.DesignTypes.DirectDesignType
    design = adsk.fusion.Design.cast(app.activeProduct)
    root = design.rootComponent
    order = sorted(D['parts'].items(), key=lambda kv: (kv[1]['z'], kv[0]))
    if STAGE in ('new', 'parts', 'all'):
        have = occ_map(root)
        for name, part in order[A:B]:
            if name in have:
                continue
            occ = build_part(root, design, app, name, part, PITCH, T)
            occ.transform = pose_matrix(*D['pose'][name][FRAME]) if name in D['pose'] else adsk.core.Matrix3D.create()
        print('built', [n for n, _ in order[A:B]], 'total parts', len(occ_map(root)), 'of', len(order))
    if STAGE in ('pins', 'all'):
        tbm = adsk.fusion.TemporaryBRepManager.get()
        om = occ_map(root)
        pap = get_appearance(design, app, 'pin')
        n = 0
        for p in D['pins']:
            occ = om.get(p['own'])
            if occ is None:
                print('no owner', p['own']); continue
            x, y = p['pt']
            cyl = tbm.createCylinderOrCone(P(x, y, p['Y'][0]), p['r'] / 10, P(x, y, p['Y'][1]), p['r'] / 10)
            b = occ.component.bRepBodies.add(cyl)
            b.name = 'штифт %s:%s' % (p['a'], p['b'])
            if pap:
                b.appearance = pap
            n += 1
        # static housing: base, box sides, N20 motor
        occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
        comp = occ.component
        comp.name = '+00 корпус'
        for bl in D['blocks']:
            (x0, x1), (y0, y1), (Y0, Y1) = bl['x'], bl['y'], bl['Y']
            c = P((x0 + x1) / 2, (y0 + y1) / 2, (Y0 + Y1) / 2)
            obb = adsk.core.OrientedBoundingBox3D.create(c, adsk.core.Vector3D.create(1, 0, 0), adsk.core.Vector3D.create(0, 1, 0),
                                                         (x1 - x0) / 10, (Y1 - Y0) / 10, (y1 - y0) / 10)
            b = comp.bRepBodies.add(tbm.createBox(obb))
            b.name = bl['name']
            ap = get_appearance(design, app, 'motor' if bl['name'] == 'N20' else 'box')
            if ap:
                b.appearance = ap
        set_frame(root, D, FRAME)
        app.activeViewport.fit()
        print('pins', n, 'blocks', len(D['blocks']), 'occurrences', root.occurrences.count)
