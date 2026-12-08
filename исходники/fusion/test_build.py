# Фигурка-качалка, механизм v3: сборка во Fusion 360 из v3_fusion.json (детали, слои, позы по кадрам).
# Создаёт НОВЫЙ документ. Каждая деталь — отдельный компонент; геометрия в собственной системе детали,
# положение задаётся трансформацией вхождения (кадр 0). Оси: X вправо, Z вверх, -Y к зрителю (мм -> см).
import adsk.core, adsk.fusion, json, math, os

DATA = r'C:\Users\ursae\Desktop\Фигурка-качалка\tools\v3_test.json'
T = 2.5      # толщина пластины, мм
PITCH = 3.0  # шаг слоёв, мм

COLORS = {'front': (235, 235, 235), 'back': (120, 170, 220), 'gear': (230, 180, 90), 'wall': (250, 250, 250), 'link': (200, 120, 120), 'art': (240, 200, 215)}

def run(_context: str):
    app = adsk.core.Application.get()
    D = json.load(open(DATA, encoding='utf-8'))
    doc = app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
    design = adsk.fusion.Design.cast(app.activeProduct)
    design.designType = adsk.fusion.DesignTypes.DirectDesignType
    root = design.rootComponent
    root.name = 'Механизм v3'
    lib_app = None
    for i in range(app.materialLibraries.count):
        lib = app.materialLibraries.item(i)
        if 'ppearance' not in lib.name:
            continue
        for j in range(lib.appearances.count):
            a = lib.appearances.item(j)
            if 'Plastic' in a.name and 'Matte' in a.name:
                lib_app = a
                break
        if lib_app:
            break
    apps = {}
    def appearance(key):
        if key in apps:
            return apps[key]
        if lib_app is None:
            return None
        ap = design.appearances.addByCopy(lib_app, 'v3_' + key)
        r, g, b = COLORS[key]
        for pi in range(ap.appearanceProperties.count):
            pr = ap.appearanceProperties.item(pi)
            if isinstance(pr, adsk.core.ColorProperty) and pr.value:
                pr.value = adsk.core.Color.create(r, g, b, 0)
                break
        apps[key] = ap
        return ap
    tbm = adsk.fusion.TemporaryBRepManager.get()
    def P(x, y, yy=0.0):
        return adsk.core.Point3D.create(x / 10, yy / 10, y / 10)
    def loop_wire(pts, yy):
        curves = []
        n = len(pts)
        for i in range(n):
            a = pts[i]; b = pts[(i + 1) % n]
            if abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6:
                continue
            curves.append(adsk.core.Line3D.create(P(a[0], a[1], yy), P(b[0], b[1], yy)))
        w, _ = tbm.createWireFromCurves(curves)
        return w
    occs = {}
    order = sorted(D['parts'].items(), key=lambda kv: kv[1]['z'])
    made = 0
    for name, part in order:
        z = part['z']
        occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
        comp = occ.component
        comp.name = '%+03d %s' % (z, name)
        sk = comp.sketches.add(comp.xZConstructionPlane)
        sk.isComputeDeferred = True
        hole_lines = set()
        def draw(pts, is_hole):
            lines = sk.sketchCurves.sketchLines
            q = [sk.modelToSketchSpace(P(p[0], p[1])) for p in pts]
            first = lines.addByTwoPoints(q[0], q[1]); prev = first
            if is_hole: hole_lines.add(first.entityToken)
            for i in range(1, len(q) - 1):
                ln = lines.addByTwoPoints(prev.endSketchPoint, q[i + 1]); prev = ln
                if is_hole: hole_lines.add(ln.entityToken)
            ln = lines.addByTwoPoints(prev.endSketchPoint, first.startSketchPoint)
            if is_hole: hole_lines.add(ln.entityToken)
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
        if profs.count == 0:
            continue
        ext = comp.features.extrudeFeatures
        inp = ext.createInput(profs, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
        inp.setOneSideExtent(adsk.fusion.DistanceExtentDefinition.create(adsk.core.ValueInput.createByReal(T / 10)), adsk.fusion.ExtentDirections.PositiveExtentDirection)
        inp.startExtent = adsk.fusion.OffsetStartDefinition.create(adsk.core.ValueInput.createByReal(0))
        f = ext.add(inp)
        # move to the layer: bodies were extruded from the XZ plane; place them at Y in [-(z*PITCH)-T, -(z*PITCH)]
        bb = f.bodies.item(0).boundingBox
        ymin, ymax = bb.minPoint.y * 10, bb.maxPoint.y * 10
        target_min = -z * PITCH - T
        mv = comp.features.moveFeatures
        coll = adsk.core.ObjectCollection.create()
        for bi in range(f.bodies.count):
            coll.add(f.bodies.item(bi))
        tr = adsk.core.Matrix3D.create()
        tr.translation = adsk.core.Vector3D.create(0, (target_min - ymin) / 10, 0)
        mi = mv.createInput2(coll)
        mi.defineAsFreeMove(tr)
        mv.add(mi)
        key = 'gear' if name in ('GL', 'GR', 'GP') else ('wall' if name in ('wall', 'rear', 'seat') else ('front' if z > 0 else ('link' if name.startswith('lnk') or name.startswith('rod') else 'back')))
        ap = appearance(key)
        if ap:
            for bi in range(comp.bRepBodies.count):
                comp.bRepBodies.item(bi).appearance = ap
        sk.isVisible = False
        occs[name] = occ
        made += 1
    set_frame(root, occs, D, 0)
    app.activeViewport.fit()
    print('parts', made)

def pose_matrix(x, y, a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    m = adsk.core.Matrix3D.create()
    m.setWithCoordinateSystem(adsk.core.Point3D.create(x / 10, 0, y / 10), adsk.core.Vector3D.create(c, 0, s), adsk.core.Vector3D.create(0, 1, 0), adsk.core.Vector3D.create(-s, 0, c))
    return m

def set_frame(root, occs, D, k):
    for name, occ in occs.items():
        x, y, a = D['pose'][name][k]
        occ.transform = pose_matrix(x, y, a)
