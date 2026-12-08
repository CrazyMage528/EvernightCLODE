# Фигурка-качалка: каркас механизма для Fusion 360 (версия 2: прочность + симметрия).
#
# Если активный документ уже содержит эту модель (есть компонент «04 Корпус»), скрипт его
# пересобирает. Иначе создаёт НОВЫЙ документ. Чужие документы не трогает.
#
# Поза: нейтральная (кривошип вверху, таз по центру, подъёмник в верхней точке).
# Координаты: X вправо, Z вверх, мм. Ноль — центр верхней кромки передней стенки коробки.
# Глубина: слой k занимает Y от -(k*PITCH)-T до -(k*PITCH). Перед модели — минус Y.
# Отрицательные слои — за задней стенкой (кулиса кос и её эксцентрик, мотор).
#
# Правила прочности: толщина 4 мм, ухо вокруг оси Ø10, перемычки >= 8 мм, всё симметрично
# относительно X = 0, где это возможно. Зазоры (HOLE, SLOT, PITCH) подбираются тестовой печатью.
import math
import adsk.core, adsk.fusion

T = 4.0        # толщина детали
PITCH = 4.5    # шаг слоёв (зазор 0.5)
HOLE = 3.2     # ось M3 / пруток 3 мм
SLOT = 3.4
W = 10.0       # ухо вокруг оси
WB = 8.0       # минимальная перемычка

# ---- точки нейтральной позы (automaton-sim.html: r=12 rB=4 L=30 d=20 a=b=8.5 hN=56 hS=47 r1=16 s=16.5 t=8 Lr=77 e=8) ----
O = (0.0, -50.0)            # вал: мотор N20 сзади, шестерня 36z (m1) спереди, эксцентрик кос сзади
B = (0.0, -77.0)            # шестерня 18z (2x) под основной
R_MAIN, R_2X = 18.0, 9.0    # делительные радиусы
C_PIN = (0.0, -38.0)        # палец таза, r = 12
LIFT_PIN = (0.0, -73.0)     # палец подъёмника, rB = 4
E_BRAID, D_BRAID = 10.975, -0.19634
BRAID_PIN = (O[0] + E_BRAID * math.sin(-D_BRAID), O[1] + E_BRAID * math.cos(-D_BRAID))
XB = BRAID_PIN[0]           # 2.14

FL, FR = (-8.5, -16.0), (8.5, -16.0)
HL, HR, M = (-8.5, 14.0), (8.5, 14.0), (0.0, 14.0)
N = (0.0, 70.0)
PT, QT = (24.5, 14.0), (24.5, 70.0)
HEAD = (0.0, 106.0)         # центр головы по рисунку: 36 мм над шеей
BM, BPV = (-30.0, 85.0), (30.0, 85.0)
TAIL_L, TAIL_R = (-27.859, 92.708), (32.141, 92.708)
TIP_L, TIP_R = (-50.87, 44.007), (26.74, 39.116)
# руки подогнаны под рисунок: плечо 35 мм поднято на 29°, предплечье 16.5 мм вверх-внутрь 41°, e = 9
ARM_R = dict(S=(15.5, 66.0), E=(46.11, 82.97), F=(35.29, 95.42), T=(8.5, 62.12), Tl=(46.11, 73.97), R=(15.5, 57.0))
ARM_L = {k: (-v[0], v[1]) for k, v in ARM_R.items()}
mirror = lambda p: (-p[0], p[1])
PIN_REL = (-76.0, -50.1)    # палец таза относительно M за цикл -> паз мачты
BAR_Z = (82.4, 92.7)        # высота центра планки кос за цикл -> паз в мачте кос
SWAY_B = 10.975             # ход кулисы кос
LIFT_TRAVEL = 8.0           # ход подъёмника (2*rB)


def run(_context: str):
    app = adsk.core.Application.get()
    design = adsk.fusion.Design.cast(app.activeProduct)
    reuse = design is not None and any(o.component.name.startswith('04 Корпус') for o in design.rootComponent.occurrences)
    if not reuse:
        app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
        design = adsk.fusion.Design.cast(app.activeProduct)
    design.designType = adsk.fusion.DesignTypes.ParametricDesignType
    root = design.rootComponent
    for i in range(root.occurrences.count - 1, -1, -1):
        root.occurrences.item(i).deleteMe()

    tbm = adsk.fusion.TemporaryBRepManager.get()
    UNION = adsk.fusion.BooleanTypes.UnionBooleanType
    DIFF = adsk.fusion.BooleanTypes.DifferenceBooleanType

    def P3(x, z, y):
        return adsk.core.Point3D.create(x / 10, y / 10, z / 10)

    def ly(k):
        y1 = -k * PITCH
        return y1 - T, y1

    def cyl(p, r, k, ext=0.0):
        y0, y1 = ly(k)
        return tbm.createCylinderOrCone(P3(p[0], p[1], y0 - ext), r / 10, P3(p[0], p[1], y1 + ext), r / 10)

    def bar(p1, p2, w, k, ext=0.0):
        body = cyl(p1, w / 2, k, ext)
        tbm.booleanOperation(body, cyl(p2, w / 2, k, ext), UNION)
        dx, dz = p2[0] - p1[0], p2[1] - p1[1]
        L = math.hypot(dx, dz)
        if L > 1e-6:
            y0, y1 = ly(k)
            c = P3((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2, (y0 + y1) / 2)
            obb = adsk.core.OrientedBoundingBox3D.create(
                c, adsk.core.Vector3D.create(dx / L, 0, dz / L), adsk.core.Vector3D.create(0, 1, 0),
                L / 10, (T + 2 * ext) / 10, w / 10)
            tbm.booleanOperation(body, tbm.createBox(obb), UNION)
        return body

    def rect(x0, z0, x1, z1, k):
        y0, y1 = ly(k)
        c = P3((x0 + x1) / 2, (z0 + z1) / 2, (y0 + y1) / 2)
        obb = adsk.core.OrientedBoundingBox3D.create(
            c, adsk.core.Vector3D.create(1, 0, 0), adsk.core.Vector3D.create(0, 1, 0),
            (x1 - x0) / 10, T / 10, (z1 - z0) / 10)
        return tbm.createBox(obb)

    base_app = None
    for i in range(app.materialLibraries.count):
        lib = app.materialLibraries.item(i)
        if 'ppearance' not in lib.name:
            continue
        for j in range(lib.appearances.count):
            a = lib.appearances.item(j)
            if 'Plastic' in a.name and 'Matte' in a.name:
                base_app = a
                break
        if base_app:
            break

    def appearance(name, rgb):
        ex = design.appearances.itemByName(name)
        if ex:
            return ex
        if base_app is None:
            return None
        ap = design.appearances.addByCopy(base_app, name)
        for pi in range(ap.appearanceProperties.count):
            prop = ap.appearanceProperties.item(pi)
            if prop.objectType == adsk.core.ColorProperty.classType():
                adsk.core.ColorProperty.cast(prop).value = adsk.core.Color.create(rgb[0], rgb[1], rgb[2], 0)
                break
        return ap

    ROLE = {
        'ground': ((150, 150, 158), 'Основание'),
        'gear': ((235, 190, 60), 'Шестерни'),
        'lift': ((120, 110, 190), 'Подъёмник'),
        'braid': ((210, 120, 170), 'Косы'),
        'leg': ((90, 140, 210), 'Ноги'),
        'body': ((60, 60, 70), 'Корпус'),
        'head': ((220, 80, 80), 'Голова'),
        'arm': ((240, 240, 240), 'Руки'),
        'rod': ((90, 200, 160), 'Тяги'),
    }
    made = []

    def part(name, role, k, bars=(), discs=(), holes=(), slots=(), rects=(), cuts=(), into=None):
        body = None
        for r in rects:
            b = rect(*r, k)
            body = b if body is None else (tbm.booleanOperation(body, b, UNION) and body)
        for p1, p2, w in bars:
            b = bar(p1, p2, w, k)
            body = b if body is None else (tbm.booleanOperation(body, b, UNION) and body)
        for p, r in discs:
            b = cyl(p, r, k)
            body = b if body is None else (tbm.booleanOperation(body, b, UNION) and body)
        for p in holes:
            tbm.booleanOperation(body, cyl(p, HOLE / 2, k, 1.0), DIFF)
        for p, d in cuts:
            tbm.booleanOperation(body, cyl(p, d / 2, k, 1.0), DIFF)
        for p1, p2 in slots:
            tbm.booleanOperation(body, bar(p1, p2, SLOT, k, 1.0), DIFF)
        rgb, label = ROLE[role]
        ap = appearance(label, rgb)
        if into:   # второе тело в уже существующем компоненте (жёстко на одном валу)
            add_body(OCC[into].component, body, name, ap)
            made.append((k, name + ' (в компоненте «' + into + '»)'))
            return
        occ = new_comp(name, k)
        # цвет на тело, а не на компонент: у компонента есть ещё оси и панели облика
        add_body(occ.component, body, 'Деталь', ap)
        made.append((k, name))

    OCC, K = {}, {}
    NAMES = {}

    def add_body(comp, tbody, label, ap):
        """Кладёт временное тело в компонент; имя — внутри редактирования (после него ссылка устаревает)."""
        n = NAMES.get((comp.name, label), 0) + 1
        NAMES[(comp.name, label)] = n
        name = label if n == 1 else '%s %d' % (label, n)
        bf = comp.features.baseFeatures.add()
        bf.startEdit()
        comp.bRepBodies.add(tbody, bf).name = name
        bf.finishEdit()
        bd = comp.bRepBodies.itemByName(name)
        if bd is not None and ap is not None:
            bd.appearance = ap
        return bd

    def new_comp(name, k):
        occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
        occ.isGroundToParent = False   # Fusion сам «прибивает» первый компонент — снимаем
        occ.component.name = name
        OCC[name] = occ
        K[name] = k
        return occ

    def sk_extrude(comp, k, loops=(), circles=()):
        """Тело из эскиза: замкнутые ломаные + окружности, выдавленные на толщину слоя k.
        Берётся профиль наибольшей площади (контур минус отверстия)."""
        y0, y1 = ly(k)
        yc = (y0 + y1) / 2
        n = comp.xZConstructionPlane.geometry.normal
        pin_ = comp.constructionPlanes.createInput()
        pin_.setByOffset(comp.xZConstructionPlane, adsk.core.ValueInput.createByReal(yc / 10 * n.y))
        plane = comp.constructionPlanes.add(pin_)
        plane.isLightBulbOn = False
        sk = comp.sketches.add(plane)
        sk.isComputeDeferred = True
        lines = sk.sketchCurves.sketchLines
        to_sk = lambda x, z: sk.modelToSketchSpace(adsk.core.Point3D.create(x / 10, yc / 10, z / 10))
        for loop in loops:
            p3 = [to_sk(x, z) for x, z in loop]
            first = lines.addByTwoPoints(p3[0], p3[1])
            prev = first
            for p in p3[2:]:
                prev = lines.addByTwoPoints(prev.endSketchPoint, p)
            lines.addByTwoPoints(prev.endSketchPoint, first.startSketchPoint)
        for cx, cz, r in circles:
            sk.sketchCurves.sketchCircles.addByCenterRadius(to_sk(cx, cz), r / 10)
        sk.isComputeDeferred = False
        prof = max((sk.profiles.item(i) for i in range(sk.profiles.count)),
                   key=lambda pr: pr.areaProperties().area)
        ei = comp.features.extrudeFeatures.createInput(prof, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
        ei.setSymmetricExtent(adsk.core.ValueInput.createByReal(T / 10), True)
        body = comp.features.extrudeFeatures.add(ei).bodies.item(0)
        sk.isVisible = False
        return body

    def gear_outline(c, z, m, phase_deg, backlash=0.15, npts=8):
        """Эвольвентный профиль: угол зацепления 20°, головка m, ножка 1.25m, боковой зазор backlash."""
        r = m * z / 2
        rb, ra, rf = r * math.cos(math.radians(20)), r + m, r - 1.25 * m
        inv = lambda a: math.tan(a) - a
        psi = (math.pi * m / 2 - backlash) / (2 * r)
        r0 = max(rb, rf)
        beta = lambda R: psi + inv(math.radians(20)) - inv(math.acos(min(1.0, rb / R)))
        pol = lambda R, a: (c[0] + R * math.cos(a), c[1] + R * math.sin(a))
        pts = []
        for i in range(z):
            a = math.radians(phase_deg) + 2 * math.pi * i / z
            b0 = beta(r0)
            if rf < rb:
                pts.append(pol(rf, a - b0))
            pts += [pol(r0 + (ra - r0) * j / npts, a - beta(r0 + (ra - r0) * j / npts)) for j in range(npts + 1)]
            pts.append(pol(ra, a))
            pts += [pol(r0 + (ra - r0) * j / npts, a + beta(r0 + (ra - r0) * j / npts)) for j in range(npts, -1, -1)]
            if rf < rb:
                pts.append(pol(rf, a + b0))
            pts.append(pol(rf, a + math.pi / z))   # середина впадины
        return pts

    def gear_part(name, k, c, z, phase_deg, holes):
        occ = new_comp(name, k)
        body = sk_extrude(occ.component, k, loops=[gear_outline(c, z, 1.0, phase_deg)],
                          circles=[(h[0], h[1], HOLE / 2) for h in holes])
        body.name = 'Деталь'
        ap = appearance(*ROLE['gear'][::-1])
        if ap is not None:
            body.appearance = ap
        made.append((k, name))

    COL = {
        'Платье': (45, 42, 52), 'Подол': (245, 245, 245), 'Кожа': (250, 226, 220), 'Волосы': (240, 178, 198),
        'Глаза': (200, 40, 55), 'Тёмное': (40, 38, 46), 'Рукав': (248, 248, 248), 'Сиденье': (205, 205, 210),
        'Оси': (120, 120, 128),
    }

    def cosm(owner, label, colour, k, bars=(), discs=(), cuts=(), polys=()):
        """Панель облика: тело внутри детали owner (едет вместе с ней), только для наглядности."""
        comp = OCC[owner].component
        if polys:
            bd = sk_extrude(comp, k, loops=polys)
        else:
            body = None
            for p1, p2, w in bars:
                b = bar(p1, p2, w, k)
                body = b if body is None else (tbm.booleanOperation(body, b, UNION) and body)
            for p, r in discs:
                b = cyl(p, r, k)
                body = b if body is None else (tbm.booleanOperation(body, b, UNION) and body)
            for p, r in cuts:
                tbm.booleanOperation(body, cyl(p, r, k, 1.0), DIFF)
            add_body(comp, body, 'Облик: ' + label, appearance('Облик ' + colour, COL[colour]))
            return
        bd.name = 'Облик: ' + label
        ap = appearance('Облик ' + colour, COL[colour])
        if ap is not None:
            bd.appearance = ap
    PIN_D = 3.0   # ось: винт M3 / пруток 3 мм (в отверстиях 3.2 и пазах 3.4)
    pins = []

    def pinbody(owner, p, k0, k1, label='Ось'):
        """Стержень оси через слои k0..k1 (включительно); едет вместе с деталью owner."""
        y_top, y_bot = -k0 * PITCH, -k1 * PITCH - T
        b = tbm.createCylinderOrCone(P3(p[0], p[1], y_bot), PIN_D / 20, P3(p[0], p[1], y_top), PIN_D / 20)
        add_body(OCC[owner].component, b, label, appearance('Облик Оси', COL['Оси']))
        pins.append((owner, p, k0, k1))

    # ---------- за задней стенкой ----------
    # k-2: кулиса кос — симметричная рамка с мачтой по центру. Направляющие: два винта внизу,
    # один на спинке «стула». Окно под вал мотора, вертикальный паз под палец эксцентрика.
    gz_low, gz_up = -70.0, 30.0
    part('-2 Кулиса кос с мачтой', 'braid', -2,
         bars=[((XB - 38, gz_low), (XB + 38, gz_low), W), ((XB, gz_low), (XB, 100), W),
               ((XB - 14, gz_up), (XB + 14, gz_up), W)],
         rects=[(XB - 20, -68, XB + 20, -32)],   # рамка вокруг окна под вал: стенки >= 3 мм
         slots=[((XB, O[1] - E_BRAID), (XB, O[1] + E_BRAID)),                       # палец эксцентрика
                ((XB - SWAY_B, O[1]), (XB + SWAY_B, O[1])),                           # окно под вал
                ((XB - 30 - SWAY_B, gz_low), (XB - 30 + SWAY_B, gz_low)),             # направляющая Л
                ((XB + 30 - SWAY_B, gz_low), (XB + 30 + SWAY_B, gz_low)),             # направляющая П
                ((XB - SWAY_B, gz_up), (XB + SWAY_B, gz_up)),                         # верхняя направляющая
                ((XB, BAR_Z[0]), (XB, BAR_Z[1]))])                                    # паз планки кос
    # ---------- k0: задняя стенка с высокой спинкой ----------
    part('00 Задняя стенка', 'ground', 0,
         rects=[(-62, -94, 62, 0), (-34, 0, 34, 34)], discs=[((-24, 34), 10), ((24, 34), 10)],
         bars=[((-24, 34), (24, 34), 20)],
         holes=[O, B, (-30, gz_low), (30, gz_low), (0, gz_up), (-23, -34), (23, -34)])

    # ---------- k1: шестерни (диски по делительной окружности) и тяги плеч ----------
    # зубья: у 36z внизу (к шестерне 2x) впадина, у 18z наверху зуб — так они входят в зацепление
    gear_part('01 Шестерня 36z m1 (мотор, таз)', 1, O, 36, -90 + 180 / 36, holes=[O, C_PIN])
    # k-1: диск эксцентрика кос сидит на том же валу за стенкой — второе тело компонента шестерни
    part('-1 Эксцентрик кос', 'gear', -1, discs=[(O, 15)], holes=[O, BRAID_PIN], into='01 Шестерня 36z m1 (мотор, таз)')
    gear_part('01 Шестерня 18z m1 (подъёмник 2x)', 1, B, 18, 90, holes=[B, LIFT_PIN])
    for side, a, f in (('Л', ARM_L, FL), ('П', ARM_R, FR)):
        part('01 Тяга плеча ' + side, 'rod', 1, bars=[(f, a['T'], WB)], discs=[(f, W / 2), (a['T'], W / 2)], holes=[f, a['T']])

    # ---------- k2: подъёмник — симметричная рамка вокруг основной шестерни; тяги головы ----------
    lz_top, lz_bot, lx = -16.0, LIFT_PIN[1], 23.0
    part('02 Подъёмник стоп', 'lift', 2,
         bars=[((-lx, lz_top), (lx, lz_top), W), ((-lx, lz_top), (-lx, lz_bot), W),
               ((lx, lz_top), (lx, lz_bot), W), ((-lx, lz_bot), (lx, lz_bot), W)],
         holes=[FL, FR],
         slots=[((-4.0, lz_bot), (4.0, lz_bot)),
                ((-lx, -34), (-lx, -34 + LIFT_TRAVEL)), ((lx, -34), (lx, -34 + LIFT_TRAVEL))])
    for side, pt, qt in (('Л', mirror(PT), mirror(QT)), ('П', PT, QT)):
        part('02 Тяга головы ' + side, 'rod', 2, bars=[(pt, qt, WB)], discs=[(pt, W / 2), (qt, W / 2)], holes=[pt, qt])

    # ---------- k3: ноги (обе с рычагом головы), планка кос ----------
    for side, f, h, pt in (('Л', FL, HL, mirror(PT)), ('П', FR, HR, PT)):
        part('03 Нога ' + side, 'leg', 3, bars=[(f, h, W), (h, pt, W)], holes=[f, h, pt])
    part('03 Планка кос', 'braid', 3, bars=[(TAIL_L, TAIL_R, WB)], discs=[(TAIL_L, W / 2), (TAIL_R, W / 2), ((XB, TAIL_L[1]), W / 2)],
         holes=[TAIL_L, TAIL_R, (XB, TAIL_L[1])])

    # ---------- k4: корпус ----------
    sL, sR, rL, rR = ARM_L['S'], ARM_R['S'], ARM_L['R'], ARM_R['R']
    part('04 Корпус', 'body', 4,
         bars=[(HL, HR, W), (M, (0, M[1] + PIN_REL[0] - 6), W), (M, (0, BM[1]), WB), (BM, BPV, WB),   # позвоночник 8: зазор до хвостов плеч
               ((0, 46), rL, WB), ((0, 46), rR, WB),                                 # оси локтевых тяг — снизу
               ((sL[0], BM[1]), sL, WB), ((sR[0], BPV[1]), sR, WB)],                 # оси плеч — стойкой сверху
         holes=[HL, HR, N, BM, BPV, sL, sR, rL, rR],
         slots=[((0, M[1] + PIN_REL[0]), (0, M[1] + PIN_REL[1]))])

    # ---------- k5: пластина головы — симметричная Т с плечами к обеим тягам ----------
    part('05 Пластина головы', 'head', 5,
         # плечи 8, излом высоко и далеко (±20, 86): при наклоне головы плечо не подходит к осям рук
         bars=[(N, (20, 86), WB), ((20, 86), QT, WB), (N, (-20, 86), WB), ((-20, 86), mirror(QT), WB), (N, HEAD, W)],
         discs=[(HEAD, 14)],
         holes=[N, QT, mirror(QT)], cuts=[((-7, HEAD[1]), 8.2), ((7, HEAD[1]), 8.2)])

    # ---------- k6: коромысла кос ----------
    part('06 Коса Л', 'braid', 6, bars=[(BM, TAIL_L, WB), (BM, TIP_L, WB)], discs=[(BM, W / 2), (TAIL_L, W / 2)], holes=[BM, TAIL_L])
    part('06 Коса П', 'braid', 6, bars=[(BPV, TAIL_R, WB), (BPV, TIP_R, WB)], discs=[(BPV, W / 2), (TAIL_R, W / 2)], holes=[BPV, TAIL_R])

    # ---------- k7 плечи, k8 предплечья, k9 локтевые тяги ----------
    for side, a in (('Л', ARM_L), ('П', ARM_R)):
        part('07 Плечо ' + side, 'arm', 7, bars=[(a['T'], a['E'], WB)], holes=[a['T'], a['S'], a['E']])   # 8: зазор до оси локтевой тяги
        part('08 Предплечье ' + side, 'arm', 8, bars=[(a['E'], a['F'], 9), (a['E'], a['Tl'], W)],
             discs=[(a['F'], 7)], holes=[a['E'], a['Tl']])
        part('09 Локтевая тяга ' + side, 'rod', 9, bars=[(a['R'], a['Tl'], WB)], discs=[(a['R'], W / 2), (a['Tl'], W / 2)],
             holes=[a['R'], a['Tl']])

    # =================== ОБЛИК (только для наглядности) ===================
    # Цветные панели — вторые тела внутри подвижных деталей, поэтому ездят вместе с ними.
    # Стоят в слоях 10–14 перед механизмом. Скрыть: значок глаза у тел «Облик: …» или у компонента «10 …».
    for s, f, h in (('Л', FL, HL), ('П', FR, HR)):
        cosm('03 Нога ' + s, 'нога', 'Кожа', 10, bars=[(f, h, 8)])
    for s, bp, tip in (('Л', BM, TIP_L), ('П', BPV, TIP_R)):
        cosm('06 Коса ' + s, 'коса', 'Волосы', 10, bars=[(bp, tip, 9)], cuts=[(bp, 4.5)])
        cosm('06 Коса ' + s, 'резинка', 'Тёмное', 10, discs=[(bp, 4.5)])
    cosm('04 Корпус', 'платье', 'Платье', 11,
         polys=[[(-21.5, 15), (21.5, 15), (16, 38), (14, 64), (-14, 64), (-16, 38)]])
    cosm('04 Корпус', 'подол', 'Подол', 11, polys=[[(-23, 9), (23, 9), (21.5, 15), (-21.5, 15)]])
    # пропорции головы по рисунку (масштаб 0.1225 мм/пкс кадра гифки 2560): ширина 66, глаза ±12.4
    face_c, eyes, flower = (0.0, 97.0), [(-12.4, 101), (12.4, 101)], (19.0, 129.0)
    cosm('05 Пластина головы', 'волосы', 'Волосы', 12, discs=[(HEAD, 33)], cuts=[(face_c, 24), (flower, 8)])
    cosm('05 Пластина головы', 'лицо', 'Кожа', 12, discs=[(face_c, 24)], cuts=[(e, 4) for e in eyes])
    cosm('05 Пластина головы', 'глаза', 'Глаза', 12, discs=[(e, 4) for e in eyes])
    cosm('05 Пластина головы', 'цветок', 'Тёмное', 12, discs=[(flower, 8)])
    for s, a in (('Л', ARM_L), ('П', ARM_R)):
        cosm('07 Плечо ' + s, 'рукав', 'Рукав', 13, bars=[(a['S'], a['E'], 12)])
        cosm('08 Предплечье ' + s, 'рукав', 'Рукав', 14, bars=[(a['E'], a['F'], 10)], cuts=[(a['F'], 6.5)])
        cosm('08 Предплечье ' + s, 'кулак', 'Тёмное', 14, discs=[(a['F'], 6.5)])
    # передняя стенка коробки — «сиденье», за которым прячутся стопы (как в референсе)
    # верх на 10 мм ниже кромки: в нижней точке подскока подол не уходит за сиденье, стопы всё равно скрыты
    part('10 Передняя стенка (сиденье)', 'ground', 15, rects=[(-62, -94, 62, -10)])
    OCC['10 Передняя стенка (сиденье)'].isGrounded = True

    # =================== ШАРНИРЫ ===================
    # As-built: детали остаются там, где построены. Точка шарнира — эскизная точка в компоненте
    # первой детали; оси шарнира берутся по осям компонента: Y — ось винтов, X — вбок, Z — вверх.
    J = adsk.fusion.JointDirections
    REV = ('rev', J.YAxisJointDirection)
    sketches = {}

    def jpoint(occ, p):
        comp = occ.component
        sk = sketches.get(comp.name)
        if sk is None:
            sk = comp.sketches.add(comp.xYConstructionPlane)
            sk.name = 'Оси шарниров'
            sk.isVisible = False
            sketches[comp.name] = sk
        sp = sk.sketchPoints.add(sk.modelToSketchSpace(P3(p[0], p[1], 0)))
        return sp.createForAssemblyContext(occ)

    joints = []

    def joint(a, b, p, kind, slide=None, name=None, lim=None, pin=True, span=None):
        oa, ob = OCC[a], OCC[b]
        if pin and kind in ('rev', 'pinslot'):
            k0, k1 = span or (min(K[a], K[b]), max(K[a], K[b]))
            pinbody(a, p, k0, k1)
        geo = adsk.fusion.JointGeometry.createByPoint(jpoint(oa, p))
        inp = root.asBuiltJoints.createInput(oa, ob, geo)
        if kind == 'rev':
            inp.setAsRevoluteJointMotion(J.YAxisJointDirection)
        elif kind == 'pinslot':
            # Во Fusion палец — у ПЕРВОЙ детали пары (a), паз — у ВТОРОЙ (b). Проверено на подъёмнике.
            inp.setAsPinSlotJointMotion(J.YAxisJointDirection, slide)
        elif kind == 'slider':
            inp.setAsSliderJointMotion(slide)
        elif kind == 'rigid':
            inp.setAsRigidJointMotion()
        jt = root.asBuiltJoints.add(inp)
        jt.name = name or (a + ' + ' + b)
        if lim is not None:
            # ограничение угла от позы сборки: не даёт замкнутым контурам «перескочить» на второе решение
            rl = jt.jointMotion.rotationLimits
            rl.isMinimumValueEnabled = True
            rl.minimumValue = -math.radians(lim)
            rl.isMaximumValueEnabled = True
            rl.maximumValue = math.radians(lim)
        joints.append(jt)
        return jt

    X, Z = J.XAxisJointDirection, J.ZAxisJointDirection
    OCC['00 Задняя стенка'].isGrounded = True
    WALL, G36, G18 = '00 Задняя стенка', '01 Шестерня 36z m1 (мотор, таз)', '01 Шестерня 18z m1 (подъёмник 2x)'
    ECC = G36   # эксцентрик — тело компонента основной шестерни
    LIFT, BRS, BODY, HEADP, BAR = '02 Подъёмник стоп', '-2 Кулиса кос с мачтой', '04 Корпус', '05 Пластина головы', '03 Планка кос'

    # вал мотора проходит от кулисы кос (её окно) через эксцентрик и стенку до шестерни
    j_main = joint(G36, WALL, O, 'rev', name='ВАЛ МОТОРА (крутить этот)', span=(-2, 1))
    j_2x = joint(G18, WALL, B, 'rev', name='Вал 2x')
    joint(LIFT, WALL, (lx, -30), 'slider', Z, name='Подъёмник в направляющих')
    joint(G18, LIFT, LIFT_PIN, 'pinslot', X, name='Палец 2x в пазу подъёмника')
    joint(BRS, WALL, (XB, gz_up), 'slider', X, name='Кулиса кос в направляющих')
    joint(ECC, BRS, BRAID_PIN, 'pinslot', Z, name='Палец эксцентрика в кулисе кос', span=(-2, -1))
    # винты-направляющие, закреплённые в стенке
    for gp in ((-lx, -34), (lx, -34)):
        pinbody(WALL, gp, 0, 2, 'Винт направляющей подъёмника')
    for gp in ((-30, gz_low), (30, gz_low), (0, gz_up)):
        pinbody(WALL, gp, -2, 0, 'Винт направляющей кулисы кос')
    joint(G36, BODY, C_PIN, 'pinslot', Z, name='Палец таза в мачте корпуса')
    for s, f, h, pt, a in (('Л', FL, HL, mirror(PT), ARM_L), ('П', FR, HR, PT, ARM_R)):
        leg = '03 Нога ' + s
        # ось стопы одна на три детали: тяга плеча (1) — подъёмник (2) — нога (3)
        joint(leg, LIFT, f, 'rev', name='Стопа ' + s, lim=32, span=(1, 3))
        joint(leg, BODY, h, 'rev', name='Бедро ' + s, lim=32)
        joint('01 Тяга плеча ' + s, LIFT, f, 'rev', name='Тяга плеча ' + s + ' на стопе', lim=15, pin=False)
        joint('07 Плечо ' + s, BODY, a['S'], 'rev', name='Плечо ' + s, lim=20)
        joint('07 Плечо ' + s, '01 Тяга плеча ' + s, a['T'], 'rev', name='Хвост плеча ' + s, lim=25)
        joint('08 Предплечье ' + s, '07 Плечо ' + s, a['E'], 'rev', name='Локоть ' + s, lim=20)
        joint('09 Локтевая тяга ' + s, BODY, a['R'], 'rev', name='Локтевая тяга ' + s + ' на корпусе', lim=20)
        joint('09 Локтевая тяга ' + s, '08 Предплечье ' + s, a['Tl'], 'rev', name='Локтевая тяга ' + s + ' на предплечье', lim=20)
        joint('02 Тяга головы ' + s, leg, pt, 'rev', name='Тяга головы ' + s + ' на бедре', lim=35)
        if s == 'П':
            joint('02 Тяга головы ' + s, HEADP, QT, 'rev', name='Тяга головы ' + s + ' на голове', lim=25)
        else:
            # вторая тяга дублирует первую (точный параллелограмм) — для решателя Fusion
            # делаем её верх пазовым вдоль тяги, иначе он считает систему перетянутой.
            # В печатной детали здесь обычное отверстие.
            joint(HEADP, '02 Тяга головы ' + s, mirror(QT), 'pinslot', J.ZAxisJointDirection,
                  name='Тяга головы Л на голове (паз только во Fusion)', lim=25)
    joint(HEADP, BODY, N, 'rev', name='Шея', lim=25)
    joint('06 Коса Л', BODY, BM, 'rev', name='Коса Л', lim=45)
    joint('06 Коса П', BODY, BPV, 'rev', name='Коса П', lim=45)
    joint(BAR, '06 Коса Л', TAIL_L, 'rev', name='Планка кос Л', lim=45)
    joint(BAR, '06 Коса П', TAIL_R, 'rev', name='Планка кос П', lim=45)
    joint(BAR, BRS, (XB, TAIL_L[1]), 'pinslot', Z, name='Палец планки в мачте кос', lim=15)

    # шестерни: 18z крутится вдвое быстрее и в обратную сторону
    ml = root.motionLinks.createInput(j_main, j_2x)
    ml.valueOne = adsk.core.ValueInput.createByString('360 deg')
    ml.valueTwo = adsk.core.ValueInput.createByString('720 deg')
    ml.isReversed = True
    root.motionLinks.add(ml)

    app.activeViewport.fit()
    print('Документ:', 'пересобран' if reuse else 'новый', '| деталей:', len(made), '| шарниров:', len(joints), '| осей:', len(pins))
    g = joints[0].geometry
    print('оси шарнира: primary', [round(v, 3) for v in g.primaryAxisVector.asArray()],
          'secondary', [round(v, 3) for v in g.secondaryAxisVector.asArray()])
    ok = adsk.fusion.FeatureHealthStates.HealthyFeatureHealthState
    bad = [j.name for j in joints if j.timelineObject and j.timelineObject.healthState != ok]
    print('шарниры с ошибками:', bad if bad else 'нет')
