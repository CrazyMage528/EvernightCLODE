# Зазоры осей за цикл: для каждой оси (тела «Ось»/«Винт…») меряет минимальное расстояние
# до тел других деталей в слоях, через которые ось проходит, с шагом STEP градусов.
# Расстояние ~0.1 мм (отверстие 3.2 под ось 3.0) или ~0.2 мм (паз 3.4) — это «своя» деталь.
# Всё остальное меньше LIMIT мм печатается как узкое место.
import math
import adsk.core, adsk.fusion

STEP = 30
LIMIT = 2.0
T, PITCH = 4.0, 4.5


def run(_context: str):
    app = adsk.core.Application.get()
    design = adsk.fusion.Design.cast(app.activeProduct)
    root = design.rootComponent
    mm = app.measureManager
    jm = [root.asBuiltJoints.item(i) for i in range(root.asBuiltJoints.count)
          if root.asBuiltJoints.item(i).name.startswith('ВАЛ МОТОРА')][0]

    def layers(body):
        bb = body.boundingBox
        y0, y1 = bb.minPoint.y * 10, bb.maxPoint.y * 10
        return round(-y1 / PITCH), round((-y0 - T) / PITCH)

    pins, parts = [], []
    for o in root.occurrences:
        for b in o.bRepBodies:
            if b.name.startswith('Ось') or b.name.startswith('Винт'):
                pins.append((o, b))
            else:
                parts.append((o, b))
    lay = {id(b): layers(b) for _, b in pins + parts}
    cand = []
    for po, pb in pins:
        k0, k1 = lay[id(pb)]
        for qo, qb in parts:
            if qo == po:
                continue
            q0, q1 = lay[id(qb)]
            if q1 >= k0 and q0 <= k1:
                cand.append((po, pb, qo, qb))
    worst = {}
    for deg in range(0, 360, STEP):
        jm.jointMotion.rotationValue = math.radians(deg)
        for po, pb, qo, qb in cand:
            d = mm.measureMinimumDistance(pb, qb).value * 10
            key = (po.component.name, round(pb.boundingBox.minPoint.x * 10), qo.component.name)
            if key not in worst or d < worst[key][0]:
                worst[key] = (round(d, 2), deg)
    for d in range(360 - STEP, -1, -STEP):
        jm.jointMotion.rotationValue = math.radians(d)
    jm.jointMotion.rotationValue = 0
    tight = [(v, k) for k, v in worst.items() if 0.25 < v[0] < LIMIT or v[0] <= 0.0]
    print('пар «ось — деталь» проверено:', len(worst))
    if not tight:
        print('узких мест нет: все чужие детали дальше', LIMIT, 'мм')
    for (d, deg), (owner, x, other) in sorted(tight):
        print('%5.2f мм при %3d° | ось в «%s» (x≈%d) — «%s»' % (d, deg, owner, x, other))
