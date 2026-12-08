# Проверка шарниров во Fusion: прокручивает «ВАЛ МОТОРА» по кругу и печатает положение
# главных деталей. Ожидаемое (из automaton-sim.html): таз x ≈ 12·sin(φ) мм,
# подъёмник z ≈ 4·cos(2φ) − 4 мм, голова до ±15°, плечи 0…11°, косы ±18° с запаздыванием.
# В конце возвращает вал в 0.
import math
import adsk.core, adsk.fusion


def run(_context: str):
    app = adsk.core.Application.get()
    design = adsk.fusion.Design.cast(app.activeProduct)
    root = design.rootComponent
    jm = None
    for i in range(root.asBuiltJoints.count):
        j = root.asBuiltJoints.item(i)
        j.isSuppressed = False
        if j.name.startswith('ВАЛ МОТОРА'):
            jm = j
    for i in range(root.motionLinks.count):
        root.motionLinks.item(i).isSuppressed = False
    occ = {o.component.name: o for o in root.occurrences}

    def pos(name):
        m = occ[name].transform2
        t = m.translation
        ang = math.degrees(math.atan2(m.getCell(0, 2), m.getCell(0, 0)))
        return t.x * 10, t.z * 10, ang

    print(' φ   | таз x  таз z | подъёмник z | голова° | плечо П° | локоть П° | коса П°')
    bad = []
    for deg in range(0, 360, 30):
        jm.jointMotion.rotationValue = math.radians(deg)
        got = math.degrees(jm.jointMotion.rotationValue) % 360
        if abs(got - deg) > 0.5:
            bad.append(deg)
        bx, bz, _ = pos('04 Корпус')
        _, lz, _ = pos('02 Подъёмник стоп')
        _, _, ha = pos('05 Пластина головы')
        _, _, aa = pos('07 Плечо П')
        _, _, fa = pos('08 Предплечье П')
        _, _, ba = pos('06 Коса П')
        print('%4d | %6.1f %6.1f | %8.1f    | %6.1f  | %7.1f  | %8.1f  | %6.1f' % (deg, bx, bz, lz, ha, aa, fa - aa, ba))
    jm.jointMotion.rotationValue = 0
    print('углы, которые решатель не принял:', bad if bad else 'нет')

    # «прыжки»: резкий поворот вала не должен выворачивать контуры на второе решение
    names = ('05 Пластина головы', '07 Плечо Л', '07 Плечо П', '08 Предплечье Л', '08 Предплечье П', '06 Коса Л')
    flips = []
    for deg in (90, 270, 0, 180, 45, 0):
        jm.jointMotion.rotationValue = math.radians(deg)
        a = {n: round(pos(n)[2], 1) for n in names}
        if any(abs(v) > 50 for v in a.values()):
            flips.append(deg)
        print('прыжок на', deg, a)
    jm.jointMotion.rotationValue = 0
    print('вывороты при прыжках:', flips if flips else 'нет')
