# Проверка пересечений во Fusion за весь цикл: крутит «ВАЛ МОТОРА» с шагом STEP градусов
# и в каждом положении запускает Inspect → Interference по всем деталям (включая оси).
# Печатает пары деталей, которые пересекаются, с углами и объёмом пересечения.
import math
import adsk.core, adsk.fusion

STEP = 15
# диапазон углов можно передать снаружи: runpy.run_path(path, {'START': 0, 'STOP': 180})
START = globals().get('START', 0)
STOP = globals().get('STOP', 360)


def run(_context: str):
    design = adsk.fusion.Design.cast(adsk.core.Application.get().activeProduct)
    root = design.rootComponent
    jm = [root.asBuiltJoints.item(i) for i in range(root.asBuiltJoints.count)
          if root.asBuiltJoints.item(i).name.startswith('ВАЛ МОТОРА')][0]
    occs = adsk.core.ObjectCollection.create()
    for o in root.occurrences:
        occs.add(o)
    found = {}
    for deg in range(0, STOP, STEP):
        jm.jointMotion.rotationValue = math.radians(deg)   # идём по порядку, чтобы не было прыжков
        if deg < START:
            continue
        inp = design.createInterferenceInput(occs)
        inp.areCoincidentFacesIncluded = False
        res = design.analyzeInterference(inp)
        for i in range(res.count):
            r = res.item(i)
            e1, e2 = r.entityOne, r.entityTwo
            a = e1.assemblyContext.component.name + ' / ' + e1.name
            b = e2.assemblyContext.component.name + ' / ' + e2.name
            key = ' <-> '.join(sorted((a, b)))
            found.setdefault(key, []).append((deg, round(r.interferenceBody.volume * 1000, 2)))
    for d in range(STOP - STEP, -1, -STEP):
        jm.jointMotion.rotationValue = math.radians(d)
    jm.jointMotion.rotationValue = 0
    if not found:
        print('Пересечений нет ни в одном положении от', START, 'до', STOP - STEP, 'градусов (шаг', STEP, ')')
    for k, v in sorted(found.items()):
        worst = max(x[1] for x in v)
        print(k, '| углы:', [x[0] for x in v], '| макс. объём, мм3:', worst)
