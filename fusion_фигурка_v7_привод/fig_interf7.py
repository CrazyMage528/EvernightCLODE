# Фигурка-качалка v7: проверка пересечений тел во Fusion по кадрам цикла.
# Задуманные пересечения: стальной штифт в отверстии d-0.1 (под развёртку/запрессовку) даёт перекрытие 0.05 мм по радиусу;
# вал мотора входит в корпус мотора. Такие пары (штифт x пластина, объём меньше SMALL мм3) считаются отдельно.
import adsk.core, adsk.fusion, json, os

FOLDER = r'C:\Users\ursae\Desktop\Фигурка-качалка\fusion_фигурка_v7_привод'
DATA = os.path.join(FOLDER, 'fig7.json')
FRAMES = list(range(54))
SMALL = 2.0


def run(_context: str):
    g = {}
    exec(open(os.path.join(FOLDER, 'fig_build7.py'), encoding='utf-8').read(), g)
    app = adsk.core.Application.get()
    design = adsk.fusion.Design.cast(app.activeProduct)
    root = design.rootComponent
    D = json.load(open(DATA, encoding='utf-8'))
    bodies = adsk.core.ObjectCollection.create()
    for occ in root.occurrences:
        for b in occ.bRepBodies:
            bodies.add(b)
    planned, other = {}, {}
    for k in FRAMES:
        g['set_frame'](root, D, k)
        inp = design.createInterferenceInput(bodies)
        inp.areCoincidentFacesIncluded = False
        res = design.analyzeInterference(inp)
        for r in res:
            a, b = r.entityOne, r.entityTwo
            na = (a.assemblyContext.component.name if a.assemblyContext else a.parentComponent.name) + ' / ' + a.name
            nb = (b.assemblyContext.component.name if b.assemblyContext else b.parentComponent.name) + ' / ' + b.name
            if na.split(' / ')[0] == nb.split(' / ')[0]:
                continue                                     # штифт запрессован в свою деталь
            key = ' x '.join(sorted([na, nb]))
            vol = r.interferenceBody.volume * 1000      # mm3
            ok = (('штифт' in key and vol < SMALL) or ('вал мотора' in key and 'мотор N20' in key))
            dct = planned if ok else other
            dct[key] = max(dct.get(key, 0), round(vol, 3))
    g['set_frame'](root, D, 16)
    print(json.dumps({'frames': len(FRAMES), 'planned': len(planned), 'planned_max': max(planned.values()) if planned else 0, 'other': other}, ensure_ascii=False))
