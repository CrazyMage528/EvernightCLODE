# Фигурка-качалка v6: проверка пересечений тел во Fusion по кадрам цикла.
# Выступы в отверстиях d2.9 (под развёртку 3 мм) пересекаются с каркасом на 0.05 мм по радиусу — это задумано, такие пары считаются отдельно.
import adsk.core, adsk.fusion, json, os

FOLDER = r'C:\Users\ursae\Desktop\Фигурка-качалка\fusion_фигурка_v6_магниты'
DATA = os.path.join(FOLDER, 'fig6.json')
FRAMES = list(range(54))
PLANNED = [('выступ бедро Л', 'legL каркас / legL'), ('выступ бедро П', 'legR каркас / legR'),
           ('выступ основание Л', 'legL каркас / legL'), ('выступ основание П', 'legR каркас / legR'),
           ('выступ ось воротника', 'collar каркас / collar'), ('выступ палец воротника', 'collar каркас / collar')]


def run(_context: str):
    g = {}
    exec(open(os.path.join(FOLDER, 'fig_build6.py'), encoding='utf-8').read(), g)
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
                continue                                     # выступ и его буртик — одна печатная деталь
            key = ' x '.join(sorted([na, nb]))
            vol = r.interferenceBody.volume * 1000      # mm3
            ream = any((x in key and y in key) for x, y in PLANNED)
            dct = planned if ream else other
            dct[key] = max(dct.get(key, 0), round(vol, 3))
    g['set_frame'](root, D, 16)
    print(json.dumps({'frames': len(FRAMES), 'planned_ream': planned, 'other': other}, ensure_ascii=False))
