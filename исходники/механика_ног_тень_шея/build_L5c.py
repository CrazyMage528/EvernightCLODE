import json,base64,glob
A='/mnt/user-data/uploads/Фигурка-качалка/арт/'
fit=json.load(open('fit.json'))
parent={'коса_Л':'braidL','коса_П':'braidR','нога_Л':'legL','нога_П':'legR','пола_белая':'torso','платье':'torso','накладка_тёмная':'torso','воротник':'torso','голова':'head',
 'плечо_линза':'upperL','плечо_линза_П':'upperR','рука_П_кулак_рукав':'foreL','рука_Л_кулак_манжета':'foreR'}
names={'лист_голова':'Голова','лист_платье':'Платье','лист_пола':'Белая пола','лист_воротник':'Воротник','лист_накладка':'Тёмная накладка','лист_рука_Л':'Рука слева (кулак с рукавом)','лист_рука_П':'Рука справа (кулак с манжетой)','лист_линза_Л':'Плечо слева (линза)','лист_линза_П':'Плечо справа (линза)','лист_коса_Л':'Коса слева (с листа)','лист_коса_П':'Коса справа (с листа)','лист_нога_Л':'Нога слева (с листа)','лист_нога_П':'Нога справа (с листа)','коса_Л':'Коса слева','коса_П':'Коса справа','нога_Л':'Нога слева','нога_П':'Нога справа','пола_белая':'Белая пола','платье':'Платье','накладка_тёмная':'Тёмная накладка','воротник':'Воротник','голова':'Голова',
 'плечо_линза':'Плечо слева','плечо_линза_П':'Плечо справа','рука_П_кулак_рукав':'Кулак с рукавом, слева','рука_Л_кулак_манжета':'Кулак с манжетой, справа'}
for k,v in fit.items(): v['parent']=parent[k]
tpl={}
import base64 as _b
for _n,_f in {'лист_коса':'sh_kosa_B_wb','лист_нога':'sh_noga_wb','лист_линза':'p_линза_wb','лист_голова':'p_голова_wb','лист_платье':'p_платье_wb','лист_пола':'p_пола_wb','лист_воротник':'p_воротник_wb','лист_накладка':'p_накладка_wb','лист_рука_Л':'p_рука_Л_wb','лист_рука_П':'p_рука_П_wb'}.items(): tpl[_n]='data:image/png;base64,'+_b.b64encode(open('/home/claude/sheet/'+_f+'_x2.png','rb').read()).decode()
for f in sorted(glob.glob(A+'шаблон_*.png')):
    tpl[f.split('/')[-1][7:-4]]='data:image/png;base64,'+base64.b64encode(open(f,'rb').read()).decode()
tpl={k:v for k,v in tpl.items() if not k.startswith('лист_')}  # drop old sheet sprites
tpl.update(json.load(open('tpl_L5b.json')))
names.update(json.load(open('names_author.json')))
h=open('template_cad.html').read()
h=h.replace('__KIN__',open('kin.js').read()).replace('__TEMPLATES__',json.dumps(tpl)).replace('__CAD__',open('cad_V5lc3.json').read()).replace('__AFIT__',open('afit_RC.json').read()).replace('__APIV__',open('apiv.json').read()).replace('__AORDER__',open('aorder_R.json').read())
h=h.replace('__FIT__',json.dumps(fit,ensure_ascii=False)).replace('__NAMES__',json.dumps(names,ensure_ascii=False))
open('figure-cad-L5b.html','w').write(h)
print(len(h)/1e6,'MB')
# own saved-state keys: the page must not pick up part placements saved by other pages (рисунок_по_CAD_автора.html uses -v13)
h = open('figure-cad-L5b.html').read().replace('kachalka-cad-author-v13', 'kachalka-cad-author-sloi-v5').replace('kachalka-puppet-v1', 'kachalka-puppet-sloi-v5')
open('figure-cad-L5b.html', 'w').write(h)
