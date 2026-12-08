import json,base64,glob
A='/mnt/user-data/uploads/Фигурка-качалка/арт/'
fit=json.load(open('fit.json'))
parent={'коса_Л':'braidL','коса_П':'braidR','нога_Л':'legL','нога_П':'legR','пола_белая':'torso','платье':'torso','накладка_тёмная':'torso','воротник':'torso','голова':'head',
 'плечо_линза':'upperL','плечо_линза_П':'upperR','рука_П_кулак_рукав':'foreL','рука_Л_кулак_манжета':'foreR'}
names={'коса_Л':'Коса слева','коса_П':'Коса справа','нога_Л':'Нога слева','нога_П':'Нога справа','пола_белая':'Белая пола','платье':'Платье','накладка_тёмная':'Тёмная накладка','воротник':'Воротник','голова':'Голова',
 'плечо_линза':'Плечо слева','плечо_линза_П':'Плечо справа','рука_П_кулак_рукав':'Кулак с рукавом, слева','рука_Л_кулак_манжета':'Кулак с манжетой, справа'}
for k,v in fit.items(): v['parent']=parent[k]
tpl={}
for f in sorted(glob.glob(A+'шаблон_*.png')):
    tpl[f.split('/')[-1][7:-4]]='data:image/png;base64,'+base64.b64encode(open(f,'rb').read()).decode()
h=open('template.html').read()
h=h.replace('__KIN__',open('kin.js').read()).replace('__TEMPLATES__',json.dumps(tpl)).replace('__GIFS__',open('gifs.json').read())
h=h.replace('__FIT__',json.dumps(fit,ensure_ascii=False)).replace('__NAMES__',json.dumps(names,ensure_ascii=False))
open('figure-puppet.html','w').write(h)
print(len(h)/1e6,'MB')
