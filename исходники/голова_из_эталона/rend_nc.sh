#!/bin/bash
# usage: rend_nc.sh collar_art.png head_art.png neck_in_collar_art.png outdir
# neck rides on the collar part (same driver and placement as g_воротник), drawn under the collar, head on top
set -e
cd /home/claude/work
python3 - "$1" "$2" "$3" "$4" <<'PY'
import json,base64,cv2,sys
col,head,neck,d=sys.argv[1:5]
t=json.load(open('tpl_G.json'))
def enc(p,size):
    im=cv2.resize(cv2.imread(p,cv2.IMREAD_UNCHANGED),size,interpolation=cv2.INTER_AREA);ok,b=cv2.imencode('.png',im);return 'data:image/png;base64,'+base64.b64encode(b.tobytes()).decode()
t['img_g_воротник']=enc(col,(353,663));t['img_g_голова']=enc(head,(1098,953));t['img_шея']=enc(neck,(353,663))
json.dump(t,open('tpl_tmp_%s.json'%d,'w'))
a=json.load(open('afit_R.json'));a['шея']=dict(a['g_воротник']);a['шея']['src']='img_шея'
json.dump(a,open('afit_NC.json','w'),ensure_ascii=False)
PY
sed -e "s#tpl_N.json#tpl_tmp_$4.json#; s#figure-cad-V5n.html#figure-cad-$4.html#; s#afit_R.json#afit_NC.json#" build_N.py > build_tmp_$4.py
python3 build_tmp_$4.py >/dev/null
python3 render_frames.py figure-cad-$4.html $4 >/dev/null 2>&1 || true
ls $4 | wc -l
