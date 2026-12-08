import cv2,numpy as np
JOBS={'голова':(9,0,'/home/claude/g/g_голова_ai.png',True),'воротник':(8,0,'/home/claude/g/g_воротник_fin.png',False),
 'рука_Л':(7,0,'/home/claude/g/g_рука_Л_ai.png',True),'рука_П':(6,0,'/home/claude/g/g_рука_П_ai.png',True),
 'линза':(4,0,'/home/claude/g/g_линза_ai.png',True),'накладка':(1,0,'/home/claude/g/g_накладка_ai.png',True),
 'коса_Л':(10,0,'/home/claude/g/g_коса_Л_ai.png',True),'коса_П':(10,1,'/home/claude/g/g_коса_П_ai.png',True),
 'нога':(2,0,'/home/claude/g/g_нога_fin.png',True),'платье':(3,0,'/home/claude/g/g_платье_fin.png',False),'пола':(5,0,'/home/claude/sheet/p_пола_wb_sh_x2.png',True)}
def comp_k(i,k):
    s=cv2.imread('/home/claude/gpt/g%d.png'%i,-1);m=(s[...,3]>20).astype(np.uint8)
    n,lb,st,_=cv2.connectedComponentsWithStats(m);ks=[j for j in range(1,n) if st[j,4]>20000];ks.sort(key=lambda j:st[j,0])
    j=ks[k];x,y,w,h=st[j,:4];sel=cv2.dilate((lb==j).astype(np.uint8),np.ones((5,5),np.uint8));s=s.copy();s[...,3]=s[...,3]*sel
    return s[max(y-6,0):y+h+6,max(x-6,0):x+w+6].astype(np.float32)
