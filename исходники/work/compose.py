from PIL import Image,ImageDraw,ImageFont
f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',22);fs=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
cols=[('frA','Автор (CAD Мелоншу)','эталон'),('frE','Наш механизм v3','точный: 33 детали, ~20 слоёв'),('frS1','Упрощённый','косы без своего привода')]
frames=[]
for k in range(54):
    W=Image.new('RGB',(3*400,560),'white');d=ImageDraw.Draw(W)
    for j,(dd,t1,t2) in enumerate(cols):
        o=Image.open(f'{dd}/f{k:02d}.png').convert('RGBA');bg=Image.new('RGBA',o.size,(255,255,255,255));bg.alpha_composite(o)
        W.paste(bg.convert('RGB').crop((40,60,700,860)).resize((400,485)),(j*400,70))
        d.text((j*400+14,6),t1,fill='black',font=f);d.text((j*400+14,36),t2,fill=(90,90,90),font=fs)
    frames.append(W.convert('P',palette=Image.ADAPTIVE,colors=128))
frames[0].save('/mnt/user-data/outputs/сравнение_механизмов.gif',save_all=True,append_images=frames[1:],duration=1000*0.9/54,loop=0)
frames[13].convert('RGB').save('/tmp/cmp13.png')
