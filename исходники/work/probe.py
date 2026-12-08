import asyncio,base64,sys,json
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
        pg=await b.new_page(viewport={'width':1400,'height':1300});await pg.goto('file:///home/claude/work/figure-cad.html');await pg.wait_for_timeout(1500)
        r=await pg.evaluate("(()=>{setPlaying(false);phi=0;render();return {VX:VX,VY:VY,SC:SC,f:aFrame(0),NA:NA,PA:PHI_ART}})()")
        print(json.dumps(r))
        d=await pg.evaluate("document.getElementById('cv').toDataURL('image/png')");open('probe_cv.png','wb').write(base64.b64decode(d.split(',')[1]))
        await b.close()
asyncio.run(main())
