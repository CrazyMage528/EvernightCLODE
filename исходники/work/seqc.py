import asyncio,base64
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
        pg=await b.new_page(viewport={'width':1400,'height':1300})
        await pg.goto('file:///home/claude/work/figure-cad.html');await pg.wait_for_timeout(1500)
        await pg.evaluate("setPlaying(false);O.ref=0.0;O.skel=false;document.getElementById('oSide').click();")
        for i,ph in enumerate([0,90,180,270]):
            await pg.evaluate(f"phi={ph};render();")
            for cid in ('cv','cvRef'):
                d=await pg.evaluate(f"document.getElementById('{cid}').toDataURL('image/png')")
                open(f'c_{i}_{cid}.png','wb').write(base64.b64decode(d.split(',')[1]))
        await b.close()
asyncio.run(main())
