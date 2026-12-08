import asyncio,base64
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
        pg=await b.new_page(viewport={'width':1400,'height':1300})
        await pg.goto('file:///home/claude/work/figure-puppet.html');await pg.wait_for_timeout(1500)
        await pg.evaluate("setPlaying(false);document.getElementById('oSide').click();O.ref=0.45;O.mech=false;O.skel=true;")
        for i,t in enumerate([0.0,0.125,0.25,0.375,0.5,0.625,0.75,0.875]):
            await pg.evaluate(f"phi=phiOfT({t}+0.001);render();")
            for cid in ('cv','cvRef'):
                d=await pg.evaluate(f"document.getElementById('{cid}').toDataURL('image/png')")
                open(f'seq_{i}_{cid}.png','wb').write(base64.b64decode(d.split(',')[1]))
        await b.close()
asyncio.run(main())
