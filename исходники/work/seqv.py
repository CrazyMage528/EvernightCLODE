import asyncio,base64
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
        pg=await b.new_page(viewport={'width':1400,'height':1300})
        await pg.goto('file:///home/claude/work/figure-video.html');await pg.wait_for_timeout(1500)
        await pg.evaluate("setPlaying(false);O.ref=0.5;O.mech=false;O.skel=true;")
        for i,ph in enumerate([0,90,180,270]):
            await pg.evaluate(f"phi={ph};render();")
            d=await pg.evaluate("document.getElementById('cv').toDataURL('image/png')")
            open(f'v_{i}.png','wb').write(base64.b64decode(d.split(',')[1]))
        await b.close()
asyncio.run(main())
