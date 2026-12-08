import asyncio,base64,sys,os
from playwright.async_api import async_playwright
async def main(html,outdir):
    os.makedirs(outdir,exist_ok=True)
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
        pg=await b.new_page(viewport={'width':1400,'height':1300});await pg.goto('file://'+os.path.abspath(html));await pg.wait_for_timeout(1500)
        for f in range(54):
            await pg.evaluate(f"setPlaying(false);phi={f}/54*360-58;render();")
            d=await pg.evaluate("document.getElementById('cv').toDataURL('image/png')");open(f'{outdir}/f{f:02d}.png','wb').write(base64.b64decode(d.split(',')[1]))
        await b.close()
asyncio.run(main(sys.argv[1],sys.argv[2]))
