import asyncio,base64,sys
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
        pg=await b.new_page(viewport={'width':1400,'height':1300});await pg.goto('file:///mnt/user-data/outputs/gpt16/рисунок_по_CAD_автора_GPT.html');await pg.wait_for_timeout(1500)
        await pg.evaluate(sys.argv[1]);await pg.wait_for_timeout(300)
        for cid in ('cv','cvRef'):
            d=await pg.evaluate(f"document.getElementById('{cid}').toDataURL('image/png')");open(f'one_{cid}.png','wb').write(base64.b64decode(d.split(',')[1]))
        await b.close()
asyncio.run(main())
