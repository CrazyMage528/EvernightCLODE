import asyncio,sys
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
        pg=await b.new_page(viewport={'width':1400,'height':1300})
        errs=[];pg.on('console',lambda m: errs.append(m.type+': '+m.text) if m.type in('error','warning') else None);pg.on('pageerror',lambda e:errs.append('PAGEERR '+str(e)))
        await pg.goto('file:///home/claude/work/'+__import__('os').environ.get('PAGE','figure-puppet.html')+'');await pg.wait_for_timeout(1500)
        await pg.evaluate(sys.argv[1] if len(sys.argv)>1 else '0')
        await pg.wait_for_timeout(400)
        el=await pg.query_selector('.main');await el.screenshot(path='shot.png')
        print('\n'.join(errs) or 'no errors')
        await b.close()
asyncio.run(main())
