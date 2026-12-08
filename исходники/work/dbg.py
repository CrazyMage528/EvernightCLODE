import asyncio,json
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
        pg=await b.new_page();await pg.goto('file:///home/claude/work/figure-cad.html');await pg.wait_for_timeout(1500)
        r=await pg.evaluate("""(()=>{setPlaying(false);const f=39;phi=f/54*360-58;const s=stateAt(phi);const out={};for(const p of PARTS){const w=partWorld(p,s);out[p.id]=[w.c[0],w.c[1],w.a*180/Math.PI,p.parent,aFrame(phi)];}return out;})()""")
        print(json.dumps({k:r[k] for k in r if 'лист' in k},ensure_ascii=False))
        await b.close()
asyncio.run(main())
