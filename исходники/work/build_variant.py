import json,sys,subprocess
cadf,outf=sys.argv[1],sys.argv[2]
s=open('build_cad.py').read().replace("open('cad.json').read()","open('%s').read()"%cadf).replace("open('figure-cad.html','w')","open('%s','w')"%outf)
exec(compile(s,'build_cad_variant','exec'))
