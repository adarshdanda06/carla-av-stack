"""Write a Bench2Drive route file with only some routes, picked by town or by count.

  python colab/pick_routes.py IN.xml OUT.xml --skip-towns Town12 Town13 --max 10
Town12 and Town13 are very large maps that may not fit in a standard Colab runtime's memory.
"""
import argparse
import xml.etree.ElementTree as ET

ap = argparse.ArgumentParser()
ap.add_argument("inp")
ap.add_argument("out")
ap.add_argument("--skip-towns", nargs="*", default=[])
ap.add_argument("--max", type=int, default=0)
a = ap.parse_args()
tree = ET.parse(a.inp)
root = tree.getroot()
kept = 0
for r in list(root):
    if r.tag != "route":
        continue
    if r.get("town") in a.skip_towns or (a.max and kept >= a.max):
        root.remove(r)
    else:
        kept += 1
tree.write(a.out)
print(f"{kept} routes -> {a.out}:", sorted({r.get('town') for r in root if r.tag == 'route'}))
