"""Probe accessibility of public external crowd datasets."""
import ssl
import urllib.request

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

urls = {
    "Oxford Town Centre Video": "http://www.robots.ox.ac.uk/ActiveVision/Research/Projects/2009bbenfold_headpose/Datasets/TownCentreXVID.avi",
    "Oxford Town Centre GT": "http://www.robots.ox.ac.uk/ActiveVision/Research/Projects/2009bbenfold_headpose/Datasets/TownCentre-groundtruth.top",
    "Mall Dataset (CUHK Personal)": "http://personal.ie.cuhk.edu.hk/~ccloy/files/datasets/mall_dataset.zip",
    "ShanghaiTech Part B (Dropbox Mirror)": "https://www.dropbox.com/s/7e5f1f99n4h3ecl/part_B_final.zip?dl=1",
}

for name, url in urls.items():
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}, method="HEAD")
        with urllib.request.urlopen(req, timeout=10, context=ctx) as resp:
            cl = resp.headers.get("Content-Length", "unknown")
            print(f"[ACCESSIBLE] {name}: HTTP {resp.status}, Content-Length: {cl}")
    except Exception as e:
        print(f"[BLOCKED] {name}: {type(e).__name__}: {e}")
