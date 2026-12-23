"""Haalt ICON-D2 velden bij DWD en maakt er doorzichtige kaartplaatjes van (map site/radar)."""
import datetime as dt, json, pathlib, re, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests, eccodes as ec
from PIL import Image
from scipy.spatial import cKDTree

BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p/"
OUT = pathlib.Path("site/radar"); OUT.mkdir(parents=True, exist_ok=True)
W, E_, S, N = 0.0, 11.0, 49.0, 55.8

# naam: (DWD-parameter, label, eenheid, drempels, kleuren)
C = ["#7fd0ff","#2e8bef","#1546c0","#2fb344","#f6e11c","#f7941d","#e5261f","#a3146b","#d94cf0"]
FIELDS = {
 "radar": ("DBZ_CMAX","Radar (dBZ)","dBZ",[7,15,23,31,39,45,51,57,63],C),
 "cape":  ("CAPE_ML","CAPE","J/kg",[50,100,250,500,750,1000,1500,2000,3000],C),
 "uh":    ("UH_MAX","Updraft helicity","m²/s²",[10,25,50,75,100,150,200,300,400],C),
 "lpi":   ("LPI_MAX","Bliksempotentieel","J/kg",[0.1,0.5,1,2,5,10,20,30,50],C),
}
http = requests.Session()

def listing(url):
    r = http.get(url, timeout=60); r.raise_for_status()
    names = [urllib.parse.unquote(h.rstrip("/").split("/")[-1]) for h in re.findall(r'href="([^"]+)"', r.text)]
    return sorted(n for n in names if n and n[0] != ".")

def path(param, run, step=""):
    return f"{BASE}{param}/r/{urllib.parse.quote(run)}/s/{step}"

def fetch(url):
    r = http.get(url, timeout=(10, 60)); r.raise_for_status()
    return r.content

def read(data):
    g = ec.codes_new_from_message(data)
    ec.codes_set(g, "missingValue", -999)
    v = ec.codes_get_values(g); ec.codes_release(g)
    return v

# nieuwste run die al helemaal (tot +48 uur) klaarstaat
for run in reversed([r for r in listing(BASE + "DBZ_CMAX/r/") if r.startswith("20")]):
    if "PT048H00M.grib2" in listing(path("DBZ_CMAX", run)):
        break
else:
    raise SystemExit("Geen complete run gevonden")

def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)]

# doelraster in Web Mercator, zodat het exact op de kaart past
merc = lambda lat: np.log(np.tan(np.pi/4 + np.radians(lat)/2))
width = 600
height = int(width * (merc(N) - merc(S)) / np.radians(E_ - W))
lons = W + (np.arange(width) + .5) * (E_ - W) / width
ys = merc(N) - (np.arange(height) + .5) * (merc(N) - merc(S)) / height
lats = np.degrees(2*np.arctan(np.exp(ys)) - np.pi/2)
glon, glat = np.meshgrid(lons, lats)
tree = cKDTree(xyz(read(fetch(path("CLAT", run, "PT000H00M.grib2"))), read(fetch(path("CLON", run, "PT000H00M.grib2")))))
dist, idx = tree.query(xyz(glat.ravel(), glon.ravel()))
outside = dist > 0.0008  # ongeveer 5 km

start = dt.datetime.fromisoformat(run).replace(tzinfo=dt.timezone.utc)
index = {"run": start.isoformat(), "bounds": [W, S, E_, N], "layers": {}}

def frame(key, step, data):
    _, _, _, levels, colors = FIELDS[key]
    v = read(data)[idx]
    v[outside] = -999
    lut = np.array([(0,0,0,0)] + [tuple(bytes.fromhex(c[1:])) + (220,) for c in colors], np.uint8)
    img = lut[np.searchsorted(levels, v, side="right")].reshape(height, width, 4)
    name = f"{key}_{step[:-6]}.png"
    Image.fromarray(img, "RGBA").save(OUT / name)
    h, m = map(int, re.match(r"PT(\d+)H(\d+)M", step).groups())
    return {"time": (start + dt.timedelta(hours=h, minutes=m)).isoformat(), "file": name}

with ThreadPoolExecutor(6) as pool:
    for key, (param, label, unit, levels, colors) in FIELDS.items():
        try:
            # radar per kwartier, de rest per uur
            steps = [s for s in listing(path(param, run)) if s.endswith("M.grib2" if key == "radar" else "H00M.grib2")]
            print(key, "start:", len(steps), "bestanden", flush=True)
            frames = []
            for i in range(0, len(steps), 12):
                part = steps[i:i+12]
                for step, data in zip(part, pool.map(fetch, [path(param, run, s) for s in part])):
                    frames.append(frame(key, step, data))
                print(key, len(frames), "/", len(steps), flush=True)
            frames.sort(key=lambda f: f["time"])
            index["layers"][key] = {"label": label, "unit": unit, "levels": levels, "colors": colors, "frames": frames}
        except Exception as err:  # één ontbrekend veld mag de rest niet tegenhouden
            print(key, "mislukt:", err)
if "radar" not in index["layers"]:
    raise SystemExit("Radar niet gemaakt; vorige versie blijft online")
(OUT / "index.json").write_text(json.dumps(index))
