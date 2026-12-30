import functools, http.server, os, sys, threading
from playwright.sync_api import sync_playwright
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
    def translate_path(self, path): return super().translate_path(path.replace("/BackpropBytes", "", 1))
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(H, directory="_site"))
threading.Thread(target=srv.serve_forever, daemon=True).start()
os.makedirs("shots", exist_ok=True)
ls = lambda d, n: d + "/" + next(f for f in sorted(os.listdir("_site/" + d)) if f.startswith(n))
PAGES = dict(home="index.html", lesson=ls("learn", "05-"), part=ls("parts", "01-"), empty=ls("parts", "07-"), graph="graph.html",
             syllabus=ls("syllabus", "05-"), guide="vllm/index.html", dive=ls("topics", "0"), library="library.html", missing="404.html", read="notes/backpropagation.html")
SIZES = dict(small=(1366, 633), laptop=(1440, 789), big=(1920, 945), short=(1280, 585), tablet=(820, 1100), phone=(390, 844), tiny=(360, 740))
only = sys.argv[1]; log = open("shots/log-%s.txt" % only, "w")
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    for size, (w, h) in [(only, SIZES[only])]:
        for theme in ("dark", "light"):
            c = b.new_context(viewport=dict(width=w, height=h)); c.add_init_script("localStorage.setItem('bb-theme','%s')" % theme)
            pg = c.new_page()
            pg.on("pageerror", lambda e: print(size, theme, pg.url, "ERROR", e, file=log))
            for name, url in PAGES.items():
                if name not in ("home", "part", "empty", "missing", "lesson") or name != "home" and (size not in ("small", "laptop", "phone") or theme == "light" and size != "laptop"): continue
                pg.goto("http://127.0.0.1:%d/BackpropBytes/" % srv.server_port + url); pg.wait_for_timeout(5500 if name == "home" else 3500 if name == "graph" else 700)
                m = pg.evaluate("[document.documentElement.scrollHeight,innerHeight,document.documentElement.scrollWidth,innerWidth]")
                print(size, theme, name, m, file=log)
                pg.screenshot(path=f"shots/{name}-{size}-{theme}.png")
                if name == "home" and size in ("laptop", "phone") and theme == "dark":
                    pg.fill("#q", "attention"); pg.wait_for_timeout(1500); pg.screenshot(path=f"shots/search-{size}.png")
                if name == "lesson" and size == "phone":
                    pg.click("#menu"); pg.wait_for_timeout(600); pg.screenshot(path="shots/menu-phone.png")
            c.close()
log.close()
