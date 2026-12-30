"""Open every built page in Chrome at phone width and fail if a page scrolls sideways.

Usage: python ui/tools/check_width.py _site [WIDTH]      (WIDTH in px, default 360)

Needs only Chrome or Chromium (GitHub's Ubuntu runners have it; set CHROME for another place).
It serves the site on this machine, loads each page in a frame of that width, waits until fonts, maths
and diagrams are drawn, and names the elements that stick out. Code, tables and diagrams may be wider
than the screen: they scroll in their own box.
"""
import http.server, json, os, re, shutil, subprocess, sys, tempfile, threading
from urllib.parse import urlsplit

LIMIT = 480  # seconds for the whole run
HARNESS = r"""<!doctype html><meta charset="utf-8"><title>width check</title><body><script>
var PAGES=__PAGES__,WIDTH=__WIDTH__,out=[],next=0;
function wait(ms){return new Promise(function(r){setTimeout(r,ms)})}
function sticksOut(d,w){ /* the elements past the right edge that are not in a box that scrolls or hides them */
 var win=d.defaultView,bad=[];
 d.querySelectorAll('main *,header *').forEach(function(x){
  if(bad.length>3||x.getBoundingClientRect().right<=w+1)return;
  for(var p=x.parentElement;p&&p!==d.body;p=p.parentElement)if(win.getComputedStyle(p).overflowX!=='visible')return;
  bad.push(x.tagName.toLowerCase()+(x.className&&x.className.baseVal===undefined?'.'+x.className:'')+' "'+x.textContent.trim().slice(0,50)+'"')});
 return bad}
async function one(page){
 var f=document.createElement('iframe');f.style.cssText='position:fixed;left:0;top:0;border:0;height:740px;width:'+WIDTH+'px';
 var loaded=new Promise(function(r){f.onload=r});f.src=page;document.body.appendChild(f);
 await Promise.race([loaded,wait(20000)]);
 var d=f.contentDocument,e=d.documentElement;await Promise.race([d.fonts.ready,wait(5000)]);
 for(var i=0;i<60&&d.querySelector('pre.mermaid:not([data-processed])');i++)await wait(100);
 await wait(60);
 if(!d.getElementById('main'))out.push(page+': did not load');
 else if(e.scrollWidth>e.clientWidth)out.push(page+': '+e.scrollWidth+' px wide on a '+e.clientWidth+' px screen: '+sticksOut(d,e.clientWidth).join(', '));
 f.remove()}
async function work(){while(next<PAGES.length){var p=PAGES[next++];try{await one(p)}catch(err){out.push(p+': '+err)}}}
Promise.all([work(),work(),work(),work()]).then(function(){return fetch('_done',{method:'POST',body:JSON.stringify(out)})});
</script>"""


def main(site, width=360):
    chrome = os.environ.get("CHROME") or next(filter(None, map(shutil.which, (
        "google-chrome", "google-chrome-stable", "chromium", "chromium-browser"))), None)
    if not chrome:
        sys.exit("check_width: no Chrome found; set CHROME to its path")
    pages = []
    for d, _, fs in os.walk(site):
        for f in fs:
            p = os.path.join(d, f)
            if f.endswith(".html") and not re.search(r"http-equiv=.refresh", open(p, encoding="utf-8").read(1000)):
                pages.append(os.path.relpath(p, site).replace(os.sep, "/"))
    # the 404 page has a <base>, so the site must sit at the same path as when it is live
    base = urlsplit(json.load(open(os.path.join(site, "tree.json"), encoding="utf-8"))["site"]).path
    harness = HARNESS.replace("__PAGES__", json.dumps(sorted(pages))).replace("__WIDTH__", str(int(width)))
    result, finished = [], threading.Event()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def translate_path(self, path):
            return super().translate_path("/" + path[len(base):] if path.startswith(base) else "/none")

        def do_GET(self):
            if self.path != base + "_check":
                return super().do_GET()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(harness.encode())

        def do_POST(self):
            result.extend(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()
            finished.set()

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), lambda *a: Handler(*a, directory=site))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        run = subprocess.Popen([chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                                "--remote-debugging-port=0", "--user-data-dir=" + tmp, "--window-size=1200,900",
                                "http://127.0.0.1:%d%s_check" % (srv.server_port, base)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ok = finished.wait(LIMIT)
        run.terminate()
        run.wait(20)
    srv.shutdown()
    if not ok:
        sys.exit("check_width: Chrome gave no answer in %d seconds" % LIMIT)
    print("\n".join(sorted(result)))
    print("checked %d pages at %s px, %d problems" % (len(pages), width, len(result)))
    return 1 if result else 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
