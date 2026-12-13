"""Smoke-test every page in headless Chrome: load it, drive every slider/checkbox/button/stepper, and fail on any JS error.

    uv run --no-project python tools/smoke.py            # all pages
    uv run --no-project python tools/smoke.py tinygpt    # pages whose name contains "tinygpt"

Copies of the pages (with an error hook and an interaction driver injected) are served over HTTP from a
temp dir so Web Workers and same-origin error messages behave as in production. Needs Chrome/Chromium;
set CHROME=/path/to/chrome if it is not found automatically. Standard library only.
"""
import functools, http.server, os, pathlib, re, shutil, socketserver, subprocess, sys, tempfile, threading

ROOT = pathlib.Path(__file__).resolve().parent.parent
HOOK = '<script>window.__E=[];window.onerror=function(m,s,l,c){__E.push(m+" @"+(s||"").split("/").pop()+":"+l+":"+c)};window.addEventListener("unhandledrejection",function(e){var m=String(e.reason&&e.reason.message||e.reason);if(!/import|fetch|Failed to fetch|esm\\.sh/i.test(m))__E.push("promise: "+m)});</script>'
DRIVER = """<script>window.addEventListener("load",()=>{setTimeout(()=>{
 const q=s=>[...document.querySelectorAll(s)], E=(m,e)=>__E.push(m+": "+e.message);
 q('input[type=range]').forEach(s=>{try{for(const v of [s.min,s.max,(+s.min+ +s.max)/2]){s.value=v;s.dispatchEvent(new Event("input"))}}catch(e){E("slider "+s.id,e)}});
 q('input[type=checkbox]').forEach(c=>{try{c.click();c.click()}catch(e){E("checkbox "+c.id,e)}});
 q('input[type=number],input[type=text],textarea').forEach(n=>{try{n.dispatchEvent(new Event("input"))}catch(e){E("input "+n.id,e)}});
 q('select').forEach(n=>{try{n.dispatchEvent(new Event("change"))}catch(e){E("select "+n.id,e)}});
 q('main button, .demo button, .quiz button').forEach(b=>{try{b.click()}catch(e){E("button "+(b.id||b.textContent.trim()),e)}});
 q('.stepper-dots span').forEach(s=>{try{s.click()}catch(e){E("stepper",e)}});
 q('table.mat td').slice(0,40).forEach(td=>{try{td.click()}catch(e){E("cell",e)}});
 setTimeout(()=>{const d=document.createElement("pre");d.id="SMOKE";d.textContent="ERRS["+__E.join(" || ")+"]";document.body.appendChild(d)},3000);
},1500)});</script>"""

def find_chrome():
    for c in [os.environ.get("CHROME"), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", shutil.which("google-chrome"), shutil.which("google-chrome-stable"), shutil.which("chromium"), shutil.which("chromium-browser")]:
        if c and os.path.exists(c):
            return c
    sys.exit("Chrome not found; set CHROME=/path/to/chrome")

def main():
    chrome, filt = find_chrome(), sys.argv[1:]
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="smoke-"))
    for d in ["assets", "notebooks"]:
        (tmp / d).symlink_to(ROOT / d)
    pages = sorted(p for p in ROOT.glob("*.html") if not filt or any(f in p.name for f in filt))
    for p in pages:
        s = p.read_text(encoding="utf-8").replace("<head>", "<head>" + HOOK, 1).replace("</body>", DRIVER + "</body>")
        (tmp / p.name).write_text(s, encoding="utf-8")
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a): pass
    handler = functools.partial(Quiet, directory=str(tmp))
    srv = socketserver.TCPServer(("127.0.0.1", 0), handler); port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    failed = 0
    for p in pages:
        try:
            r = subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-sandbox", f"--user-data-dir={tmp}/profile-{p.stem}",
                                "--virtual-time-budget=15000", "--window-size=1400,2400", "--dump-dom", f"http://127.0.0.1:{port}/{p.name}"],
                               capture_output=True, text=True, timeout=180)
            m = re.search(r'<pre id="SMOKE">([^<]*)', r.stdout)
            res = m.group(1) if m else "NO RESULT (page did not finish)"
        except subprocess.TimeoutExpired:
            res = "TIMEOUT"
        ok = res == "ERRS[]"
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {p.name:24s} {'' if ok else res}")
    srv.shutdown(); shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(pages) - failed}/{len(pages)} pages passed")
    sys.exit(1 if failed else 0)

if __name__ == "__main__":
    main()
