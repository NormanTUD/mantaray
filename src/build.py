from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE.parent / "manta_manifold.py"

core = (BASE / "core.py").read_text(encoding="utf-8")
css = (BASE / "style.css").read_text(encoding="utf-8")
body = (BASE / "body.html").read_text(encoding="utf-8")
js = "\n".join(p.read_text(encoding="utf-8") for p in sorted(BASE.glob("app_*.js")))

favicon = """<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%23050d16'/%3E%3Cpath d='M32 12C37 20 46 24 58 25 50 30 43 34 38 44 35 50 33 52 32 54 31 52 29 50 26 44 21 34 14 30 6 25 18 24 27 20 32 12Z' fill='none' stroke='%2367f4df' stroke-width='2.4'/%3E%3C/svg%3E">"""

html = f"""<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#03070e">
<title>MANTA — Rips-Manigfaltigkeiten durch Transformer-Schichten</title>
{favicon}
<style>
{css}
</style>
</head>
<body>
{body}
<script>
const BOOT = __BOOT_JSON__;
{js}
</script>
</body>
</html>
"""

if '"""' in html:
    raise SystemExit("HTML template contains triple double quotes; cannot embed safely.")

marker = 'HTML_TEMPLATE = r"""__MANTA_HTML_TEMPLATE__"""'
if marker not in core:
    raise SystemExit("Placeholder not found in core.py")
out = core.replace(marker, 'HTML_TEMPLATE = r"""' + html + '"""')
OUT.write_text(out, encoding="utf-8")
OUT.chmod(0o755)
print(f"wrote {OUT} ({len(out):,} bytes)")
