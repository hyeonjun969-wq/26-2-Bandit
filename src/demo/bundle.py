"""demo/index.html + style.css + app.js + data/demo_data.js → 파일 하나 (demo/pulse_seller_demo.html).
서버 없이 열거나 다른 사람에게 파일 하나로 보낼 때 사용.  python -m src.demo.bundle"""
from ..etl import config as C

D = C.ROOT / "demo"


def main():
    html = (D / "index.html").read_text(encoding="utf-8")
    css = (D / "style.css").read_text(encoding="utf-8")
    data = (D / "data" / "demo_data.js").read_text(encoding="utf-8").replace("</", "<\\/")
    app = (D / "app.js").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="style.css">', f"<style>\n{css}</style>")
    html = html.replace('<script src="data/demo_data.js"></script>', f"<script>{data}</script>")
    html = html.replace('<script src="app.js"></script>', f"<script>\n{app}</script>")
    out = D / "pulse_seller_demo.html"
    out.write_text(html, encoding="utf-8")
    print(out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
