"""Entry point for running the Streamlit GUI as a PyInstaller executable."""
import sys
from pathlib import Path

from streamlit.web import cli as stcli


def main():
    base_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    if str(base_dir) not in sys.path:
        sys.path.insert(0, str(base_dir))

    app_path = base_dir / "GUI" / "app.py"

    sys.argv = [
        "streamlit",
        "run",
        str(app_path),
        "--global.developmentMode=false",
        "--server.headless=false",
        "--browser.gatherUsageStats=false",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()