"""Native Windows folder & file picker dialogs via an isolated tkinter subprocess."""
from __future__ import annotations

import json
import subprocess
import sys
from typing import Optional


def pick_folder(title: str = "Seleccionar carpeta de modelos") -> Optional[str]:
    """Open a topmost native folder picker dialog and return the chosen path or None."""
    script = (
        "import json, sys, tkinter as tk; from tkinter import filedialog; "
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
        "p = filedialog.askdirectory(title=sys.argv[1]); "
        "print(json.dumps(p or ''))"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", script, title],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode == 0 and res.stdout.strip():
            val = json.loads(res.stdout.strip().splitlines()[-1])
            return val or None
    except Exception:
        return None
    return None


def pick_file(
    title: str = "Seleccionar archivo",
    filetypes: Optional[list[tuple[str, str]]] = None,
) -> Optional[str]:
    """Open a topmost native file picker dialog and return the chosen path or None."""
    ft = filetypes or [("Todos los archivos", "*.*")]
    script = (
        "import json, sys, tkinter as tk; from tkinter import filedialog; "
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
        "ft = [tuple(x) for x in json.loads(sys.argv[2])]; "
        "p = filedialog.askopenfilename(title=sys.argv[1], filetypes=ft); "
        "print(json.dumps(p or ''))"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", script, title, json.dumps(ft)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode == 0 and res.stdout.strip():
            val = json.loads(res.stdout.strip().splitlines()[-1])
            return val or None
    except Exception:
        return None
    return None
