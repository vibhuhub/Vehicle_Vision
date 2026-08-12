from __future__ import annotations

import shutil
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent


def copy_tree(source: Path, destination: Path) -> None:
    for path in source.rglob("*"):
        if not path.is_file():
            continue
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        print(f"Copied: {target}")


def patch_backend_main(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    original = text

    import_line = "from app.api.roi import router as roi_router\n"
    if import_line not in text:
        marker = "from app.api.auth import router as auth_router\n"
        text = text.replace(marker, marker + import_line) if marker in text else import_line + text

    if "app.include_router(roi_router)" not in text:
        text += "\n\napp.include_router(roi_router)\n"

    if text != original:
        shutil.copy2(path, path.with_suffix(".py.roi_backup"))
        path.write_text(text, encoding="utf-8")
        print(f"Patched: {path}")


def patch_frontend_app(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    original = text

    import_line = 'import { ROIPage } from "./pages/ROIPage";\n'
    if import_line not in text:
        marker = 'import { NotFoundPage } from "./pages/NotFoundPage";\n'
        text = text.replace(marker, marker + import_line) if marker in text else import_line + text

    if 'path="roi"' not in text:
        marker = '<Route path="settings"'
        route = '<Route path="roi" element={<ROIPage/>}/>'
        index = text.find(marker)
        if index >= 0:
            text = text[:index] + route + text[index:]
        else:
            raise RuntimeError(
                "Could not patch App.tsx automatically. "
                "Use patches/frontend_App_patch.txt."
            )

    if text != original:
        shutil.copy2(path, path.with_suffix(".tsx.roi_backup"))
        path.write_text(text, encoding="utf-8")
        print(f"Patched: {path}")


def patch_frontend_layout(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    original = text

    if "Pentagon" not in text:
        text = text.replace("ScrollText", "ScrollText, Pentagon", 1)

    nav_line = '["/roi", "ROI Editor", Pentagon],'
    if nav_line not in text:
        marker = '["/settings", "Settings", Settings],'
        if marker not in text:
            raise RuntimeError(
                "Could not patch AppLayout.tsx automatically. "
                "Use patches/frontend_AppLayout_patch.txt."
            )
        text = text.replace(marker, nav_line + "\n  " + marker)

    if text != original:
        shutil.copy2(path, path.with_suffix(".tsx.roi_backup"))
        path.write_text(text, encoding="utf-8")
        print(f"Patched: {path}")


def main() -> None:
    backend = PROJECT_ROOT / "backend"
    frontend = PROJECT_ROOT / "frontend"

    if not backend.is_dir() or not frontend.is_dir():
        raise RuntimeError(
            "Extract this package inside the VehicleVision folder, "
            "beside backend and frontend."
        )

    copy_tree(PACKAGE_ROOT / "backend", backend)
    copy_tree(PACKAGE_ROOT / "frontend", frontend)

    patch_backend_main(backend / "app/main.py")
    patch_frontend_app(frontend / "src/App.tsx")
    patch_frontend_layout(frontend / "src/layouts/AppLayout.tsx")

    print("\nROI package installed successfully.")
    print("Changed files were backed up with the .roi_backup suffix.")


if __name__ == "__main__":
    main()
