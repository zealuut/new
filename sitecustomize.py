import os
import site
import sys
from pathlib import Path


def _add_user_site_packages() -> None:
    try:
        user_site = site.getusersitepackages()
    except Exception:
        return

    if not user_site:
        return

    if os.path.isdir(user_site) and user_site not in sys.path:
        sys.path.append(user_site)


def _add_repo_vendor_packages() -> None:
    vendor_dir = Path(__file__).resolve().parent / ".vendor"
    if vendor_dir.is_dir():
        vendor_path = str(vendor_dir)
        if vendor_path not in sys.path:
            sys.path.insert(0, vendor_path)


_add_repo_vendor_packages()
_add_user_site_packages()
