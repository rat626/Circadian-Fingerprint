"""Publish the shareable website to GitHub Pages (the gh-pages branch).

  python application/deploy.py                       # publishes output/site (sample data only)
  python application/deploy.py --real-data-ok        # publishes output/site built from real data

output/site never contains anyone's hour-by-hour readings (run_pipeline.py builds
it with public=True). Even so, real participant data only goes public if you pass
--real-data-ok: check with the participants/organizers first, since the repo and
the site are public.

The site appears at https://<user>.github.io/<repo>/ a minute or two after the push.
If it doesn't, turn it on once in the repo: Settings -> Pages -> Branch: gh-pages.
"""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--site", default=str(ROOT / "output" / "site"))
parser.add_argument("--real-data-ok", action="store_true",
                    help="Allow publishing a site built from real participant data")
args = parser.parse_args()

site = Path(args.site)
data_file = site / "data.js"
if not data_file.exists():
    raise SystemExit(f"No site in {site}. Run run_pipeline.py first.")
data = json.loads(data_file.read_text()[len("window.DATA = "):].rstrip().rstrip(";"))
if not data.get("public"):
    raise SystemExit("This build still has hour-by-hour data. Deploy output/site, not output/web.")
if not data.get("sample") and not args.real_data_ok:
    raise SystemExit("This site is built from REAL participant data. Re-run with --real-data-ok "
                     "once the participants/organizers are fine with it being public.")

remote = git("remote", "get-url", "origin", cwd=ROOT)
with tempfile.TemporaryDirectory() as tmp:
    for f in site.iterdir():
        shutil.copy(f, tmp)
    (Path(tmp) / ".nojekyll").touch()          # serve files as-is
    git("init", "-q", cwd=tmp)
    git("checkout", "-q", "-b", "gh-pages", cwd=tmp)
    git("add", "-A", cwd=tmp)
    git("-c", "user.name=Circadian Fingerprint", "-c", "user.email=noreply@users.noreply.github.com",
        "commit", "-q", "-m", "Publish website", cwd=tmp)
    git("push", "-q", "--force", remote, "gh-pages", cwd=tmp)

owner_repo = remote.rstrip("/").removesuffix(".git").split("github.com")[-1].strip("/:")
owner, repo = owner_repo.split("/")[-2:]
print(f"Pushed to gh-pages. Site: https://{owner.lower()}.github.io/{repo}/")
