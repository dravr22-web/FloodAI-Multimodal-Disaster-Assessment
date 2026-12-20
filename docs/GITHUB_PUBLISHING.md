# Publish to GitHub

Inspect the source inventory and `.gitignore` before publishing. **Do not upload** test labels, model checkpoints, proprietary datasets, personal paths or secrets.

```bat
cd /d E:\Flood_AI_GitHub_Repository
python tests\test_repository.py
git init
git add README.md .gitignore config docs scripts tests archive reference_results CODE_INVENTORY.json .github
git commit -m "Release reproducible Flood AI research source code"
git branch -M main
git remote add origin https://github.com/YOUR_ACCOUNT/YOUR_REPO.git
git push -u origin main
```

Substitute your real GitHub repository URL. The commands do **not** create a remote repository; create one on GitHub first. If you intend to license this code, add a license file after confirming rights.
