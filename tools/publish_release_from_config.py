#!/usr/bin/env python3
"""Publish release to GitHub from publish_config.json.

This script reads the publish_config.json and, if GH_PUBLISH is set,
uses the GitHub REST API to create a draft release and upload assets.
It expects the following environment variables to be set if performing the publish:
- GITHUB_TOKEN: Your personal access token with repo scope
- GH_OWNER: repository owner (default: publish_config.json owner)
- GH_REPO: repository name (default: publish_config.json repo)

Note: For safety, this script does not print the token.
"""
import json
import os
import sys
import urllib.request
from urllib.error import HTTPError
from urllib.parse import urlencode

CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', 'publish_config.json')
CONFIG_PATH = os.path.abspath(CONFIG_PATH)

def main():
    with open(CONFIG_PATH, 'r') as f:
        cfg = json.load(f)

    owner = cfg.get('owner')
    repo = cfg.get('repo')
    release_type = cfg.get('release_type', 'draft')
    assets = cfg.get('assets', [])
    pdfs = cfg.get('pdfs', [])
    consolidation = cfg.get('consolidation', 'one_release')

    token = os.environ.get('GITHUB_TOKEN') or os.environ.get('GH_TOKEN')
    if not token:
        print("[WARN] No GITHUB_TOKEN found. Set GITHUB_TOKEN to publish.")
        return 0

    base_url = f"https://api.github.com/repos/{owner}/{repo}"
    headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github+json"}

    # 1) Create draft release
    data = {
        'tag_name': 'ai_hybrid_swarm_research',
        'name': 'ai_hybrid_swarm_research Publication (Draft)',
        'body': 'Draft release containing master publication bundle and reproducibility assets. PDFs will be attached once built.',
        'draft': True,
        'prerelease': False
    }
    req = urllib.request.Request(base_url + '/releases', data=json.dumps(data).encode(), headers=headers, method='POST')
    with urllib.request.urlopen(req) as resp:
        release = json.loads(resp.read().decode())
    release_id = release.get('id')
    upload_url = release.get('upload_url', '').split('{')[0]

    def upload_asset(path, name):
        import mimetypes
        mime = mimetypes.guess_type(name)[0] or 'application/octet-stream'
        url = f"{upload_url}?name={name}"
        with open(path, 'rb') as f:
            data = f.read()
        req2 = urllib.request.Request(url, data=data, headers={**headers, 'Content-Type': mime}, method='POST')
        with urllib.request.urlopen(req2) as r:
            return json.loads(r.read().decode())

    # Upload core assets
    for a in assets:
        path = os.path.join(os.getcwd(), a['path'] if not a['path'].startswith('/') else a['path'])
        name = os.path.basename(a['path'])
        if os.path.exists(path):
            upload_asset(path, name)
            print(f"Uploaded asset: {name}")
        else:
            print(f"Warning: asset not found {path}")

    # Upload PDFs if provided
    for pdf in pdfs:
        path = pdf.get('path')
        if path and os.path.exists(path):
            upload_asset(path, os.path.basename(path))
            print(f"Uploaded PDF: {path}")

    print(f"Draft release created (id={release_id}). Review at: {release.get('html_url')}")

if __name__ == '__main__':
    sys.exit(main())
