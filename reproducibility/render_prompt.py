#!/usr/bin/env python3
"""Render a frozen text template with metadata; no model/API calls."""
from pathlib import Path
import argparse
import json
import sys

p = argparse.ArgumentParser()
p.add_argument('template')
p.add_argument('--metadata', type=Path, help='UTF-8 JSON text; preserved byte-for-byte')
a = p.parse_args()
templates = json.loads((Path(__file__).resolve().parent / 'templates.json').read_text())
if a.template not in templates:
    p.error('Choose one of: ' + ', '.join(templates))
prompt = templates[a.template]
for placeholder in ['{{METADATA_JSON}}', '{{COUNTERFACTUAL_METADATA_JSON}}']:
    if placeholder in prompt:
        if not a.metadata:
            p.error('--metadata is required for this template')
        prompt = prompt.replace(placeholder, a.metadata.read_bytes().decode('utf-8'))
sys.stdout.write(prompt)
