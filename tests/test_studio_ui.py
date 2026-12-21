"""Exercise the embedded Colab app with a simulated renderer; no GPU/downloads.

Run with Flask, Pillow and nbformat installed. --serve opens a loopback-only
preview with a test session and simulated rendering for browser checks.
"""
import ast
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from uuid import uuid4

import nbformat
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = nbformat.read(REPO / 'LocalFlow_Colab_TH.ipynb', as_version=4)
SOURCE = next(cell.source for cell in NOTEBOOK.cells if cell.id == 'studio')


def build_preview(root):
    """Load actual UI, input handling, render args, routes and work()."""
    drive = root / 'drive'
    model_source = drive / 'MyDrive/H3-Studio/models'
    private = drive / 'MyDrive/LocalFlow'
    models, outputs = root / 'models', root / 'outputs'
    for folder in (model_source, private, models, outputs):
        folder.mkdir(parents=True)
    ns = dict(Path=Path, json=json, math=math, subprocess=subprocess, shutil=shutil,
              uuid4=uuid4, PILImage=Image, __name__='studio_ui_test',
              drive_root=drive, SOURCE=model_source, PRIVATE=private,
              ROOT=root, MODELS=models, OUT=outputs, TELA='test-tela', env={},
              name='NVIDIA L4 (preview)', vram='24576', cc='8.9', driver='570.0',
              engine_tag='v0.5.25', PORT_BASELINE='0.3.0', site_version=None,
              follow_website_release=False, release_status='UI test fixture',
              download_missing=True, H3='H3', STILL='Image', RELAY='Relay', FLOW='Flow')
    constants = {'examples', 'UI_ASSETS', 'PAGE'}
    functions = {'weight', 'plan', 'input_path', 'prepare_inputs', 'render_args'}
    nodes = [node for node in ast.parse(SOURCE).body if
             (isinstance(node, ast.Assign) and any(
                 isinstance(t, ast.Name) and t.id in constants for t in node.targets))
             or (isinstance(node, ast.FunctionDef) and node.name in functions)]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<embedded-ui>', 'exec'), ns)
    ns['image_types'] = {'.png', '.jpg', '.jpeg'}
    start = SOURCE.index('import secrets\n')
    end = SOURCE.index('\nfrom html import escape', start)
    exec(compile(SOURCE[start:end], '<app-routes>', 'exec'), ns)
    ns['password'] = 'test-password'
    ns['prepare'] = lambda mode, scale, status: status('Simulated model preparation')
    ns['media_info'] = lambda path: {
        'streams': [{'codec_type': 'video'}, {'codec_type': 'audio'}],
        'format': {'duration': '2.0'},
    }

    def simulate_renderer(*args, **kwargs):
        time.sleep(.05)
        output = Path(args[args.index('-o') + 1])
        if output.suffix == '.png':
            Image.new('RGB', (64, 64), '#345679').save(output)
        else:
            output.write_bytes(b'SIMULATED-MP4-NOT-A-REAL-RENDER')
    ns['run'] = simulate_renderer
    return ns


class StudioUITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='localflow-ui-test-')
        self.addCleanup(self.tmp.cleanup)
        self.ns = build_preview(Path(self.tmp.name))
        self.app = self.ns['app']
        self.app.testing = True
        self.client = self.app.test_client()

    def login(self):
        self.assertEqual(self.client.post('/login', data={'password': 'test-password'},
                                         base_url='https://localhost').status_code, 302)
        with self.client.session_transaction(base_url='https://localhost') as session:
            return session['csrf']

    def test_notebook_and_embedded_page(self):
        nbformat.validate(NOTEBOOK)
        for cell in NOTEBOOK.cells:
            if cell.cell_type == 'code':
                compile(cell.source, cell.id, 'exec')
        anonymous = self.client.get('/').get_data(as_text=True)
        self.assertIn('autocomplete="current-password"', anonymous)
        self.assertNotIn('id="studio-form"', anonymous)
        self.assertNotIn('test-password', anonymous)
        self.login()
        response = self.client.get('/', base_url='https://localhost')
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertEqual(page.count('role="tab"'), 6)
        self.assertIn('id="history-grid"', page)
        self.assertIn('data:image/webp;base64,', page)
        self.assertIn('data:image/png;base64,', page)

    def test_history_and_model_info_require_session(self):
        for route in ('/jobs', '/studio-info', '/jobs/unknown', '/prompt-model'):
            self.assertEqual(self.client.get(route).status_code, 401)
        self.assertEqual(self.client.post('/enhance-prompt', json={}).status_code, 401)
        self.login()
        self.assertEqual(self.client.get('/studio-info?mode=invalid', base_url='https://localhost').status_code, 400)
        self.assertEqual(self.client.get('/studio-info?scale=oops', base_url='https://localhost').status_code, 400)

    def test_model_status_checks_size_and_private_cache(self):
        self.login()
        source = self.ns['SOURCE'] / 'one.bin'
        cache = self.ns['PRIVATE'] / 'models' / 'two.bin'
        cache.parent.mkdir()
        source.write_bytes(b'123')
        cache.write_bytes(b'12')
        self.ns['plan'] = lambda mode, scale: [
            ('fixture', 'one.bin', 3, self.ns['MODELS']),
            ('fixture', 'two.bin', 3, self.ns['MODELS']),
        ]
        data = self.client.get('/studio-info', base_url='https://localhost').json
        self.assertEqual(data['missing'], 1)
        self.assertEqual([f['available'] for f in data['files']], [True, False])
        cache.write_bytes(b'123')
        self.assertEqual(self.client.get('/studio-info', base_url='https://localhost').json['missing'], 0)

    def test_csrf_validation_and_single_gpu_lock(self):
        csrf = self.login()
        self.assertEqual(self.client.post('/jobs', data={'mode': 'Image'}, base_url='https://localhost').status_code, 403)
        self.assertEqual(self.client.post('/jobs', data={'csrf': csrf, 'mode': 'invalid'}, base_url='https://localhost').status_code, 400)
        self.assertFalse(self.ns['studio_lock'].locked())
        self.assertEqual(self.ns['job_details'], {})
        self.ns['studio_lock'].acquire()
        try:
            self.assertEqual(self.client.post('/jobs', data={'csrf': csrf, 'mode': 'Image'}, base_url='https://localhost').status_code, 409)
        finally:
            self.ns['studio_lock'].release()

    def test_six_modes_history_results_and_drive_copy(self):
        csrf = self.login()
        png = io.BytesIO()
        Image.new('RGB', (8, 8), 'blue').save(png, format='PNG')
        image = png.getvalue()
        expected = []
        for mode in self.ns['modes']:
            data = {'csrf': csrf, 'mode': mode, 'size': '544x960', 'seed': '43',
                    'frames': '107', 'scale': '4', 'prompt': '<script>alert(1)</script>'}
            if mode in ('Ref2VA', 'Talking Avatar'):
                data['reference'] = (io.BytesIO(image), 'reference.png')
            if mode == 'FL2VA':
                data['first'] = (io.BytesIO(image), 'first.png')
            if mode == 'Talking Avatar':
                data['voice'] = (io.BytesIO(b'fixture-audio'), 'voice.wav')
            if mode == 'Upscale':
                data['media'] = (io.BytesIO(image), 'source.png')
            response = self.client.post('/jobs', data=data, base_url='https://localhost')
            self.assertEqual(response.status_code, 202, response.get_data(as_text=True))
            job_id = response.json['id']
            expected.append(job_id)
            deadline = time.monotonic() + 5
            while self.ns['studio_lock'].locked() and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertFalse(self.ns['studio_lock'].locked())
            history = self.client.get('/jobs', base_url='https://localhost').json['jobs']
            self.assertEqual([job['id'] for job in history], expected)
            current = history[-1]
            self.assertEqual(current['state'], 'done', current)
            self.assertEqual(current['mode'], mode)
            self.assertEqual(current['prompt'], '<script>alert(1)</script>')
            self.assertEqual(current['size'], 'x4' if mode == 'Upscale' else '544x960')
            result = self.client.get('/' + current['url'] + '?download=1', base_url='https://localhost')
            self.assertEqual(result.status_code, 200)
            self.assertIn('attachment;', result.headers['Content-Disposition'])
            self.assertTrue((self.ns['PRIVATE'] / 'outputs' / (job_id + current['ext'])).is_file())
            result.close()


if __name__ == '__main__':
    if '--serve' in sys.argv:
        from flask import session
        from werkzeug.serving import make_server
        fixture = tempfile.TemporaryDirectory(prefix='localflow-ui-preview-')
        ns = build_preview(Path(fixture.name))
        app = ns['app']
        app.config.update(SESSION_COOKIE_SECURE=False, SESSION_COOKIE_SAMESITE='Lax')
        def preview_session():
            session.setdefault('csrf', 'local-preview-csrf')
        app.before_request_funcs[None].insert(0, preview_session)
        server = make_server('127.0.0.1', 8765, app, threaded=True)
        print('UI PREVIEW ONLY: http://127.0.0.1:8765 (simulated renderer)', flush=True)
        server.serve_forever()
    else:
        unittest.main()
