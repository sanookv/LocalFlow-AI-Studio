"""Local Gemma task, cache and worker contract tests; no model/GPU downloads."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

from test_studio_ui import build_preview


class LocalGemmaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='localflow-gemma-test-')
        self.addCleanup(self.tmp.cleanup)
        self.ns = build_preview(Path(self.tmp.name))
        self.app = self.ns['app']
        self.app.testing = True
        self.client = self.app.test_client()
        self.model = self.ns['SOURCE'] / 'text_encoders' / self.ns['GEMMA_MODEL_NAME']
        self.model.parent.mkdir()
        self.model.write_bytes(b'fixture-weights-not-a-real-model')
        self.client.post('/login', data={'password': 'test-password'}, base_url='https://localhost')
        with self.client.session_transaction(base_url='https://localhost') as session:
            self.csrf = session['csrf']

    def enhance(self, **changes):
        data = dict(prompt='A person walks through the rain.', mode='Image')
        data.update(changes)
        return self.client.post('/enhance-prompt', json=data, headers={'X-CSRF-Token': self.csrf},
                                base_url='https://localhost')

    def wait(self, task_id):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            response = self.client.get('/enhance-prompt/' + task_id, base_url='https://localhost')
            if response.json['state'] != 'working' and not self.ns['studio_lock'].locked():
                return response.json
            time.sleep(.01)
        self.fail('Local Gemma task did not finish')

    def test_async_enhancement_for_five_modes_uses_existing_model(self):
        calls = []
        prompt = '<Picture 1> walks. <d>[Thai] สวัสดี</d>'
        def generate(source, models, root, text, mode, status):
            calls.append((source, text, mode))
            status('Simulated local Gemma')
            return text + ' Soft side lighting.'
        with patch.dict(self.ns, generate_local_prompt=generate):
            for mode in ('Image', 'T2VA', 'FL2VA', 'Ref2VA', 'Talking Avatar'):
                response = self.enhance(prompt=prompt, mode=mode)
                self.assertEqual(response.status_code, 202)
                result = self.wait(response.json['id'])
                self.assertEqual(result['state'], 'done')
                self.assertEqual(result['prompt'], prompt + ' Soft side lighting.')
                self.assertEqual(result['model'], self.model.name)
        self.assertEqual(len(calls), 5)
        self.assertTrue(all(call[0] == self.ns['SOURCE'] for call in calls))
        self.assertFalse(self.ns['job_details'])
        self.assertFalse(self.ns['studio_lock'].locked())

    def test_validation_and_csrf_do_not_start_inference(self):
        def forbidden(*args, **kwargs):
            self.fail('Invalid requests must not run inference')
        with patch.dict(self.ns, generate_local_prompt=forbidden):
            for changes in (dict(prompt=''), dict(prompt=[]), dict(prompt='x'*12001),
                            dict(mode='Upscale'), dict(mode=[])):
                self.assertEqual(self.enhance(**changes).status_code, 400)
            self.assertEqual(self.enhance(prompt='x'*70000).status_code, 413)
            response = self.client.post('/enhance-prompt', json={'mode': 'Image', 'prompt': 'test'},
                                        headers={'X-CSRF-Token': 'wrong'}, base_url='https://localhost')
            self.assertEqual(response.status_code, 403)
        self.assertFalse(self.ns['studio_lock'].locked())

    def test_missing_model_is_reported_without_download(self):
        self.model.unlink()
        info = self.client.get('/prompt-model', base_url='https://localhost')
        self.assertFalse(info.json['available'])
        response = self.enhance()
        self.assertEqual(response.status_code, 404)
        self.assertIn(self.ns['GEMMA_MODEL_NAME'], response.json['message'])
        self.assertFalse(self.ns['studio_lock'].locked())

    def test_enhance_and_render_share_the_gpu_lock(self):
        entered, release = threading.Event(), threading.Event()
        def generate(*args):
            entered.set()
            release.wait(timeout=4)
            return 'A finished prompt.'
        with patch.dict(self.ns, generate_local_prompt=generate):
            response = self.enhance()
            self.assertEqual(response.status_code, 202)
            try:
                self.assertTrue(entered.wait(timeout=2))
                self.assertEqual(self.enhance().status_code, 409)
                render = self.client.post('/jobs', data={'csrf': self.csrf, 'mode': 'Image'},
                                          base_url='https://localhost')
                self.assertEqual(render.status_code, 409)
            finally:
                release.set()
            self.assertEqual(self.wait(response.json['id'])['state'], 'done')
        self.ns['studio_lock'].acquire()
        try:
            self.assertEqual(self.enhance().status_code, 409)
        finally:
            self.ns['studio_lock'].release()

    def test_worker_error_releases_gpu_and_allows_retry(self):
        def failure(*args):
            raise RuntimeError('Simulated Gemma failure')
        with patch.dict(self.ns, generate_local_prompt=failure):
            response = self.enhance()
            result = self.wait(response.json['id'])
            self.assertEqual(result['state'], 'error')
            self.assertIn('Gemma failure', result['message'])
        with patch.dict(self.ns, generate_local_prompt=lambda *args: 'A valid prompt.'):
            response = self.enhance()
            self.assertEqual(self.wait(response.json['id'])['state'], 'done')

    def test_weight_cache_is_reused_and_updated(self):
        copy = shutil.copy2
        with patch.object(shutil, 'copy2', wraps=copy) as copies:
            first = self.ns['cache_gemma_model'](self.model, self.ns['MODELS'], lambda text: None)
            second = self.ns['cache_gemma_model'](self.model, self.ns['MODELS'], lambda text: None)
            self.assertEqual(first, second)
            self.assertEqual(copies.call_count, 1)
            self.model.write_bytes(b'updated-fixture-weights-for-cache-test')
            self.ns['cache_gemma_model'](self.model, self.ns['MODELS'], lambda text: None)
            self.assertEqual(copies.call_count, 2)
            self.assertEqual(first.read_bytes(), self.model.read_bytes())

    def test_reference_dialogue_and_reasoning_validation(self):
        validate = self.ns['validate_gemma_prompt']
        original = '<Picture 1> <d>[Thai] สวัสดี</d>'
        self.assertEqual(validate('<think>private reasoning</think>\n' + original, original), original)
        self.assertEqual(validate('```text\n' + original + '\n```', original), original)
        for result in ('', 'lost reference', '<think>unfinished reasoning', None, 'x'*12001):
            with self.assertRaises(RuntimeError):
                validate(result, original)

    def test_worker_uses_comfy_fp8_loader_offline_and_disables_thinking(self):
        captured = {}
        class Clip:
            def tokenize(self, text, **kwargs):
                captured['text'], captured['tokenize'] = text, kwargs
                return ['tokens']
            def generate(self, tokens, **kwargs):
                captured['sampling'] = kwargs
                captured['offline'] = os.environ['HF_HUB_OFFLINE']
                return [7, 8, 9]
            def decode(self, ids):
                return 'A locally enhanced prompt.'
        def load_clip(paths, **kwargs):
            captured['paths'], captured['loader'] = paths, kwargs
            return Clip()
        torch = types.ModuleType('torch')
        torch.cuda = types.SimpleNamespace(is_available=lambda: True)
        torch.inference_mode = contextlib.nullcontext
        comfy = types.ModuleType('comfy')
        comfy.__path__ = []
        sd = types.ModuleType('comfy.sd')
        sd.load_clip = load_clip
        comfy.sd = sd
        config = dict(comfy=self.tmp.name, model=str(self.model), prompt='rough idea', system='rewrite only',
                      result=str(Path(self.tmp.name)/'result.json'), phase=str(Path(self.tmp.name)/'phase.txt'))
        worker = {'__name__': 'gemma_worker_test'}
        exec(compile(self.ns['GEMMA_PROMPT_WORKER'], '<embedded-worker>', 'exec'), worker)
        with patch.dict(sys.modules, {'torch': torch, 'comfy': comfy, 'comfy.sd': sd}), \
             patch.object(sys, 'stdin', io.StringIO(json.dumps(config))), \
             patch.object(sys, 'argv', ['worker']), patch.object(sys, 'path', sys.path.copy()), \
             patch.dict(os.environ):
            worker['main']()
        self.assertEqual(captured['paths'], [str(self.model)])
        self.assertTrue(captured['loader']['disable_dynamic'])
        self.assertFalse(captured['tokenize']['thinking'])
        self.assertFalse(captured['tokenize']['skip_template'])
        self.assertEqual(captured['tokenize']['system_prompt'], 'rewrite only')
        self.assertFalse(captured['sampling']['mtp'])
        self.assertEqual(captured['offline'], '1')
        self.assertEqual(json.loads(Path(config['result']).read_text())['text'], 'A locally enhanced prompt.')


if __name__ == '__main__':
    unittest.main()
