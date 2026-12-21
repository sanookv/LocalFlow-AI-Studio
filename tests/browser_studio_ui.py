"""Browser checks against the actual embedded UI and a simulated renderer."""
import argparse
import io
import json
from pathlib import Path
import tempfile
import threading
import time

from flask import session
from PIL import Image
from playwright.sync_api import expect, sync_playwright
from werkzeug.serving import make_server, WSGIRequestHandler

from test_studio_ui import build_preview


class QuietHandler(WSGIRequestHandler):
    def log_request(self, *args, **kwargs):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--chromium', help='Optional existing Chromium executable')
    parser.add_argument('--screenshots', type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='localflow-browser-test-') as root:
        ns = build_preview(Path(root))
        ai_state = {'fail': False, 'calls': [], 'delay': .2}
        model = ns['SOURCE'] / 'text_encoders' / ns['GEMMA_MODEL_NAME']
        model.parent.mkdir()
        model.write_bytes(b'fixture-not-real-gemma-weights')
        def local_gemma(source, models, root, prompt, mode, status):
            ai_state['calls'].append({'prompt': prompt, 'mode': mode})
            status('Simulated Gemma running locally')
            time.sleep(ai_state['delay'])
            if ai_state['fail']:
                raise RuntimeError('Simulated Gemma failure')
            return prompt + ' Soft side lighting, natural detail.'
        ns['generate_local_prompt'] = local_gemma
        app = ns['app']
        app.config.update(SESSION_COOKIE_SECURE=False, SESSION_COOKIE_SAMESITE='Lax')
        def preview_session():
            session.setdefault('csrf', 'browser-test-csrf')
        app.before_request_funcs[None].insert(0, preview_session)
        server = make_server('127.0.0.1', 0, app, threaded=True, request_handler=QuietHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f'http://127.0.0.1:{server.server_port}'
        try:
            with sync_playwright() as playwright:
                options = {'headless': True}
                if args.chromium:
                    options['executable_path'] = args.chromium
                browser = playwright.chromium.launch(**options)
                page = browser.new_page(viewport={'width': 1366, 'height': 900})
                errors = []
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.goto(url)
                expect(page.locator('#model-message')).to_contain_text('5')
                expect(page.get_by_role('tab', name='Reference', exact=True)).to_have_attribute('aria-selected', 'true')
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                assert page.evaluate("getComputedStyle(document.body).backgroundColor") == 'rgb(5, 5, 5)'
                if args.screenshots:
                    page.screenshot(path=str(args.screenshots / 'studio-desktop.png'), full_page=True)
                page.set_viewport_size({'width': 375, 'height': 812})
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                if args.screenshots:
                    page.screenshot(path=str(args.screenshots / 'studio-mobile.png'), full_page=True)
                page.get_by_role('button', name='โมเดล AI', exact=True).click()
                expect(page.get_by_role('dialog', name='โมเดล Enhance Prompt', exact=True)).to_be_visible()
                expect(page.locator('#prompt-model-status')).to_have_text('พบไฟล์โมเดลแล้ว')
                assert page.locator('#enhance-settings-dialog').evaluate('(dialog)=>dialog.scrollWidth<=dialog.clientWidth')
                page.keyboard.press('Escape')
                page.set_viewport_size({'width': 1366, 'height': 900})
                cases = [
                    ('First/Last', 'FL2VA', ['first', 'last']),
                    ('Image', 'Image', []),
                    ('Upscale', 'Upscale', ['media']),
                    ('Avatar', 'Talking Avatar', ['reference', 'voice']),
                    ('Text', 'T2VA', []),
                    ('Reference', 'Ref2VA', ['reference']),
                ]
                for label, mode, fields in cases:
                    page.get_by_role('tab', name=label, exact=True).click()
                    expect(page.locator('#mode')).to_have_value(mode)
                    active = page.locator('.file-input:not(:disabled)').evaluate_all('(inputs)=>inputs.map(input=>input.id)')
                    assert active == fields, (mode, active)
                page.get_by_role('tab', name='Reference', exact=True).press('ArrowRight')
                expect(page.locator('#mode')).to_have_value('FL2VA')
                page.locator('#start').click()
                expect(page.locator('#error')).to_contain_text('อย่างน้อยหนึ่งภาพ')
                page.get_by_role('tab', name='Reference', exact=True).click()
                image = io.BytesIO()
                Image.new('RGB', (8, 8), 'blue').save(image, format='PNG')
                page.locator('#reference').set_input_files({'name': 'reference.png', 'mimeType': 'image/png', 'buffer': image.getvalue()})
                expect(page.locator('.file-card:not([hidden]) .file-preview img')).to_be_visible()
                page.get_by_role('button', name='ลบไฟล์ reference.png', exact=True).click()
                assert page.locator('#reference').evaluate('(input)=>input.files.length') == 0
                transfer = page.evaluate_handle('''bytes=>{const transfer=new DataTransfer();transfer.items.add(new File([new Uint8Array(bytes)],'dropped.png',{type:'image/png'}));return transfer;}''', list(image.getvalue()))
                page.locator('.file-card:not([hidden]) .dropzone').dispatch_event('drop', {'dataTransfer': transfer})
                expect(page.locator('.file-card:not([hidden]) .file-name')).to_have_text('dropped.png')
                page.get_by_role('button', name='จัดการโมเดล', exact=True).click()
                expect(page.get_by_role('dialog', name='โมเดลของโหมดนี้')).to_be_visible()
                expect(page.locator('#model-list li')).to_have_count(5)
                page.keyboard.press('Escape')
                page.get_by_role('button', name='ตั้งค่าระบบ', exact=True).click()
                expect(page.get_by_role('dialog', name='ตั้งค่าระบบ')).to_contain_text('MyDrive/LocalFlow/outputs')
                page.keyboard.press('Escape')
                page.get_by_role('tab', name='Image', exact=True).click()
                original_prompt = 'แมวสีส้มนั่งมองฝนอยู่ริมหน้าต่าง'
                page.locator('#prompt').fill(original_prompt)
                assert not ai_state['calls'], 'Inspecting model info must not run inference'
                with page.expect_request(lambda request: request.url.endswith('/enhance-prompt') and request.method == 'POST') as enhance_request:
                    page.get_by_role('button', name='✧ Enhance Prompt', exact=True).click()
                assert json.loads(enhance_request.value.post_data) == {'prompt': original_prompt, 'mode': 'Image'}
                expect(page.get_by_role('dialog', name='ตรวจทาน Prompt ที่ AI ปรับ', exact=True)).to_be_visible()
                expect(page.locator('#prompt')).to_have_value(original_prompt)
                expect(page.locator('#enhanced-preview')).to_have_value(original_prompt + ' Soft side lighting, natural detail.')
                if args.screenshots:
                    page.screenshot(path=str(args.screenshots / 'studio-enhance.png'), full_page=True)
                page.get_by_role('button', name='ใช้ Prompt นี้', exact=True).click()
                expect(page.locator('#prompt')).to_have_value(original_prompt + ' Soft side lighting, natural detail.')
                page.get_by_role('button', name='ย้อนกลับก่อนปรับ', exact=True).click()
                expect(page.locator('#prompt')).to_have_value(original_prompt)
                page.get_by_role('button', name='✧ Enhance Prompt', exact=True).click()
                expect(page.get_by_role('dialog', name='ตรวจทาน Prompt ที่ AI ปรับ', exact=True)).to_be_visible()
                page.get_by_role('button', name='เก็บข้อความเดิม', exact=True).click()
                expect(page.locator('#prompt')).to_have_value(original_prompt)
                page.get_by_role('button', name='✧ Enhance Prompt', exact=True).click()
                page.locator('#prompt').fill('ข้อความที่แก้ระหว่างรอ AI')
                expect(page.get_by_role('dialog', name='ตรวจทาน Prompt ที่ AI ปรับ', exact=True)).to_be_visible()
                expect(page.locator('#apply-enhance')).to_be_disabled()
                expect(page.locator('#enhance-result-hint')).to_contain_text('เปลี่ยนไป')
                page.keyboard.press('Escape')
                ai_state['fail'] = True
                page.get_by_role('button', name='✧ Enhance Prompt', exact=True).click()
                expect(page.locator('#enhance-note')).to_contain_text('Simulated Gemma failure')
                expect(page.locator('#prompt')).to_have_value('ข้อความที่แก้ระหว่างรอ AI')
                expect(page.locator('#enhance-prompt')).to_be_enabled()
                ai_state['fail'] = False
                ai_state['delay'] = 1.2
                page.locator('#prompt').fill(original_prompt)
                page.get_by_role('button', name='✧ Enhance Prompt', exact=True).click()
                page.wait_for_function("Object.keys(sessionStorage).some(key=>key.startsWith('localflow-enhance:'))")
                page.reload()
                expect(page.get_by_role('dialog', name='ตรวจทาน Prompt ที่ AI ปรับ', exact=True)).to_be_visible(timeout=10000)
                expect(page.locator('#prompt')).to_have_value(original_prompt)
                expect(page.locator('#apply-enhance')).to_be_enabled()
                page.keyboard.press('Escape')
                assert len(ai_state['calls']) == 5, 'Reload must reconnect without running inference again'
                assert page.locator('#enhance-key').count() == 0
                ai_state['delay'] = .2
                page.locator('[data-size="544x960"]').click()
                page.locator('.pro summary').click()
                page.locator('#seed').fill('543')
                page.locator('#prompt').fill('<img src=x onerror="window.xss=1">')
                with page.expect_request(lambda request: request.url.endswith('/jobs') and request.method == 'POST') as request:
                    page.locator('#prompt').press('Control+Enter')
                posted = request.value.post_data_buffer.decode('utf-8', errors='replace')
                assert 'name="size"\r\n\r\n544x960' in posted
                assert 'name="seed"\r\n\r\n543' in posted
                assert 'name="reference"' not in posted
                expect(page.locator('.job-card[data-state="done"]')).to_have_count(1, timeout=10000)
                assert page.evaluate('window.xss') is None
                with page.expect_download() as download:
                    page.get_by_role('link', name='ดาวน์โหลดผลงาน').click()
                assert download.value.suggested_filename.endswith('.png')
                page.reload()
                expect(page.locator('.job-card[data-state="done"]')).to_have_count(1)
                page.get_by_role('tab', name='Image', exact=True).click()
                page.locator('#start').click()
                expect(page.locator('.job-card[data-state="done"]')).to_have_count(2, timeout=10000)
                history = page.request.get(url + '/jobs').json()['jobs']
                shown = page.locator('.job-card').evaluate_all('(cards)=>cards.map(card=>card.dataset.id)')
                assert shown == [job['id'] for job in reversed(history)]
                assert not errors, errors
                if args.screenshots:
                    page.screenshot(path=str(args.screenshots / 'studio-history.png'), full_page=True)
                browser.close()
                print('PASS: desktop/mobile layout, six tabs, uploads/drop, local Gemma preview/apply/undo/cancel, async progress and reload recovery, stale-edit protection, model errors, render/download/history, no JS errors')
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == '__main__':
    main()
