import { readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const root = fileURLToPath(new URL('../', import.meta.url));
const notebookPath = path.join(root, 'LocalFlow_Colab_TH.ipynb');
const notebook = JSON.parse(await readFile(notebookPath, 'utf8'));
const html = (await readFile(path.join(root, 'studio_ui.html'), 'utf8')).replace(/\r\n/g, '\n');
const enhancer = (await readFile(path.join(root, 'prompt_enhance.py'), 'utf8')).replace(/\r\n/g, '\n').trimEnd();
const gemmaWorker = (await readFile(path.join(root, 'gemma_prompt_worker.py'), 'utf8')).replace(/\r\n/g, '\n');
if (html.includes('"""')) throw new Error('HTML cannot contain Python triple double quotes.');
const assets = {};
for (const [key, file, mime] of [
  ['logo', 'localflow-logo.png', 'image/png'],
  ['image', 'image-banner.webp', 'image/webp'],
  ['video', 'video-banner.png', 'image/png'],
  ['upscale', 'upscale-banner.png', 'image/png'],
]) {
  assets[key] = `data:${mime};base64,${(await readFile(path.join(root, 'assets', file))).toString('base64')}`;
}
const cell = notebook.cells.find(cell => cell.id === 'studio');
const source = cell.source.join('');
for (const marker of ['def install_engine(', 'def prepare_inputs(', 'def render_args(', '\nRELEASE_PAGE = ']) {
  if (!source.includes(marker)) throw new Error(`Notebook is missing core code: ${marker.trim()}`);
}
const start = source.search(/^(?:UI_ASSETS|PAGE) = /m);
const end = source.indexOf('\n\nimport secrets', start);
if (start < 0 || end < 0) throw new Error('Cannot find notebook UI block.');
const block = `UI_ASSETS = json.loads(r"""${JSON.stringify(assets)}""")\n\nPAGE = r"""${html}"""`;
let next = source.slice(0, start) + block + source.slice(end);
const enhanceBlock = `# BEGIN PROMPT ENHANCE\nGEMMA_PROMPT_WORKER = ${JSON.stringify(gemmaWorker)}\n${enhancer}\n\nregister_prompt_enhancer(app, modes, studio_lock, SOURCE, MODELS, ROOT)\n# END PROMPT ENHANCE\n`;
const enhancePattern = /^# BEGIN PROMPT ENHANCE\n[\s\S]*?^# END PROMPT ENHANCE\n/m;
if (enhancePattern.test(next)) {
  next = next.replace(enhancePattern, () => enhanceBlock);
} else {
  const serverStart = next.indexOf('\nfrom html import escape');
  if (serverStart < 0) throw new Error('Cannot find the server startup boundary.');
  next = next.slice(0, serverStart) + '\n' + enhanceBlock + next.slice(serverStart);
}
if (process.argv.includes('--check')) {
  if (next !== source) throw new Error('Run node tools/sync_notebook_ui.mjs to update the notebook.');
  console.log('PASS: notebook UI, assets and prompt enhancer match source files');
} else {
  cell.source = next.match(/[^\n]*\n|[^\n]+$/g) || [];
  await writeFile(notebookPath, JSON.stringify(notebook, null, 1) + '\n', 'utf8');
  console.log('Updated standalone notebook UI and embedded assets');
}
