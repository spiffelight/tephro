// Renders mneme-showcase.html to MP4 by stepping its timeline frame by frame in headless Chrome.
//   node render.mjs                         -> mneme-showcase.mp4 (1920x1080, 30 fps)
//   node render.mjs --fps 60 --out x.mp4    -> other frame rate / file
//   node render.mjs --from 20 --to 30       -> render a time range only
//   node render.mjs --stills 3,12.5,40 --dir frames  -> PNG stills at those times
//   node render.mjs --query mock=dc-a --stills 1,3.5 --dir mockups --prefix dc-a  -> mockup stills
import puppeteer from 'puppeteer-core';
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const arg = (name, def) => { const i = process.argv.indexOf('--' + name); return i > 0 ? process.argv[i + 1] : def; };
const fps = +arg('fps', 30);
const out = path.resolve(here, arg('out', 'mneme-showcase.mp4'));
const chrome = arg('chrome', [
  process.env.CHROME_PATH,
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  '/usr/bin/google-chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].find(p => p && existsSync(p)));

const browser = await puppeteer.launch({ executablePath: chrome, headless: true, args: ['--hide-scrollbars', '--force-device-scale-factor=1', '--force-color-profile=srgb'] });
const page = await browser.newPage();
await page.setViewport({ width: 1920, height: 1080, deviceScaleFactor: 1 });
page.on('pageerror', e => console.error('page error:', e.message));
await page.goto(pathToFileURL(path.join(here, 'mneme-showcase.html')).href + '?render=1' + (arg('query') ? '&' + arg('query') : ''));
await page.evaluate(() => document.fonts.ready);
const DUR = await page.evaluate(() => window.DUR);
const canvas = await page.$('canvas');
const shot = async t => { await page.evaluate(t => window.renderFrame(t), t); return canvas.screenshot({ type: 'png' }); };

const stills = arg('stills');
if (stills) {
  const dir = path.resolve(here, arg('dir', 'frames')); mkdirSync(dir, { recursive: true });
  const prefix = arg('prefix');
  for (const [k, s] of stills.split(',').entries()) { const t = +s; writeFileSync(path.join(dir, prefix ? `${prefix}-${k + 1}.png` : `t${t.toFixed(2)}.png`), await shot(t)); console.log('still', t); }
  await browser.close(); process.exit(0);
}

const from = +arg('from', 0), to = Math.min(+arg('to', DUR), DUR);
const n = Math.round((to - from) * fps);
const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'png', '-i', '-',
  '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], { stdio: ['pipe', 'inherit', 'inherit'] });
const t0 = Date.now();
for (let i = 0; i < n; i++) {
  const buf = await shot(from + i / fps);
  if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
  if (i % (fps * 5) === 0) console.log(`frame ${i}/${n}  (${((Date.now() - t0) / 1000).toFixed(0)} s)`);
}
ff.stdin.end();
await new Promise(r => ff.on('close', r));
await browser.close();
console.log(`wrote ${out}: ${n} frames, ${(n / fps).toFixed(1)} s`);
