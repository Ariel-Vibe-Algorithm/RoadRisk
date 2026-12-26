// Render docs/app/logo.svg into the Android launcher icons and splash images.
// usage (from mobile/): npm i --no-save playwright-core && node icons.mjs
// needs Microsoft Edge installed. Writes the launcher icons (mipmap-*) and the splash images.
import { chromium } from "playwright-core";
import { readFileSync, writeFileSync, readdirSync, existsSync } from "node:fs";
import { join } from "node:path";

const [logoPath = "../docs/app/logo.svg", res = "android/app/src/main/res"] = process.argv.slice(2);
const BG = "#1b2126";
const svg = "data:image/svg+xml;base64," + readFileSync(logoPath).toString("base64");
const dens = { mdpi: 1, hdpi: 1.5, xhdpi: 2, xxhdpi: 3, xxxhdpi: 4 };

const browser = await chromium.launch({ channel: "msedge" });
const page = await browser.newPage();
async function shot(file, w, h, { bg = "transparent", radius = "0", logo }) {
  await page.setViewportSize({ width: w, height: h });
  await page.setContent(`<html><body style="margin:0;background:transparent">
    <div style="width:${w}px;height:${h}px;display:grid;place-items:center;background:${bg};border-radius:${radius}">
    <img src="${svg}" style="width:${logo}px;height:${logo}px"></div></body></html>`);
  writeFileSync(file, await page.screenshot({ omitBackground: true, clip: { x: 0, y: 0, width: w, height: h } }));
}
const size = f => { const b = readFileSync(f); return [b.readUInt32BE(16), b.readUInt32BE(20)]; };

for (const [d, k] of Object.entries(dens)) {
  const dir = join(res, "mipmap-" + d);
  // adaptive foreground: 108dp layer, the mask shows the inner 72dp; logo 50dp leaves a margin inside a round mask
  await shot(join(dir, "ic_launcher_foreground.png"), Math.round(108 * k), Math.round(108 * k), { logo: Math.round(50 * k) });
  // legacy icons (48dp), for launchers that ignore adaptive icons
  const s = Math.round(48 * k);
  await shot(join(dir, "ic_launcher.png"), s, s, { bg: BG, radius: "22%", logo: Math.round(s * 0.72) });
  await shot(join(dir, "ic_launcher_round.png"), s, s, { bg: BG, radius: "50%", logo: Math.round(s * 0.66) });
}
// splash: keep each file's size, dark background, logo in the middle
for (const d of readdirSync(res).filter(n => n.startsWith("drawable"))) {
  const f = join(res, d, "splash.png");
  if (!existsSync(f)) continue;
  const [w, h] = size(f);
  await shot(f, w, h, { bg: BG, logo: Math.round(Math.min(w, h) * 0.3) });
}
await browser.close();
console.log("done");
